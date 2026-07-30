"""
live_ui_events.py

Publishes a small set of structured JSON events over the LiveKit room's data
channel so a connected browser client (web/index.html) can render a live
order ticket and a live per-stage latency readout -- built from the exact
same `function_tools_executed` / `metrics_collected` AgentSession events
call_visualizer.py and call_metrics.py already listen to, so every number
the browser shows is real, not simulated.

Topic: "ui.events". Each payload is a JSON object with a "type" field:
  - cart_update   {cart: [{name, quantity, notes, unitPrice, description}]}
                  published after every add_item_to_order/remove_item_from_order
                  call, with the tool's own returned cart -- not a guess.
  - order_placed  {orderId, orderTotal, etaMinutes}
                  published when finalize_order succeeds.
  - latency       {stage: "stt"|"llm"|"tts", seconds}
                  published per metrics_collected sample (see call_metrics.py
                  for what each stage measures).
"""
from __future__ import annotations

import json
import logging
from typing import Any

logger = logging.getLogger("live_ui_events")

_TOPIC = "ui.events"


class LiveUiEventBroadcaster:
    """Attach to an AgentSession (plus its room) to push live order/latency
    events to the browser over the LiveKit data channel."""

    def __init__(self, room: Any) -> None:
        self._room = room

    def _publish(self, payload: dict) -> None:
        try:
            self._room.local_participant.publish_data(
                json.dumps(payload), reliable=True, topic=_TOPIC
            )
        except Exception:
            logger.exception("Failed to publish UI event: %s", payload.get("type"))

    def attach(self, session: Any) -> None:
        """`session` is a livekit.agents.AgentSession. Typed as Any here to
        keep this module importable without livekit-agents installed."""

        @session.on("function_tools_executed")
        def _on_tools_executed(event: Any) -> None:
            for call, output in event.zipped():
                name = getattr(call, "name", "")
                result = getattr(output, "output", None)
                if result is None:
                    result = getattr(output, "result", None)
                if not isinstance(result, dict):
                    continue

                if name in ("add_item_to_order", "remove_item_from_order") and "cart" in result:
                    self._publish({
                        "type": "cart_update",
                        "cart": [
                            {
                                "name": item.get("name", ""),
                                "quantity": item.get("quantity", 1),
                                "notes": item.get("notes", ""),
                                "unitPrice": item.get("unit_price", 0),
                                "description": item.get("description", ""),
                            }
                            for item in result["cart"]
                        ],
                    })
                elif name == "finalize_order" and result.get("placed"):
                    self._publish({
                        "type": "order_placed",
                        "orderId": result.get("order_id"),
                        "orderTotal": result.get("order_total"),
                        "etaMinutes": result.get("eta_minutes"),
                    })

        @session.on("metrics_collected")
        def _on_metrics(event: Any) -> None:
            m = event.metrics
            mtype = getattr(m, "type", "")
            # Same cancelled/interrupted-turn skip as call_metrics.py -- a
            # barge-in reports ttft/ttfb as the sentinel -1, not a real
            # latency sample.
            if mtype == "llm_metrics" and not getattr(m, "cancelled", False):
                self._publish({"type": "latency", "stage": "llm", "seconds": round(m.ttft, 3)})
            elif mtype == "stt_metrics":
                self._publish({"type": "latency", "stage": "stt", "seconds": round(m.duration, 3)})
            elif mtype == "tts_metrics" and not getattr(m, "cancelled", False):
                self._publish({"type": "latency", "stage": "tts", "seconds": round(m.ttfb, 3)})

        logger.info("Live UI event broadcaster attached")
