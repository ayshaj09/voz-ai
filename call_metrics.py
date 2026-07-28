"""
call_metrics.py

Subscribes to AgentSession's `metrics_collected` event -- the same event bus
call_visualizer.py uses for transcripts -- and aggregates per-stage latency
(LLM time-to-first-token, STT duration, TTS time-to-first-byte, end-of-
utterance delay) into a rolling window, reporting p50/p95/p99 instead of
just an average. Tail latency is what callers actually notice, so percentiles
are tracked as first-class numbers rather than derived after the fact.

Pure in-process aggregation: no new dependency, no external metrics backend,
no network calls. State is process-wide (not per-call) so percentiles stay
meaningful across the volume of turns a single worker handles.
"""
from __future__ import annotations

import logging
from collections import defaultdict, deque
from typing import Any

logger = logging.getLogger("call_metrics")

# Samples per stage kept for percentile computation. 500 turns is enough to
# make p99 meaningful without the window growing unbounded over a long-lived
# worker process.
_WINDOW_SIZE = 500

_stage_samples: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=_WINDOW_SIZE))


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, round(pct / 100 * (len(ordered) - 1)))
    return ordered[idx]


def _record_and_log(stage: str, value: float) -> None:
    samples = _stage_samples[stage]
    samples.append(value)
    values = list(samples)
    p50 = _percentile(values, 50)
    p95 = _percentile(values, 95)
    p99 = _percentile(values, 99)
    logger.info(
        "[latency] %-20s n=%-4d last=%6.3fs  p50=%6.3fs  p95=%6.3fs  p99=%6.3fs",
        stage, len(values), value, p50, p95, p99,
    )


class LatencyMetricsRecorder:
    """Attach to an AgentSession to record per-stage latency as p50/p95/p99."""

    def __init__(self, call_id: str) -> None:
        self.call_id = call_id

    def attach(self, session: Any) -> None:
        """`session` is a livekit.agents.AgentSession. Typed as Any here to
        keep this module importable without livekit-agents installed."""

        @session.on("metrics_collected")
        def _on_metrics(event: Any) -> None:
            m = event.metrics
            mtype = getattr(m, "type", "")
            # llm_metrics/tts_metrics carry a `cancelled` flag for
            # barge-in/interrupted turns -- when cancelled, ttft/ttfb is set
            # to the sentinel -1 (see livekit.agents.metrics.base, e.g.
            # RealtimeModelMetrics.ttft: "-1 if no audio token was sent";
            # TTSMetrics/LLMMetrics follow the same convention). A caller
            # interrupting the agent is a *good* outcome, not a slow one --
            # recording -1s as a real latency sample corrupts every
            # percentile in the window, which is what produced the
            # impossible "last=-1.000s" reading. Skip cancelled turns
            # entirely instead of trying to interpret their timing.
            if mtype == "llm_metrics":
                if m.cancelled:
                    return
                _record_and_log("llm_ttft", m.ttft)
                _record_and_log("llm_duration", m.duration)
            elif mtype == "stt_metrics":
                _record_and_log("stt_duration", m.duration)
            elif mtype == "tts_metrics":
                if m.cancelled:
                    return
                _record_and_log("tts_ttfb", m.ttfb)
            elif mtype == "eou_metrics":
                # Both fields are explicitly documented as "0.0 if the end of
                # speech was not detected" -- not a real zero-latency turn,
                # so skip rather than let a 0.0 pull percentiles down.
                if m.end_of_utterance_delay:
                    _record_and_log("eou_delay", m.end_of_utterance_delay)
                if m.transcription_delay:
                    _record_and_log("transcription_delay", m.transcription_delay)

        logger.info("Latency metrics recorder attached for call_id=%s", self.call_id)
