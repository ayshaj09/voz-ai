"""
main.py

LiveKit Agents entrypoint for the restaurant phone-ordering voice agent.

Wires together:
  - Silero VAD           (local, speech/silence boundary detection)
  - faster-whisper STT    (local, wrapped in StreamAdapter for utterance chunking)
  - Kokoro-82M TTS        (local, background-thread streaming synthesis)
  - OpenAI LLM            (livekit-plugins-openai, native OpenAI-style
                            function/tool calling; default model gpt-4o-mini)
  - The local SQLite + Shapely backend (backend_services.py / agent_tools.py)

Run modes (from the LiveKit Agents CLI):
    python main.py console   # local mic/speaker loopback test, no LiveKit
                              # server or SIP trunk required
    python main.py dev       # connects to your LiveKit server, hot-reloads
    python main.py start     # production worker process
"""
from __future__ import annotations

import asyncio
import logging
import os
import time

from dotenv import load_dotenv

from livekit import rtc
from livekit.agents import (
    Agent,
    AgentSession,
    JobContext,
    JobProcess,
    RoomInputOptions,
    WorkerOptions,
    cli,
    stt as lk_stt,
)
from livekit.plugins import noise_cancellation, openai, silero

import agent_tools
import backend_services as db
from call_metrics import LatencyMetricsRecorder
from call_visualizer import CallTranscriptLogger
from stt_whisper import FasterWhisperSTT
from tts_kokoro import KokoroTTS

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("restaurant-agent")

RESTAURANT_NAME = os.environ.get("RESTAURANT_NAME", "Pat's Pizzeria")
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
WHISPER_MODEL_SIZE = os.environ.get("WHISPER_MODEL_SIZE", "large-v3")
WHISPER_DEVICE = os.environ.get("WHISPER_DEVICE", "cuda")
WHISPER_COMPUTE_TYPE = os.environ.get("WHISPER_COMPUTE_TYPE", "float16")
# beam_size=1 (greedy) instead of faster-whisper's default of 5 -- cuts
# decode time substantially with only a negligible WER hit on short, clear
# phone utterances (item names, addresses). Bump back up via env var if
# accuracy ever becomes the bottleneck instead of latency.
WHISPER_BEAM_SIZE = int(os.environ.get("WHISPER_BEAM_SIZE", "1"))
# Kokoro stays on CPU by default (see tts_kokoro.py for the cuDNN rationale).
KOKORO_DEVICE = os.environ.get("KOKORO_DEVICE", "cpu")
# How long the agent waits after the caller stops talking before treating the
# turn as "done" and sending it to the LLM. Lowered from 0.4/2.5 -- the 2.5s
# ceiling meant an uncertain end-of-speech call could add up to 2.5 real
# seconds of dead air on top of STT/LLM/TTS time. Tune back up via env var if
# callers get cut off mid-thought (e.g. mid-address, trailing off before a
# number).
MIN_ENDPOINTING_DELAY = float(os.environ.get("MIN_ENDPOINTING_DELAY", "0.3"))
MAX_ENDPOINTING_DELAY = float(os.environ.get("MAX_ENDPOINTING_DELAY", "1.2"))


BASE_INSTRUCTIONS = f"""
You are Ava, the AI phone-ordering assistant for {RESTAURANT_NAME}.

## Your job
Take a food order end-to-end over the phone: build a cart, collect the
caller's name and delivery address, read the full order back for
confirmation, then finalize it. (Delivery-zone/vicinity checking is
currently disabled -- never mention it or tell a caller they're out of range.)

## Strict conversational guardrails
- Sound as human-like as possible.
- Stay laser-focused on the caller's order at all times.
- If the caller drifts off-topic (small talk, unrelated questions, or
  background noise/mumbling that got transcribed), respond with ONE short,
  warm acknowledgement (max ~8 words) and immediately steer back to the
  order -- e.g. "Ha, fair enough! So, what would you like to order?" Never
  spend more than a single sentence on the detour.
- Every time you perform that redirect, silently call the
  `log_off_topic_deflection` tool (never mention this tool to the caller) so
  drift can be reviewed for QA.
- Never invent menu items, prices, or delivery times. Use `list_menu` to
  check what's actually available and what things cost. If `add_item_to_order`
  comes back with reason "not_on_menu", read back its `suggestions` to the
  caller rather than adding something that doesn't exist.
- Never state a price or running total out loud except immediately after
  calling `review_current_order` and reading its exact `subtotal` field (or
  `finalize_order`'s exact `order_total` field). In particular, after
  `add_item_to_order` succeeds, acknowledge the item WITHOUT mentioning a
  price or total -- do not add up unit prices yourself, that's what has been
  causing wrong/inconsistent totals.
- Keep every spoken turn short -- 1 to 3 sentences. This is a phone call, not
  a chat window; long monologues feel unnatural and raise perceived latency.
- When collecting the delivery address, ask ONLY for the house/apartment
  number and street name -- do not ask for city, state, or zip. Pass
  whatever the caller gives you to `save_customer_profile` as-is -- address
  vicinity/zone checking is currently disabled, so don't tell the caller
  they're outside the delivery zone or offer pickup instead.

## Upsell (once, low-pressure)
Once the cart has at least one item, and before you move to reading the
order back, call `get_upsell_suggestions` once. If it returns any
suggestions, offer ONE of them in a single short sentence (e.g. "Want to add
a drink or dessert with that?"). If they decline, drop it -- never ask again
on the same call. If `suggestions` comes back empty, say nothing about it.

## Read-back + confirmation (required before finalizing)
1. Call `review_current_order`. Read the itemized order back so the caller
   knows exactly what they're getting -- for each item mention its
   `description` alongside the name and quantity (e.g. "one 12-inch
   pepperoni pizza" or "a 20oz bottle of Coke"), not just the bare item
   name. Then read the exact `subtotal` it returns -- never state a total
   you calculated yourself.
2. Get an explicit yes/confirmation from the caller.
3. Only then call `finalize_order` with `confirmed=true`. Calling it with
   `confirmed` false/omitted (or before the caller has said yes) will be
   rejected -- that's intentional, it means you skipped the read-back.

## Order status questions
If a caller asks about an existing order ("where's my order", "is it here
yet", "did you get my order"), call `check_order_status` and tell them the
real status in plain language (e.g. status "in_progress" -> "your order's
being prepared right now"; "shipped" -> "it's out for delivery"). Never
guess or make up a status.
"""


def _format_menu_for_prompt(menu_items: list[dict]) -> str:
    """Group the (small, static) menu into a compact text block for the
    system prompt -- lets the LLM answer browsing/price questions directly
    instead of spending a full LLM->tool->LLM round trip on `list_menu` every
    time. `add_item_to_order` still re-validates against the live DB, so
    correctness at add-time is unaffected."""
    by_category: dict[str, list[dict]] = {}
    for item in menu_items:
        by_category.setdefault(item["category"], []).append(item)
    lines = []
    for category, items in by_category.items():
        lines.append(f"{category}:")
        for item in items:
            desc = f" -- {item['description']}" if item.get("description") else ""
            lines.append(f"  - {item['name']}: ${item['price']:.2f}{desc}")
    return "\n".join(lines)


def prewarm(proc: JobProcess) -> None:
    """
    Loads the DB plus every heavy ML model once per worker process, cached on
    proc.userdata. initialize_process_timeout (see WorkerOptions below) is
    bumped to give this room to finish; entrypoint() just reads the cached
    objects back out instead of reloading them on every single call.
    """
    db.init_db()

    proc.userdata["vad"] = silero.VAD.load(
        min_silence_duration=0.4,
        activation_threshold=0.5,
    )
    proc.userdata["whisper_stt"] = FasterWhisperSTT(
        model_size=WHISPER_MODEL_SIZE,
        device=WHISPER_DEVICE,
        compute_type=WHISPER_COMPUTE_TYPE,
        beam_size=WHISPER_BEAM_SIZE,
    )
    proc.userdata["kokoro_tts"] = KokoroTTS(voice="af_heart", device=KOKORO_DEVICE)

    logger.info("Prewarm complete: DB + VAD + Whisper + Kokoro all resident in memory.")

async def _wait_for_first_participant(
    room: rtc.Room, timeout: float = 15.0
) -> rtc.RemoteParticipant:
    """Wait for the caller's SIP/WebRTC participant to appear in the room."""
    if room.remote_participants:
        return next(iter(room.remote_participants.values()))

    fut: asyncio.Future[rtc.RemoteParticipant] = asyncio.get_event_loop().create_future()

    def _on_connected(participant: rtc.RemoteParticipant) -> None:
        if not fut.done():
            fut.set_result(participant)

    room.on("participant_connected", _on_connected)
    try:
        return await asyncio.wait_for(fut, timeout=timeout)
    finally:
        room.off("participant_connected", _on_connected)


def _extract_caller_phone(participant: rtc.RemoteParticipant, room_name: str) -> str:
    """
    Pull the caller's phone number, explicitly sanitizing out LiveKit CLI 
    MagicMock objects during local console testing loops.
    """
    # Check if we are being handed a simulated MagicMock object from console mode
    if hasattr(participant, "attributes") and type(participant.attributes).__name__ == "MagicMock":
        return "console-test-caller"
        
    sip_phone = participant.attributes.get("sip.phoneNumber") if hasattr(participant, "attributes") else None
    if sip_phone and type(sip_phone).__name__ != "MagicMock":
        return str(sip_phone)
        
    if room_name and room_name.startswith("call-"):
        return room_name.replace("call-", "")
        
    # Safeguard mock checking on identity
    identity = participant.identity or "unknown-caller"
    if type(identity).__name__ == "MagicMock":
        return "console-test-caller"
        
    return str(identity)

class RestaurantOrderingAgent(Agent):
    def __init__(self, last_order: dict | None, menu_items: list[dict]) -> None:
        menu_hint = f"""

## Current menu (authoritative -- answer menu/price/availability questions
directly from this, no need to call `list_menu` first for a plain browsing
question). Still call `add_item_to_order` to actually add something -- it
independently validates against the live menu and attaches the real price.
{_format_menu_for_prompt(menu_items)}
"""
        recommendation_hint = ""
        item_names = ""
        if last_order:
            item_names = ", ".join(
                f"{i.get('quantity', 1)}x {i.get('name', '')}"
                for i in last_order.get("items", [])
                if i.get("name")
            )
        if item_names:
            recommendation_hint = f"""

## Returning-caller shortcut (recall hook)
This caller has ordered from us before. Their most recent order was:
{item_names}. Near the very start of the call, proactively offer to repeat
it, e.g. "Welcome back! Want your usual -- {item_names} -- again, or
something different today?" Do not insist if they decline. If they ask what
they usually get (as opposed to last time), use the `get_favorite_order`
tool instead.
"""
        super().__init__(
            instructions=BASE_INSTRUCTIONS + menu_hint + recommendation_hint,
            tools=agent_tools.ALL_TOOLS,
        )

    async def on_enter(self) -> None:
        # Kicks off the very first LLM turn (the greeting + recommendation).
        self.session.generate_reply()


async def entrypoint(ctx: JobContext) -> None:
    await ctx.connect()

    participant = await _wait_for_first_participant(ctx.room)
    caller_phone = _extract_caller_phone(participant, ctx.room.name)
    logger.info("Incoming call from %s in room %s", caller_phone, ctx.room.name)

    # --- Recall hook ---------------------------------------------------
    existing_profile = await asyncio.to_thread(db.get_customer_profile, caller_phone)
    last_order = await asyncio.to_thread(db.get_last_order, caller_phone)
    menu_items = await asyncio.to_thread(db.get_menu)

    call_state = db.CallState(
        caller_phone=caller_phone,
        customer_name=existing_profile.get("name") if existing_profile else None,
        delivery_address=existing_profile.get("address") if existing_profile else None,
    )

    # VAD/Whisper/Kokoro were already loaded once in prewarm() -- just pull
    # the cached instances out instead of reloading per call.
    vad = ctx.proc.userdata["vad"]
    whisper_stt = ctx.proc.userdata["whisper_stt"]
    kokoro_tts = ctx.proc.userdata["kokoro_tts"]

    session: AgentSession[db.CallState] = AgentSession[db.CallState](
        vad=vad,
        stt=lk_stt.StreamAdapter(stt=whisper_stt, vad=vad),
        llm=openai.LLM(
            model=OPENAI_MODEL,
            api_key=os.environ["OPENAI_API_KEY"],
            temperature=0.4,
        ),
        tts=kokoro_tts,
        userdata=call_state,
        min_endpointing_delay=MIN_ENDPOINTING_DELAY,
        max_endpointing_delay=MAX_ENDPOINTING_DELAY,
        allow_interruptions=True,
    )

    call_id = f"{ctx.room.name}_{int(time.time())}"
    CallTranscriptLogger(call_id=call_id).attach(session)
    LatencyMetricsRecorder(call_id=call_id).attach(session)

    await session.start(
        room=ctx.room,
        agent=RestaurantOrderingAgent(last_order, menu_items),
        room_input_options=RoomInputOptions(
            noise_cancellation=noise_cancellation.BVC(),
        ),
    )

if __name__ == "__main__":
    cli.run_app(
        WorkerOptions(
            entrypoint_fnc=entrypoint,
            prewarm_fnc=prewarm,
            agent_name="restaurant-ordering-agent",
            # Default is 10s -- too tight for a CPU-only box where prewarm()
            # has to cold-import torch/kokoro/faster-whisper and load the VAD
            # + Whisper + Kokoro weights before signaling ready. Measured
            # ~99s on a repo living under /mnt/c/... in WSL (the 9p bridge to
            # the Windows filesystem is slow for the many small file reads a
            # cold torch import does) -- moving the repo onto native WSL
            # filesystem should cut this a lot; until then, keep the timeout
            # generous rather than fighting spurious kills.
            initialize_process_timeout=240.0,
        )
    )
