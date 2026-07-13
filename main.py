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
# Kokoro stays on CPU by default (see tts_kokoro.py for the cuDNN rationale).
KOKORO_DEVICE = os.environ.get("KOKORO_DEVICE", "cpu")


BASE_INSTRUCTIONS = f"""
You are Ava, the AI phone-ordering assistant for {RESTAURANT_NAME}.

## Your job
Take a food order end-to-end over the phone: build a cart, collect the
caller's name and delivery address, verify the address is inside the
delivery zone, read the full order back for confirmation, then finalize it.

## Strict conversational guardrails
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
- Keep every spoken turn short -- 1 to 3 sentences. This is a phone call, not
  a chat window; long monologues feel unnatural and raise perceived latency.
- Always read back the full order (items, quantities, address) out loud
  BEFORE calling `finalize_order`.
- If `check_delivery_zone` or `save_customer_profile` reports the address is
  outside the delivery zone, apologize, explain delivery isn't available
  there, and offer pickup instead of silently continuing the order.
"""


def prewarm(proc: JobProcess) -> None:
    """
    Modified Prewarm: Only load the lightweight database initialization here
    so console mode boots up instantly under the 10-second strict window.
    The massive ML weight objects will load dynamically inside the entrypoint.
    """
    db.init_db()
    logger.info("Prewarm complete: Database ready. Deferring heavy ML allocation to entrypoint.")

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
    def __init__(self, favorite: dict | None) -> None:
        recommendation_hint = ""
        if favorite and favorite.get("has_history"):
            recommendation_hint = f"""

## Returning-caller shortcut (recommender hook)
This caller has ordered from us before. Their single most-frequently-ordered
item is "{favorite['name']}" (present in {favorite['order_count']} past
orders). Near the very start of the call, proactively offer it as a
one-tap shortcut, e.g. "Welcome back! Want your usual {favorite['name']}
again, or something different today?" Do not insist if they decline.
"""
        super().__init__(
            instructions=BASE_INSTRUCTIONS + recommendation_hint,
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

    # --- Recommender hook --------------------------------------------------
    existing_profile = db.get_customer_profile(caller_phone)
    favorite_item = db.get_favorite_item(caller_phone)
    favorite_payload = {"has_history": bool(favorite_item), **(favorite_item or {})}

    call_state = db.CallState(
        caller_phone=caller_phone,
        customer_name=existing_profile.get("name") if existing_profile else None,
        delivery_address=existing_profile.get("address") if existing_profile else None,
    )

    # --- DYNAMIC LAZY LOADING FOR CONSOLE COMPATIBILITY -------------------
    logger.info("Allocating voice engine pipelines inside active worker loop... ⏳")
    
    # Load VAD, Whisper, and Kokoro weights here, safely inside the active session context
    vad = silero.VAD.load(
        min_silence_duration=0.4,
        activation_threshold=0.5,
    )
    # GPU-resident Whisper, driven entirely by the WHISPER_* env vars so the
    # model/device/precision can be tuned for the host without a code change.
    whisper_stt = FasterWhisperSTT(
        model_size=WHISPER_MODEL_SIZE,
        device=WHISPER_DEVICE,
        compute_type=WHISPER_COMPUTE_TYPE,
    )
    kokoro_tts = KokoroTTS(voice="af_heart", device=KOKORO_DEVICE)
    
    logger.info("All engine components resident in memory! Launching session framework. 🚀")
    # ----------------------------------------------------------------------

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
        min_endpointing_delay=0.4,
        max_endpointing_delay=2.5,
        allow_interruptions=True,
    )

    call_id = f"{ctx.room.name}_{int(time.time())}"
    CallTranscriptLogger(call_id=call_id).attach(session)

    await session.start(
        room=ctx.room,
        agent=RestaurantOrderingAgent(favorite_payload),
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
        )
    )
