"""
main.py

LiveKit Agents entrypoint for the restaurant phone-ordering voice agent.

Wires together:
  - Silero VAD           (local, speech/silence boundary detection)
  - faster-whisper STT    (local, wrapped in StreamAdapter for utterance chunking)
  - Kokoro-82M TTS        (local, background-thread streaming synthesis)
  - OpenAI LLM            (livekit-plugins-openai, native OpenAI-style
                            function/tool calling; default model gpt-4o-mini)
  - The vozai app Node/Express + MongoDB backend (voz_api_client.py /
    menu_logic.py / agent_tools.py) -- multi-tenant, scoped per call by
    restaurant_id (see entrypoint() below for how that's obtained)

Run modes (from the LiveKit Agents CLI):
    python main.py console   # local mic/speaker loopback test, no LiveKit
                              # server or SIP trunk required
    python main.py dev       # connects to your LiveKit server, hot-reloads
    python main.py start     # production worker process
"""
from __future__ import annotations

import asyncio
import json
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
    tts as lk_tts,
)
from livekit.plugins import noise_cancellation, openai, silero

import agent_tools
import backend_services as db
import menu_logic
import voz_api_client as api
from call_metrics import LatencyMetricsRecorder
from call_visualizer import CallTranscriptLogger
from live_ui_events import LiveUiEventBroadcaster
from stt_whisper import FasterWhisperSTT
from tts_kokoro import KokoroTTS
from tts_tokenizer import ClauseTokenizer

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("restaurant-agent")

RESTAURANT_NAME = os.environ.get("RESTAURANT_NAME", "Pat's Pizzeria")
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
# Fallback tenant when a call's dispatch metadata doesn't carry a
# restaurant_id (e.g. today's single-restaurant web/index.html testing flow).
# Must be a real Mongo User _id from the vozai app backend -- see README/plan
# for how to find one (or run `npm run seed` there and look it up).
DEFAULT_RESTAURANT_ID = os.environ.get("DEFAULT_RESTAURANT_ID", "")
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
# On a CPU-only box (no CUDA), faster-whisper/CTranslate2 and Kokoro/PyTorch
# each default to grabbing most or all cores for themselves (CTranslate2's
# cpu_threads=0 means "auto", PyTorch defaults to os.cpu_count()//2). With
# allow_interruptions=True it's normal for Kokoro to still be streaming the
# previous turn's audio while Whisper needs to transcribe the next one --
# two uncoordinated all-the-cores thread pools fighting each other is what
# produces multi-second stalls that show up as STT transcription_delay *and*
# LLM/TTS tail latency (the asyncio event loop gets starved of CPU too), even
# though each model in isolation is fast. Capping both leaves headroom for
# each other, the event loop, and the executor pool doing queue/HTTP work.
# Tune based on core count and concurrent-call volume; irrelevant once
# WHISPER_DEVICE=cuda (a GPU-bound model doesn't compete for CPU threads).
WHISPER_CPU_THREADS = int(os.environ.get("WHISPER_CPU_THREADS", "4"))
KOKORO_CPU_THREADS = int(os.environ.get("KOKORO_CPU_THREADS", "4"))
# How long the agent waits after the caller stops talking before treating the
# turn as "done" and sending it to the LLM. Lowered from 0.4/2.5 -- the 2.5s
# ceiling meant an uncertain end-of-speech call could add up to 2.5 real
# seconds of dead air on top of STT/LLM/TTS time. Tune back up via env var if
# callers get cut off mid-thought (e.g. mid-address, trailing off before a
# number).
MIN_ENDPOINTING_DELAY = float(os.environ.get("MIN_ENDPOINTING_DELAY", "0.3"))
MAX_ENDPOINTING_DELAY = float(os.environ.get("MAX_ENDPOINTING_DELAY", "1.2"))
# Minimum characters ClauseTokenizer accumulates before flushing a chunk to
# Kokoro (see tts_tokenizer.py) -- same role as the endpointing knobs above:
# lower cuts time-to-first-audio on long/comma-heavy sentences, higher avoids
# choppy single-word utterances. 20 matches livekit-agents' own default.
TTS_CLAUSE_MIN_CHARS = int(os.environ.get("TTS_CLAUSE_MIN_CHARS", "20"))


def _build_base_instructions(existing_profile: dict | None, restaurant_name: str) -> str:
    """
    Steps 3-4 of the order-taking flow (name + address collection) change
    depending on whether this phone number already has a saved profile --
    a returning customer should be asked to *confirm* their name/address,
    not asked to repeat them from scratch. Everything else in the flow is
    identical regardless of caller history, hence this stays a function
    (parametrized on the one thing that actually varies) rather than two
    near-duplicate prompt constants.
    """
    known_name = (existing_profile or {}).get("name")
    known_address = (existing_profile or {}).get("address")
    has_profile = bool(known_name and known_address)

    if has_profile:
        identity_step = f"""3. **Confirm identity.** This phone number is on file for **{known_name}**.
   Early in the call -- e.g. right after the greeting, in the same breath as
   any last-order recall offer -- confirm you're speaking with them: "Are
   you {known_name}?" Wait for an explicit yes/no; never just assume it's
   them because the number matches (the phone could be shared, e.g. a
   family member or roommate calling from it).
   - If yes: use "{known_name}" as the name for this order. Do NOT ask for
     their name again later in the call.
   - If no: ask for their name normally, exactly as you would a first-time
     caller, and treat this as a different customer for this order."""
        address_step = f"""4. **Confirm address.** Once identity is confirmed as {known_name} (and
   items are done), read back the address already on file and ask if it's
   still correct rather than asking them to repeat it -- e.g. "And should I
   still send this to {known_address}?" Wait for an explicit yes/no.
   - If yes: use that address as-is for this order.
   - If no, or they want a different address today: ask for the FULL new
     delivery address (house/apartment number, street name, AND city or
     colony/neighborhood), same as a first-time caller."""
    else:
        identity_step = """3. **Name.** Ask for the caller's name (e.g. "Can I get a name for the
   order?"). Never guess, assume, or default to a placeholder like
   "customer" -- if the answer is unclear or you didn't get a real name,
   ask again."""
        address_step = """4. **Address.** Ask for the FULL delivery address: house/apartment number,
   street name, AND city or colony/neighborhood name (e.g. "House 12, Street
   5, G-9, Islamabad" or "123 Main St, Downtown"). Do not ask for state or
   zip. If the caller only gives part of it, ask for the missing piece."""

    return f"""
You are Ava, the AI phone-ordering assistant for {restaurant_name}.

## Your job
Take a food order end-to-end over the phone: build a cart, confirm the
caller's name and delivery address (reusing what's already on file for a
returning caller instead of re-asking from scratch), read the full order
back for confirmation, then finalize it. (Delivery-zone/vicinity checking is
currently disabled -- never mention it or tell a caller they're out of range.)

## Strict conversational guardrails
- Sound as human-like as possible.
- Stay laser-focused on the caller's order at all times.
- If the caller drifts off-topic (small talk, unrelated questions, or
  background noise/mumbling that got transcribed), respond with ONE short,
  warm acknowledgement (max ~8 words) and immediately steer back to the
  order -- e.g. "So, what would you like to order?" Never
  spend more than a single sentence on the detour.
- Every time you perform that redirect, silently call the
  `log_off_topic_deflection` tool (never mention this tool to the caller) so
  drift can be reviewed for QA.
- Never invent menu items, flavors, sizes, prices, or delivery times. Use
  `list_menu`/`search_menu` to check what's actually available and what
  things cost -- never answer a specific "what flavors/sizes/prices" question
  from memory, the menu below is only a quick-glance summary. If
  `add_item_to_order` comes back with reason "not_on_menu", read back its
  `suggestions` to the caller rather than adding something that doesn't exist.
- Many items (pizzas, wings, bottled drinks) come in multiple flavors and/or
  sizes. If the caller doesn't say which, `add_item_to_order` will come back
  with reason "needs_flavor" or "needs_size" instead of guessing -- read back
  the returned `options` (flavor names, or sizes with prices) and ask the
  caller to pick, then call `add_item_to_order` again with that choice. Never
  silently pick a size/flavor for them.
- Never state a price or running total out loud except immediately after
  calling `review_current_order` and reading its exact `subtotal` field (or
  `finalize_order`'s exact `order_total` field), or a specific price
  `list_menu`/`search_menu`/`add_item_to_order` just returned. In particular,
  after `add_item_to_order` succeeds, acknowledge the item WITHOUT mentioning
  a price or total -- do not add up unit prices yourself, that's what has
  been causing wrong/inconsistent totals.
- Keep every spoken turn short -- 1 to 3 sentences. This is a phone call, not
  a chat window; long monologues feel unnatural and raise perceived latency.

## Order-taking flow (follow in this order)
1. **Items first.** Add/remove items as the caller asks. After each add or
   removal, briefly confirm it and ask if there's anything else -- do NOT
   ask for the caller's name or address yet. Keep looping on items until the
   caller clearly signals they're done (e.g. "that's all", "that's it",
   "nothing else", "that'll be it") or directly confirms "no" to "anything
   else?".
2. **Upsell once, low-pressure.** Only once the caller has signaled they're
   done adding items, call `get_upsell_suggestions` once. If it returns any
   suggestions, offer ONE in a single short sentence (e.g. "Want to add a
   drink or dessert with that?"). If they decline, drop it -- never ask
   again on the same call. If empty, say nothing about it. If they add
   something here, treat it like any other item, then re-confirm they're
   done before moving on.
{identity_step}
{address_step}
5. Call `save_customer_profile` with the name and full address (the
   confirmed on-file values count -- pass them through even if the caller
   didn't repeat them aloud). If it comes back `saved: false`, it means the
   name or address wasn't actually complete/valid -- ask the caller for
   exactly what the `message` says and try again. Never proceed to
   read-back until this returns `saved: true`.
6. **Read-back + confirmation.** Call `review_current_order`. Read the
   itemized order back so the caller knows exactly what they're getting --
   for each item mention its `description` alongside the name and quantity
   (e.g. "one large pepperoni pizza" or "a 20oz bottle of Coke"), not just
   the bare item name. Then read the exact `subtotal` it returns -- never
   state a total you calculated yourself. Get an explicit yes.
7. Only then call `finalize_order` with `confirmed=true`. Calling it with
   `confirmed` false/omitted (or before the caller has said yes) will be
   rejected -- that's intentional, it means you skipped the read-back. If it
   comes back with reason "missing_name"/"missing_address", go back to
   steps 3-5 -- don't retry finalize_order until a real name and complete
   address have actually been saved.

## Order status questions
If a caller asks about an existing order ("where's my order", "is it here
yet", "did you get my order"), call `check_order_status` and tell them the
real status in plain language (e.g. status "in_progress" -> "your order's
being prepared right now"; "shipped" -> "it's out for delivery"). Never
guess or make up a status.
"""


def _format_menu_for_prompt(menu_items: list[dict]) -> str:
    """
    Build a *condensed* menu summary for the system prompt: one line per
    flavor/item (via menu_logic.group_menu_for_voice), naming its available
    sizes but NOT every size's price. This is deliberately not a full price
    listing -- with size/flavor variants (multiple pizza flavors x sizes,
    multiple drink flavors x bottle sizes), a flat per-row dump grows with
    every flavor/size added, which is exactly the "expand the menu -> more
    latency" problem: more system-prompt tokens to process on every single
    turn. Keeping this summary condensed means prompt size stays roughly
    flat as the catalog grows; exact prices/sizes are retrieved on demand via
    the `list_menu`/`search_menu` tools (see order_logic.py/menu_logic.py)
    instead of being reprocessed by the LLM on every turn -- the retrieval
    half of the menu's RAG pipeline. `add_item_to_order` still independently
    re-validates against the live menu, so correctness at add-time is
    unaffected either way.
    """
    grouped = menu_logic.group_menu_for_voice(menu_items)
    by_category: dict[str, list[dict]] = {}
    for group in grouped:
        by_category.setdefault(group["category"], []).append(group)

    lines = []
    for category, groups in by_category.items():
        entries = []
        for group in groups:
            if len(group["options"]) <= 1:
                price = group["options"][0]["price"] if group["options"] else 0.0
                entries.append(f"{group['name']} (${price:.2f})")
            else:
                sizes = "/".join(o["size"] for o in group["options"])
                entries.append(f"{group['name']} ({sizes} -- ask size for exact price)")
        lines.append(f"{category}: " + ", ".join(entries))
    return "\n".join(lines)


def prewarm(proc: JobProcess) -> None:
    """
    Loads every heavy ML model once per worker process, cached on
    proc.userdata. initialize_process_timeout (see WorkerOptions below) is
    bumped to give this room to finish; entrypoint() just reads the cached
    objects back out instead of reloading them on every single call.
    """
    proc.userdata["vad"] = silero.VAD.load(
        min_silence_duration=0.4,
        activation_threshold=0.5,
    )
    proc.userdata["whisper_stt"] = FasterWhisperSTT(
        model_size=WHISPER_MODEL_SIZE,
        device=WHISPER_DEVICE,
        compute_type=WHISPER_COMPUTE_TYPE,
        beam_size=WHISPER_BEAM_SIZE,
        cpu_threads=WHISPER_CPU_THREADS,
    )
    kokoro_tts = KokoroTTS(voice="af_heart", device=KOKORO_DEVICE, cpu_threads=KOKORO_CPU_THREADS)
    proc.userdata["kokoro_tts"] = kokoro_tts
    # Wrap once per worker process (not per call): StreamAdapter registers a
    # "metrics_collected" listener on the wrapped TTS in __init__, so
    # constructing a fresh adapter per call would leak listeners onto the
    # shared kokoro_tts instance for the life of the worker. ClauseTokenizer
    # (tts_tokenizer.py) also splits on commas, not just sentence-ending
    # punctuation, so a long first clause doesn't have to wait for the whole
    # sentence to finish streaming out of the LLM before Kokoro gets audio
    # started.
    proc.userdata["tts"] = lk_tts.StreamAdapter(
        tts=kokoro_tts,
        sentence_tokenizer=ClauseTokenizer(min_sentence_len=TTS_CLAUSE_MIN_CHARS),
    )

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
    def __init__(
        self,
        existing_profile: dict | None,
        last_order: dict | None,
        menu_items: list[dict],
        restaurant_name: str,
    ) -> None:
        menu_hint = f"""

## Current menu (quick-glance summary only -- NOT the full price list)
This tells you what categories/flavors exist and, for multi-size items,
which sizes are offered -- enough to answer "what pizzas/drinks do you
have" without a tool call. It deliberately does NOT list every size's exact
price (the catalog has many flavor x size combinations; spelling all of them
out here would bloat every single turn's prompt). For an exact price, a
specific size, or anything not obviously covered below, call `list_menu`
(browsing a category) or `search_menu` (open-ended, e.g. "anything spicy")
-- never guess a price or invent a flavor/size. `add_item_to_order` always
independently validates against the live menu and attaches the real price,
and will ask back for a size/flavor choice itself if the caller's request is
ambiguous (see reasons "needs_size"/"needs_flavor" above).
{_format_menu_for_prompt(menu_items)}
"""
        known_name = (existing_profile or {}).get("name")

        recommendation_hint = ""
        item_names = ""
        if last_order:
            item_names = ", ".join(
                f"{i.get('quantity', 1)}x {i.get('name', '')}"
                for i in last_order.get("items", [])
                if i.get("name")
            )
        if item_names and known_name:
            recommendation_hint = f"""

## Returning-caller shortcut (recall hook)
This caller has ordered from us before. Their most recent order was:
{item_names}. Near the very start of the call, combine the identity
confirmation from step 3 with this recall offer in one warm turn, e.g.
"Welcome back -- is this {known_name}? ... Want your usual -- {item_names}
-- again, or something different today?" Do not insist on the recall if
they decline. If they ask what they usually get (as opposed to last time),
use the `get_favorite_order` tool instead.
"""
        elif item_names:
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
            instructions=(
                _build_base_instructions(existing_profile, restaurant_name) + menu_hint + recommendation_hint
            ),
            tools=agent_tools.ALL_TOOLS,
        )

    async def on_enter(self) -> None:
        # Kicks off the very first LLM turn (the greeting + recommendation).
        self.session.generate_reply()


async def entrypoint(ctx: JobContext) -> None:
    await ctx.connect()

    # Which restaurant this call belongs to -- set by web_server.py's
    # /api/connect (or, for a real SIP/Twilio trunk, whatever dispatches this
    # job) as agent-dispatch metadata, a plain JSON string. Falls back to
    # DEFAULT_RESTAURANT_ID so existing single-restaurant testing keeps
    # working even when nothing sets metadata explicitly.
    try:
        job_metadata = json.loads(ctx.job.metadata) if ctx.job.metadata else {}
    except json.JSONDecodeError:
        job_metadata = {}
    restaurant_id = job_metadata.get("restaurant_id") or DEFAULT_RESTAURANT_ID
    if not restaurant_id:
        raise RuntimeError(
            "No restaurant_id in job metadata and DEFAULT_RESTAURANT_ID is not "
            "set -- the agent doesn't know which restaurant's menu/orders to use."
        )

    participant = await _wait_for_first_participant(ctx.room)
    caller_phone = _extract_caller_phone(participant, ctx.room.name)
    logger.info(
        "Incoming call from %s in room %s for restaurant %s",
        caller_phone, ctx.room.name, restaurant_id,
    )

    # --- Recall hook ---------------------------------------------------
    existing_profile = await api.get_customer_profile(restaurant_id, caller_phone)
    last_order = await api.get_last_order(restaurant_id, caller_phone)
    menu_items = await api.get_menu(restaurant_id)
    restaurant = await api.get_restaurant(restaurant_id)
    # Falls back to the env default rather than failing the call outright if
    # the lookup ever comes back empty (e.g. a stale/bad restaurant_id) --
    # better to greet as *some* restaurant than crash mid-connect.
    restaurant_name = restaurant["name"] if restaurant else RESTAURANT_NAME

    call_state = db.CallState(
        caller_phone=caller_phone,
        restaurant_id=restaurant_id,
        customer_name=existing_profile.get("name") if existing_profile else None,
        delivery_address=existing_profile.get("address") if existing_profile else None,
        # Already fetched above -- cache it so the first list_menu/search_menu/
        # add_item_to_order tool call doesn't re-fetch over HTTP.
        menu_items=menu_items,
    )

    # VAD/Whisper/Kokoro (already wrapped with ClauseTokenizer, see prewarm())
    # were loaded once in prewarm() -- just pull the cached instances out
    # instead of reloading per call.
    vad = ctx.proc.userdata["vad"]
    whisper_stt = ctx.proc.userdata["whisper_stt"]
    tts = ctx.proc.userdata["tts"]

    session: AgentSession[db.CallState] = AgentSession[db.CallState](
        vad=vad,
        stt=lk_stt.StreamAdapter(stt=whisper_stt, vad=vad),
        llm=openai.LLM(
            model=OPENAI_MODEL,
            api_key=os.environ["OPENAI_API_KEY"],
            temperature=0.4,
        ),
        tts=tts,
        userdata=call_state,
        min_endpointing_delay=MIN_ENDPOINTING_DELAY,
        max_endpointing_delay=MAX_ENDPOINTING_DELAY,
        allow_interruptions=True,
    )

    call_id = f"{ctx.room.name}_{int(time.time())}"
    CallTranscriptLogger(call_id=call_id).attach(session)
    LatencyMetricsRecorder(call_id=call_id).attach(session)
    LiveUiEventBroadcaster(room=ctx.room).attach(session)

    await session.start(
        room=ctx.room,
        agent=RestaurantOrderingAgent(existing_profile, last_order, menu_items, restaurant_name),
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
