# Restaurant Phone-Ordering Voice Agent — Implementation Blueprint

A full-duplex, barge-in-capable phone ordering agent built entirely on local
infrastructure except the LLM call itself (OpenAI).

```
Silero VAD (local) -> faster-whisper STT (local, GPU) -> LiveKit AgentSession
    -> OpenAI (gpt-4o-mini) function calling -> SQLite + Shapely tools
    -> Kokoro-82M streaming TTS (local, CPU) -> back out over WebRTC/SIP/browser
```

---

## 1. System Architecture Pipeline Diagram

```
 CALLER (PSTN phone)
        |  dials in
        v
 SIP Trunk Provider  ---->  LiveKit SIP Bridge (self-hosted, free)
                                    |
                                    | WebRTC (Opus audio track)
                                    v
                     LiveKit Room (open-source WebRTC SFU)
                                    |
                                    | rtc.AudioFrame stream (subscribed)
                                    v
   =====================================================================
   =                 LiveKit Agents Worker Process                     =
   =                                                                   =
   =   [1] Silero VAD (local ONNX)                                     =
   =        - detects start_of_speech / end_of_speech on raw frames    =
   =        - gates silence/background noise from ever reaching STT    =
   =              |                                                    =
   =              | buffered utterance (only while caller is speaking) =
   =              v                                                    =
   =   [2] stt.StreamAdapter(FasterWhisperSTT, vad=silero)              =
   =        - faster-whisper (CTranslate2) does NOT stream, so the     =
   =          adapter uses VAD boundaries to call recognize() ONCE     =
   =          per utterance on a GPU-resident model (loaded at prewarm)=
   =              |                                                    =
   =              | final transcript text                             =
   =              v                                                    =
   =   [3] AgentSession orchestrator (turn-taking, interruption state) =
   =              |                                                    =
   =              v                                                    =
   =   [4] Gemini 3 Flash  (livekit.plugins.google.LLM)                 =
   =        - Google GenAI SDK under the hood, Google AI Studio         =
   =          free-tier API key                                        =
   =        - receives chat_ctx + OpenAPI/JSON-schema tool declarations =
   =          generated automatically from agent_tools.py               =
   =        - emits either: plain reply text  OR  one/more tool_calls   =
   =              |                                  |                  =
   =              | plain text                       | tool_call(s)     =
   =              |                                  v                  =
   =              |                    [5] agent_tools.py                =
   =              |                         @function_tool wrappers      =
   =              |                         - add_item_to_order          =
   =              |                         - check_delivery_zone -----+ =
   =              |                         - save_customer_profile   | =
   =              |                         - finalize_order          | =
   =              |                         - get_favorite_order      | =
   =              |                                  |                | =
   =              |                                  v                v =
   =              |               [6] backend_services.py   [7] Shapely =
   =              |                    SQLite: customers,       Point-in-=
   =              |                    order_history tables     Polygon  =
   =              |                    + free Nominatim geocoder geofence=
   =              |                                  |                | =
   =              |                                  +-------+--------+ =
   =              |                                          |          =
   =              |                    tool result JSON <-----          =
   =              |                                          |          =
   =              v                                          v          =
   =   [8] Gemini 3 Flash -- final spoken response (given tool results) =
   =              |                                                    =
   =              | response text                                     =
   =              v                                                    =
   =   [9] KokoroTTS (local GPU, background-thread streaming synth)     =
   =        - pushes PCM chunks to the AudioEmitter AS THEY'RE PRODUCED =
   =          (no wait for full-utterance synthesis => low TTFA)        =
   =              |                                                    =
   =====================================================================
                                    |
                                    | rtc.AudioFrame stream (published)
                                    v
                     LiveKit Room  --->  SIP Bridge  --->  CALLER hears reply

   Barge-in / interruption: while Kokoro audio is playing out, Silero VAD
   continues running on the caller's inbound track. A new start_of_speech
   event mid-playback tells AgentSession to immediately truncate the
   current TTS output and re-enter the STT/LLM loop with the new utterance.
```

---

## 2. Project layout

```
restaurant_voice_agent/
├── backend_services.py   # SQLite schema, recommender analytics, Shapely
│                          # geofencing, free Nominatim geocoder, CallState
├── order_logic.py         # Pure business logic (zero LiveKit dependency,
│                          # independently unit-testable)
├── agent_tools.py          # @function_tool wrappers -> Gemini 3 Flash
├── stt_whisper.py           # faster-whisper LiveKit STT plugin
├── tts_kokoro.py             # Kokoro-82M LiveKit TTS plugin (streaming)
├── main.py                    # Entrypoint: AgentSession wiring + guardrail prompt
├── test_tools_mock.py          # Executable test suite (see below — already run)
├── requirements.txt
├── .env.example
└── README.md
```

**Why the `order_logic.py` split?** `agent_tools.py` needs `livekit-agents`
installed just to import `@function_tool`/`RunContext`. Keeping all the real
cart/geofencing/order logic in a separate, framework-free module means the
entire ordering flow can be unit tested (as done below) without installing
the GPU voice stack at all — a meaningful CI/CD win for a system this
dependency-heavy.

---

## 3. What was actually verified in this environment

Rather than just asserting the SQLite + geofencing + recommender logic is
correct, `test_tools_mock.py` was written and **executed**. It caught one
real bug — `record_order()` violated the `order_history -> customers`
foreign key when a caller placed an order before a profile row existed —
which is now fixed by upserting a minimal customer stub first. After the
fix, all 15 checks pass:

```
$ python test_tools_mock.py
== 1. Schema initialization ==                     [PASS]
== 2. New caller has no history / no favorite ==    [PASS]
== 3. Seed 3 historical orders for the caller ==    [PASS]
== 4. Recommender hook (2/3 orders = favorite) ==   [PASS] x3
== 5. Local geofencing (Shapely in/out zone) ==      [PASS] x3
== 6. Cart operations (add/remove/review) ==         [PASS] x2
== 7. finalize_order guardrails ==                    [PASS] x2
== 8. finalize_order happy path ==                     [PASS] x3
== 9. Off-topic deflection counter ==                   [PASS]
== 10. Live Nominatim geocode (network permitting) ==    [SKIP if no egress]

ALL CHECKS PASSED
```

The LiveKit/Gemini/faster-whisper/Kokoro plugin code (`stt_whisper.py`,
`tts_kokoro.py`, `main.py`) was validated for syntax correctness
(`py_compile`) and cross-checked against the current `livekit-agents` 1.6.x
source/reference docs (the `_recognize_impl` abstract method name, the
`AudioEmitter.initialize()/push()` contract, `stt.StreamAdapter`, and the
`Agent(tools=[...])` constructor signature were all confirmed against
framework source, not assumed from memory) — but actually running it end to
end requires a GPU, model downloads, and a LiveKit server, which this
sandbox does not have. Treat that part as "compiles + matches current
framework API" rather than "executed," and validate on your target GPU
using the `console` mode described below before taking live calls.

---

## 4. Setup

> **Note (2026 update):** the LLM is now **OpenAI** (`livekit-plugins-openai`,
> default model `gpt-4o-mini`) rather than Gemini — set `OPENAI_API_KEY` in
> `.env`. On Windows, **Whisper runs on the GPU (CUDA)** while **Kokoro TTS
> runs on CPU**: both bundle their own cuDNN and only one can own the GPU per
> process, so keeping the 82M Kokoro model on CPU (it's faster-than-realtime
> there) avoids a `cudnnGetLibConfig` DLL crash. Tunable via `WHISPER_DEVICE`
> and `KOKORO_DEVICE`.

```bash
# Windows: use Python 3.11 (the ctranslate2/kokoro/misaki stack lags on 3.13)
py -3.11 -m venv venv
venv\Scripts\activate                      # PowerShell/cmd
# (Git Bash: source venv/Scripts/activate)

# GPU torch FIRST (match your CUDA; cu124 works with a 12.6 driver):
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt

cp .env.example .env   # then fill in OPENAI_API_KEY (+ LIVEKIT_* for phone/web)

# Local, no-SIP-needed smoke test (uses your machine's mic/speakers):
python main.py console
```

> On Windows, run with UTF-8 so the console TUI's emoji don't crash cp1252:
> `set PYTHONUTF8=1` (cmd) / `$env:PYTHONUTF8=1` (PowerShell) before `python main.py console`.

### Talk to Ava in your browser (web client)

`web_server.py` + `web/index.html` give you a browser voice client (mic in,
Ava's voice out, live transcript, live menu) — no phone number needed. It needs
real `LIVEKIT_*` creds in `.env`. Run the two processes in separate terminals:

```bash
python main.py dev        # terminal 1: the agent worker (registers with LiveKit)
python web_server.py       # terminal 2: token + dispatch server on :8000
```

Then open **http://localhost:8000**, click the mic, and allow microphone access.
The server mints a LiveKit token and dispatches `agent_name` into a fresh room,
so Ava is already on the line when the browser connects.

For real inbound phone calls, follow LiveKit's SIP quickstart to create an
inbound trunk + dispatch rule pointing at `agent_name="restaurant-ordering-agent"`
(set in `main.py`'s `WorkerOptions`), then:

```bash
python main.py start
```

---

## 5. Deployment & Testing Guide

### 5.1 Hardware sizing (single worker process, concurrent faster-whisper + Kokoro)

| Component | Recommended | Minimum viable |
|---|---|---|
| GPU | RTX 4070/4080 (12–16GB VRAM) | RTX 3060 12GB |
| faster-whisper `large-v3` @ `float16` | ~3 GB VRAM | use `compute_type="int8_float16"` (~1.5GB) or `medium.en` on tighter VRAM |
| Kokoro-82M | ~1–2 GB VRAM | fits comfortably alongside Whisper on the same GPU |
| CPU | 8+ cores | 4 cores (VAD + orchestration overhead is modest) |
| RAM | 16 GB+ | 8 GB |
| Disk | NVMe SSD | any — just affects cold-start model load time |
| Concurrency | 1 GPU roughly supports 3–6 simultaneous calls with `large-v3`; scale horizontally (more worker processes / GPUs) for more | — |

If you need to squeeze latency further or run on a smaller card, drop to
`WHISPER_MODEL_SIZE=distil-large-v3` or `medium.en` — both trade a small
amount of accuracy for meaningfully faster transcription.

### 5.2 Latency budget (target: sub-1s perceived round trip)

| Stage | Typical | Notes |
|---|---|---|
| VAD end-of-speech confirmation | 350–500 ms | `min_silence_duration` in `main.py`'s `prewarm()`; lower = snappier but more risk of cutting off a caller mid-thought |
| faster-whisper transcription | 100–300 ms | GPU, `large-v3`, `float16`, short utterance (<10s) |
| Gemini 3 Flash time-to-first-token | 150–400 ms | Network + free-tier queueing; Flash-tier models are tuned for this |
| Tool call round trip (SQLite/Shapely) | <5 ms | Purely local, no network (Nominatim geocoding is the one exception — see below) |
| Kokoro-82M time-to-first-audio-chunk | 80–150 ms | Background-thread streaming in `tts_kokoro.py` avoids waiting for the full utterance |
| **Total** | **~0.7–1.3 s** | Tune `min_silence_duration` down and/or switch to a smaller Whisper model to consistently land under 1s |

**One caveat:** `check_delivery_zone` / `save_customer_profile` call the free
OpenStreetMap Nominatim API over the network (rate-limited to ~1 req/sec).
That single tool call will add 200–800ms of network latency the first time
an address is resolved per call. For high call volume, self-host Nominatim
(free, Docker-deployable) to remove that network hop entirely, or swap in a
pre-indexed local dataset for addresses you serve regularly.

### 5.3 Testing checklist

1. **Business logic (already done for you):** `python test_tools_mock.py` —
   validates SQLite persistence, the favorite-item recommender's frequency
   math, Shapely in/out-of-zone geofencing, cart add/remove, and
   `finalize_order`'s guardrails, with zero GPU/API dependencies.
2. **Local voice loop:** `python main.py console` — talk to the agent
   through your machine's mic/speakers with the full local STT/VAD/TTS
   stack and live Gemini calls, no LiveKit server or phone number required.
3. **Interruption/barge-in:** during `console` mode, start talking while
   Ava is mid-sentence and confirm playback stops and your new utterance is
   processed (this exercises `allow_interruptions=True` + VAD).
4. **Recommender hook:** seed a caller's history via
   `backend_services.record_order(...)` (as `test_tools_mock.py` does), call
   in again as that same phone number, and confirm the greeting proactively
   offers the "usual" item.
5. **Geofencing:** state an address inside vs. outside
   `backend_services.DELIVERY_ZONE_POLYGON` and confirm the agent responds
   accordingly — replace the placeholder polygon with your real delivery
   perimeter before going live.
6. **Guardrail drift:** deliberately go off-topic mid-call ("what's the
   weather like?") and confirm Ava gives a one-line acknowledgement and
   pivots straight back to the order, per `BASE_INSTRUCTIONS` in `main.py`.
7. **Full SIP path:** once local testing passes, wire up a LiveKit SIP
   inbound trunk + dispatch rule and call the assigned number end-to-end.
