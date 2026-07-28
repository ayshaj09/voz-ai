"""
tts_kokoro.py

A LiveKit Agents TTS plugin wrapping the local Kokoro-82M model (via the
`kokoro` pip package, https://huggingface.co/hexgrad/Kokoro-82M) for fully
offline, ultra-fast speech synthesis.

Kokoro's `KPipeline` is a synchronous Python generator that yields audio
chunks as they're produced (roughly one chunk per sentence/clause). To get
sub-200ms time-to-first-audio inside an asyncio event loop without blocking
it, generation runs on a dedicated background thread and each chunk is
handed to the AudioEmitter the moment it's ready -- we never wait for the
full utterance to finish synthesizing before starting playback.
"""
from __future__ import annotations

import asyncio
import logging
import queue
import threading
from dataclasses import dataclass

import numpy as np
import torch
from kokoro import KPipeline

from livekit.agents import tts, utils

logger = logging.getLogger("tts_kokoro")

KOKORO_SAMPLE_RATE = 24000
_SENTINEL = object()  # marks end-of-stream on the inter-thread queue


@dataclass
class _KokoroOptions:
    voice: str
    lang_code: str
    speed: float


class KokoroTTS(tts.TTS):
    def __init__(
        self,
        *,
        voice: str = "af_heart",
        lang_code: str = "a",  # "a" = American English
        speed: float = 1.0,
        device: str = "cpu",
        cpu_threads: int = 4,
        # PyTorch defaults to os.cpu_count()//2 threads for CPU inference --
        # fine in isolation, but this process also runs faster-whisper's
        # CTranslate2 inference concurrently (see main.py), and it's normal
        # for Kokoro to still be streaming a reply while the next utterance
        # is already being transcribed (allow_interruptions=True). Two
        # uncoordinated all-the-cores thread pools fighting each other is a
        # common source of multi-second stalls despite a tiny, fast model.
        # No effect when device != "cpu".
    ) -> None:
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=False),
            sample_rate=KOKORO_SAMPLE_RATE,
            num_channels=1,
        )
        self._opts = _KokoroOptions(voice=voice, lang_code=lang_code, speed=speed)
        if device == "cpu":
            torch.set_num_threads(cpu_threads)
        logger.info(
            "Loading Kokoro-82M pipeline (lang_code=%s, device=%s, cpu_threads=%s) ...",
            lang_code, device, cpu_threads,
        )
        # Loaded once per worker process (via prewarm_fnc in main.py).
        #
        # Kokoro runs on CPU by default: it's an 82M-param model that
        # synthesizes faster than real-time on CPU, and keeping it off the GPU
        # sidesteps a Windows cuDNN DLL clash with faster-whisper/CTranslate2
        # (both bundle their own cuDNN; only one can win per process, and the
        # loser crashes with "Could not load symbol cudnnGetLibConfig").
        # Whisper — the latency-critical model — keeps the GPU to itself.
        self._pipeline = KPipeline(lang_code=lang_code, device=device)
        logger.info("Kokoro-82M pipeline loaded and resident in memory.")

    @property
    def model(self) -> str:
        return "kokoro-82M"

    @property
    def provider(self) -> str:
        return "kokoro (local)"

    def synthesize(self, text: str, *, conn_options=None) -> "KokoroChunkedStream":
        return KokoroChunkedStream(tts=self, input_text=text, conn_options=conn_options)


class KokoroChunkedStream(tts.ChunkedStream):
    def __init__(self, *, tts: KokoroTTS, input_text: str, conn_options=None) -> None:
        super().__init__(tts=tts, input_text=input_text, conn_options=conn_options)
        self._kokoro_tts: KokoroTTS = tts

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        output_emitter.initialize(
            request_id=utils.shortuuid(),
            sample_rate=KOKORO_SAMPLE_RATE,
            num_channels=1,
            mime_type="audio/pcm",
        )

        # bounded queue => backpressure: the producer thread pauses if the
        # emitter/network can't keep up, instead of buffering unboundedly.
        chunk_queue: "queue.Queue" = queue.Queue(maxsize=8)
        loop = asyncio.get_running_loop()
        opts = self._kokoro_tts._opts
        input_text = self._input_text

        def _produce() -> None:
            try:
                generator = self._kokoro_tts._pipeline(
                    input_text,
                    voice=opts.voice,
                    speed=opts.speed,
                )
                for _graphemes, _phonemes, audio in generator:
                    # Kokoro yields a torch.Tensor (float32, [-1, 1]); pull it
                    # back to CPU/numpy before the int16 PCM conversion. Guard
                    # with hasattr so a plain ndarray still works.
                    if hasattr(audio, "detach"):
                        audio = audio.detach().cpu().numpy()
                    pcm_i16 = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
                    chunk_queue.put(pcm_i16.tobytes())
            except Exception:
                logger.exception("Kokoro synthesis failed for text=%r", input_text)
            finally:
                chunk_queue.put(_SENTINEL)

        producer_thread = threading.Thread(target=_produce, daemon=True)
        producer_thread.start()

        while True:
            pcm_bytes = await loop.run_in_executor(None, chunk_queue.get)
            if pcm_bytes is _SENTINEL:
                break
            output_emitter.push(pcm_bytes)
