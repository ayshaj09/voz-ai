"""
stt_whisper.py

A LiveKit Agents STT plugin wrapping a locally-hosted faster-whisper
(CTranslate2) model.

faster-whisper does not support incremental/streaming transcription -- it
transcribes a complete audio buffer at once. This class therefore declares
`streaming=False` and implements only the abstract `_recognize_impl` method.
In main.py it is wrapped with:

    stt.StreamAdapter(stt=FasterWhisperSTT(...), vad=silero_vad_instance)

`StreamAdapter` uses the shared Silero VAD instance to buffer audio between
start-of-speech and end-of-speech, then calls `recognize()` (-> our
`_recognize_impl`) exactly once per utterance -- which is both the correct
integration point for a non-streaming ASR model and the fastest one (no
partial re-transcription of growing buffers).
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass

import numpy as np
from faster_whisper import WhisperModel

from livekit import rtc
from livekit.agents import stt, utils

logger = logging.getLogger("stt_whisper")

TARGET_SAMPLE_RATE = 16000  # what Whisper models are trained/expect audio at


@dataclass
class _WhisperOptions:
    model_size: str
    device: str
    compute_type: str
    language: str
    beam_size: int
    vad_filter: bool


class FasterWhisperSTT(stt.STT):
    def __init__(
        self,
        *,
        model_size: str = "large-v3",
        device: str = "cuda",
        compute_type: str = "float16",
        language: str = "en",
        beam_size: int = 1,
        vad_filter: bool = False,  # upstream Silero VAD already gates speech vs. silence
        cpu_threads: int = 4,
        # CTranslate2 default (0) auto-detects and grabs most/all cores for
        # intra-op parallelism -- fine in isolation, but this process also
        # runs Kokoro's PyTorch inference concurrently (see main.py), and two
        # uncoordinated all-the-cores thread pools fighting each other is a
        # common source of multi-second stalls despite a small, fast model.
        # No effect when device="cuda" (CTranslate2 ignores it on GPU).
    ) -> None:
        super().__init__(
            capabilities=stt.STTCapabilities(streaming=False, interim_results=False)
        )
        self._opts = _WhisperOptions(
            model_size=model_size,
            device=device,
            compute_type=compute_type,
            language=language,
            beam_size=beam_size,
            vad_filter=vad_filter,
        )
        logger.info(
            "Loading faster-whisper model=%s device=%s compute_type=%s cpu_threads=%s ...",
            model_size, device, compute_type, cpu_threads,
        )
        # Loaded once per worker process (called from prewarm_fnc in main.py),
        # not once per call -- this is a multi-hundred-MB to multi-GB model.
        self._model = WhisperModel(
            model_size,
            device=device,
            compute_type=compute_type,
            cpu_threads=cpu_threads if device == "cpu" else 0,
        )
        logger.info("faster-whisper model loaded and resident in memory.")

    @property
    def model(self) -> str:
        return self._opts.model_size

    @property
    def provider(self) -> str:
        return "faster-whisper (local, CTranslate2)"

    def _buffer_to_16k_mono_float32(self, buffer: utils.AudioBuffer) -> np.ndarray:
        frame = rtc.combine_audio_frames(buffer) if isinstance(buffer, list) else buffer

        if frame.sample_rate != TARGET_SAMPLE_RATE or frame.num_channels != 1:
            resampler = rtc.AudioResampler(
                input_rate=frame.sample_rate,
                output_rate=TARGET_SAMPLE_RATE,
                num_channels=1,
            )
            resampled = list(resampler.push(frame)) + list(resampler.flush())
            frame = rtc.combine_audio_frames(resampled)

        audio_i16 = np.frombuffer(frame.data, dtype=np.int16)
        return audio_i16.astype(np.float32) / 32768.0

    async def _recognize_impl(
        self,
        buffer: utils.AudioBuffer,
        *,
        language: str | None = None,
        conn_options=None,
    ) -> stt.SpeechEvent:
        audio_f32 = self._buffer_to_16k_mono_float32(buffer)
        target_language = language or self._opts.language

        loop = asyncio.get_running_loop()

        def _blocking_transcribe():
            segments, info = self._model.transcribe(
                audio_f32,
                language=target_language,
                beam_size=self._opts.beam_size,
                vad_filter=self._opts.vad_filter,
                condition_on_previous_text=False,
            )
            # `segments` is a lazy generator -- must be consumed inside the
            # worker thread, not back on the event loop.
            full_text = " ".join(seg.text.strip() for seg in segments).strip()
            return full_text, info

        # faster-whisper/CTranslate2 is a synchronous, CPU/GPU-bound call.
        # Running it directly on the event loop would stall every other
        # concurrent call's audio/tool/TTS processing, so it's offloaded to
        # a thread pool executor.
        text, info = await loop.run_in_executor(None, _blocking_transcribe)

        return stt.SpeechEvent(
            type=stt.SpeechEventType.FINAL_TRANSCRIPT,
            alternatives=[
                stt.SpeechData(
                    text=text,
                    language=getattr(info, "language", None) or target_language,
                    confidence=1.0,
                )
            ],
        )
