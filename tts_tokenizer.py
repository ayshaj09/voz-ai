"""
tts_tokenizer.py

A comma-aware sentence tokenizer for streaming LLM text into Kokoro TTS.

livekit-agents' default sentence tokenizers (tokenize.basic.SentenceTokenizer,
and tokenize.blingfire.SentenceTokenizer -- the one actually used by
Agent.default.tts_node for a non-streaming TTS like KokoroTTS) only split on
sentence-ending punctuation (. ! ? and CJK equivalents). A long clause before
the first comma has to wait for the whole sentence to finish streaming out of
the LLM before Kokoro gets anything to synthesize, which shows up directly as
added tts_ttfb / time-to-first-audio on any response with a comma-heavy first
sentence (e.g. "Sure, that's a large pepperoni pizza, anything else?").

split_clauses() reuses the exact abbreviation-guarding rules from
livekit.agents.tokenize._basic_sent (Mr./Dr./Ph.D./3.5/etc. -- the "works
surprisingly well" rule-based sentence splitter) and adds exactly one more
rule: a comma not adjacent to a digit (so "$12,000" / "3,000" survive intact)
is *also* treated as a clause boundary, by pre-marking it with the same
internal <stop> sentinel the upstream splitter already uses. This is a
superset of the existing behavior, not a reimplementation of it.

Fragmentation is not a concern: livekit.agents.tokenize.token_stream's
BufferedSentenceStream (used by both the default tokenizers and this one)
already withholds a token from TTS until it can see a subsequent token
starting, and keeps merging consecutive short clauses onto the output buffer
until it crosses min_token_len -- so short clauses like "Sure," don't get
synthesized as their own one-word utterance; they just give the buffer an
earlier opportunity to flush once enough text has actually accumulated.
"""
from __future__ import annotations

import functools
import re

from livekit.agents.tokenize import _basic_sent, token_stream, tokenizer

# Comma boundary, guarded against splitting inside a number ("3,000",
# "$12,000") -- everything else (abbreviations, decimals, websites, "Mr."/
# "Dr."/"Ph.D.", multi-dots, ...) is handled by _basic_sent.split_sentences
# itself, which this function delegates to.
_COMMA_BOUNDARY = re.compile(r"(?<!\d),(?!\d)")


def split_clauses(
    text: str, *, min_sentence_len: int = 20, retain_format: bool = False
) -> list[tuple[str, int, int]]:
    """Same contract as _basic_sent.split_sentences, plus comma boundaries."""
    marked = _COMMA_BOUNDARY.sub(",<stop>", text)
    return _basic_sent.split_sentences(
        marked, min_sentence_len=min_sentence_len, retain_format=retain_format
    )


class ClauseTokenizer(tokenizer.SentenceTokenizer):
    """Drop-in replacement for tokenize.basic.SentenceTokenizer /
    tokenize.blingfire.SentenceTokenizer that also splits on commas, for
    lower time-to-first-audio on long/comma-heavy sentences."""

    def __init__(self, *, min_sentence_len: int = 20, stream_context_len: int = 10) -> None:
        self._min_sentence_len = min_sentence_len
        self._stream_context_len = stream_context_len

    def tokenize(self, text: str, *, language: str | None = None) -> list[str]:
        return [
            tok[0]
            for tok in split_clauses(text, min_sentence_len=self._min_sentence_len)
        ]

    def stream(self, *, language: str | None = None) -> tokenizer.SentenceStream:
        return token_stream.BufferedSentenceStream(
            tokenizer=functools.partial(
                split_clauses, min_sentence_len=self._min_sentence_len
            ),
            min_token_len=self._min_sentence_len,
            min_ctx_len=self._stream_context_len,
        )
