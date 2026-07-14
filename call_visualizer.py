"""
call_visualizer.py

Live "what's actually happening on this call" view: prints the caller's
transcribed speech, Ava's spoken replies, and every tool call (with its
arguments and result) to the terminal as they happen -- plus writes the same
events to a JSONL file per call so you can review a session afterwards.

Hooks onto AgentSession's real, documented events (confirmed against the
current LiveKit Agents reference docs, not guessed):
  - user_input_transcribed   -> what faster-whisper heard
  - conversation_item_added  -> what Gemini actually said back
  - function_tools_executed  -> which @function_tool ran, with args + result

This module has no LiveKit-specific *business* logic in it -- it only
formats and records events -- so it's easy to swap the terminal printing for
something else later (a web dashboard, a log aggregator, etc.) without
touching main.py.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger("call_visualizer")

# ANSI colors -- no extra dependency needed; these render fine in WSL/Linux/Mac
# terminals and in most Windows terminals (Windows Terminal, VS Code's
# integrated terminal). If you see raw escape codes instead of color on an
# older terminal, that's cosmetic only -- the text itself still prints fine.
_CYAN = "\033[96m"
_GREEN = "\033[92m"
_YELLOW = "\033[93m"
_DIM = "\033[2m"
_RESET = "\033[0m"


def _extract_text(content: Any) -> str:
    """
    ChatMessage.text_content already flattens this in current livekit-agents,
    but this fallback exists in case a given item's content arrives as a
    plain string, a list of text blocks, or something else -- so a shape
    mismatch here degrades to "print something reasonable" instead of
    crashing the whole call.
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                parts.append(str(block.get("text", "")))
            else:
                parts.append(str(getattr(block, "text", "")))
        return " ".join(p for p in parts if p)
    return str(content)


class CallTranscriptLogger:
    """Attach to an AgentSession to print + record a live transcript for one call."""

    def __init__(self, call_id: str, transcripts_dir: str = "call_transcripts") -> None:
        self.call_id = call_id
        self._dir = Path(transcripts_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._path = self._dir / f"{call_id}.jsonl"
        print(f"{_DIM}[call transcript recording to {self._path}]{_RESET}")
        # Guards against the same line being printed twice: some combination
        # of StreamAdapter re-emitting a "final" transcript and/or the SDK
        # re-firing conversation_item_added for an already-seen chat item was
        # observed to double (or triple) print identical lines to the
        # terminal. Track what's already been shown and skip exact repeats.
        self._last_user_text: str | None = None
        self._last_agent_text: str | None = None
        self._seen_item_ids: set[str] = set()

    def _write(self, record: dict) -> None:
        record["ts"] = time.time()
        try:
            with open(self._path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, default=str) + "\n")
        except OSError:
            logger.exception("Failed to write call transcript record")

    def attach(self, session: Any) -> None:
        """`session` is a livekit.agents.AgentSession. Typed as Any here to
        keep this module importable without livekit-agents installed."""

        @session.on("user_input_transcribed")
        def _on_user_transcript(event: Any) -> None:
            # Skip interim/partial transcripts -- only show the final text
            # for a given utterance, otherwise the terminal fills with the
            # same sentence being retyped word by word.
            if not getattr(event, "is_final", True):
                return
            text = getattr(event, "transcript", "")
            if not text:
                return
            if text == self._last_user_text:
                return
            self._last_user_text = text
            print(f"{_CYAN}Caller:{_RESET} {text}")
            self._write({"type": "user_transcript", "text": text})

        @session.on("conversation_item_added")
        def _on_item_added(event: Any) -> None:
            item = event.item
            role = getattr(item, "role", "")
            text = getattr(item, "text_content", None) or _extract_text(
                getattr(item, "content", None)
            )
            if role != "assistant" or not text:
                return
            item_id = getattr(item, "id", None)
            if item_id is not None:
                if item_id in self._seen_item_ids:
                    return
                self._seen_item_ids.add(item_id)
            if text == self._last_agent_text:
                return
            self._last_agent_text = text
            print(f"{_GREEN}Ava:{_RESET} {text}")
            self._write({"type": "agent_reply", "text": text})

        @session.on("function_tools_executed")
        def _on_tools_executed(event: Any) -> None:
            for call, output in event.zipped():
                name = getattr(call, "name", "unknown_tool")
                args = (
                    getattr(call, "arguments", None)
                    or getattr(call, "args", None)
                    or {}
                )
                result = getattr(output, "output", None)
                if result is None:
                    result = getattr(output, "result", None)
                print(f"{_YELLOW}  \u2192 {name}({args}) = {result}{_RESET}")
                self._write(
                    {
                        "type": "tool_call",
                        "name": name,
                        "args": str(args),
                        "result": str(result),
                    }
                )

        logger.info("Call transcript logger attached for call_id=%s", self.call_id)
