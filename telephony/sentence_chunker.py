"""
Splits streamed LLM text into speakable sentence-sized chunks.

Why this exists: Gemini's streaming API (app/conversation.py's
reply_stream) delivers text in small, arbitrary-sized deltas (a few words
at a time, not whole sentences) - synthesizing TTS on every delta would
mean dozens of tiny, choppy API calls. Buffering until the FULL reply is
generated (the old behavior) means TTS can't start until Gemini is
completely done, which is the exact latency this project's Phase 2
personality/latency pass was written to reduce. Buffering to sentence
boundaries is the middle ground: TTS starts as soon as the first
complete sentence is ready, while later sentences are still generating.
"""
from __future__ import annotations

import re
from typing import List, Optional

# Matches one or more sentence-terminating characters (., !, ?, the
# Telugu/Hindi danda "।", or a run of them like "...") plus any trailing
# whitespace - the whole match is consumed as the end of a sentence.
_SENTENCE_END_PATTERN = re.compile(r"[.!?।]+\s*")


class SentenceChunker:
    """Stateful accumulator: feed() text deltas, get back complete sentences as they close."""

    def __init__(self) -> None:
        self._buffer = ""

    def feed(self, text_delta: str) -> List[str]:
        """Add a text delta; return any newly-completed sentence(s) (usually 0 or 1, occasionally more)."""
        if not text_delta:
            return []
        self._buffer += text_delta

        sentences: List[str] = []
        while True:
            match = _SENTENCE_END_PATTERN.search(self._buffer)
            if not match:
                break
            end = match.end()
            sentence = self._buffer[:end].strip()
            self._buffer = self._buffer[end:]
            if sentence:
                sentences.append(sentence)
        return sentences

    def flush(self) -> Optional[str]:
        """Call once the stream ends - returns any trailing text with no terminal punctuation, or None."""
        remaining = self._buffer.strip()
        self._buffer = ""
        return remaining or None
