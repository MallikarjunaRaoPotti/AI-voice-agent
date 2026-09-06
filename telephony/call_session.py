"""
Per-call state and turn logic - the reuse hub connecting phone-call audio
to Phase 1's existing AI conversation stack.

HOW THE CALL CONNECTS TO OUR AI CONVERSATION: each active call gets one
CallSession, holding one UtteranceAccumulator (buffers/chunks the live
PCM audio stream from telephony/vad.py) and one ConversationManager
(app/conversation.py, unmodified - same history/system-prompt behavior as
Phase 1's local CLI). When the accumulator detects the caller has stopped
speaking, handle_utterance_streaming() wraps the buffered PCM into a WAV
file and calls the same SarvamSpeechToText, is_exit_phrase(),
ConversationManager, and SarvamTextToSpeech that main.py uses for the
local mic/speaker flow - just through their newer streaming-capable
methods (transcribe_with_language, generate_reply_stream) so replies can
start being spoken before the LLM has finished generating them.

LOW-LATENCY STREAMING DESIGN: STT still runs as one blocking call on the
full buffered utterance (Sarvam's realtime/partial-transcript streaming
API was not integrated in this pass - a real limitation, noted in the
README). From there on, though, the reply is streamed end to end: Gemini
tokens arrive incrementally (app/conversation.py's generate_reply_stream),
telephony/sentence_chunker.py groups them into speakable sentences as
soon as each one closes, and each sentence is synthesized and handed back
to the caller (telephony/ws_bridge.py) as its own audio chunk - so
playback of sentence 1 can start while Gemini is still generating
sentence 2, rather than waiting for the entire reply before any audio
exists.

DYNAMIC LANGUAGE: transcribe_with_language() auto-detects the caller's
spoken language per utterance (verified against the real API for both
Telugu and English) instead of assuming Telugu, and that detected
language is used both as a hint text embedded for Gemini and as the
`language_code` for synthesizing the reply - so an English question gets
an English-voiced reply, not a Telugu accent on English words.
"""
from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import AsyncIterator, Optional, Tuple

from app.audio import temp_wav_path
from app.conversation import ConversationManager
from app.prompts import (
    GOODBYE_TEXT,
    GREETING_TEXT,
    NO_SPEECH_TEXT,
    THINKING_FILLER_TEXT,
    TURN_ERROR_TEXT,
    is_exit_phrase,
)
from app.stt import EmptyTranscriptionError, SpeechToText
from app.tts import TextToSpeech
from telephony.personalization import GREETING_KICKOFF_INSTRUCTION
from telephony.pcm_wav import pcm_to_wav_bytes, resample_pcm16, wav_bytes_to_pcm
from telephony.sentence_chunker import SentenceChunker
from telephony.vad import UtteranceAccumulator

logger = logging.getLogger("malli.telephony.call_session")


@dataclass(frozen=True)
class TurnChunk:
    """One piece of a (possibly multi-sentence) reply, ready to send immediately."""

    pcm: bytes
    should_hang_up: bool = False


class CallSession:
    """
    One instance per active phone call. Exotel opens exactly one
    bidirectional WebSocket per call, so "one CallSession per WebSocket
    connection" naturally means "one per call" - no cross-call registry
    is needed for a single-concurrent-call MVP.
    """

    def __init__(
        self,
        sample_rate: int,
        stt: SpeechToText,
        tts: TextToSpeech,
        conversation: ConversationManager,
        receiver_name: str = "",
    ) -> None:
        self.call_sid: Optional[str] = None
        self.stream_sid: Optional[str] = None
        self._sample_rate = sample_rate
        self._stt = stt
        self._tts = tts
        self._conversation = conversation
        self._receiver_name = receiver_name  # already sanitized by the caller
        self._accumulator = UtteranceAccumulator(sample_rate=sample_rate)

    def feed_media_frame(self, pcm_frame: bytes) -> Optional[bytes]:
        """Feed one incoming PCM frame; returns a full utterance once the caller stops talking."""
        return self._accumulator.feed(pcm_frame)

    def greeting_pcm(self) -> bytes:
        """
        Phase 1 parity when no name is available: the exact fixed
        GREETING_TEXT is spoken instantly with no LLM call (zero added
        latency/cost, identical to main.py's behavior).

        When a receiver name IS available, `conversation` was constructed
        with a personalized system prompt (see
        telephony/ws_bridge.py::_build_call_session), so asking the LLM
        for the opening line lets it produce a natural, correctly
        transliterated Telugu greeting (e.g. "Ravi" -> "రవి గారు") using
        that name - this is a real conversation turn, recorded in history,
        so the name stays available to the LLM for the rest of the call.
        Kept as a single non-streaming call: the greeting is explicitly
        instructed to be one short line, so there's nothing meaningful to
        stream mid-sentence.
        """
        if not self._receiver_name:
            logger.info("Malli: %s", GREETING_TEXT)
            return self._synthesize_pcm(GREETING_TEXT)

        greeting_text = self._conversation.generate_reply(GREETING_KICKOFF_INSTRUCTION)
        logger.info("Malli: %s", greeting_text)
        return self._synthesize_pcm(greeting_text)

    async def turn_error_pcm(self) -> bytes:
        """
        Spoken by the caller (telephony/ws_bridge.py) when a turn errors
        out (STT/LLM/TTS), instead of silently dropping it - a real call
        showed that silence there is indistinguishable from a dropped call.
        Not recorded into conversation history: it isn't a real reply to
        anything the caller said.
        """
        return await self._synthesize_pcm_async(TURN_ERROR_TEXT)

    async def thinking_filler_pcm(self) -> bytes:
        """
        Spoken once by the caller (telephony/ws_bridge.py) if a reply is
        taking unusually long to generate, so a slow turn doesn't read as
        dead air/a dropped call either. Not recorded into history for the
        same reason as turn_error_pcm().
        """
        return await self._synthesize_pcm_async(THINKING_FILLER_TEXT)

    async def handle_utterance_streaming(self, pcm_bytes: bytes) -> AsyncIterator[TurnChunk]:
        """
        Process one complete caller utterance, yielding reply audio in
        speakable chunks as soon as each is ready (see module docstring).

        Logs timing checkpoints (STT latency, LLM first-token latency,
        TTS first-audio latency, total time-to-first-audio) for the
        performance-tuning requirement this was built for - never logs
        audio content length/duration in a way that could leak anything
        sensitive, and never logs credentials/phone numbers.

        Raises:
            SttError, LlmError, TtsError: propagated unchanged from
            app/stt.py, app/conversation.py, app/tts.py - the caller
            (telephony/ws_bridge.py) decides how to react (e.g. log and
            skip the turn).
        """
        turn_start = time.monotonic()

        wav_bytes = pcm_to_wav_bytes(pcm_bytes, self._sample_rate)
        with temp_wav_path() as wav_path:
            wav_path.write_bytes(wav_bytes)
            try:
                transcript, detected_language = await self._transcribe(wav_path)
            except EmptyTranscriptionError:
                logger.info("No speech detected.")
                logger.info("Malli: %s", NO_SPEECH_TEXT)
                pcm = await self._synthesize_pcm_async(NO_SPEECH_TEXT)
                yield TurnChunk(pcm=pcm)
                return

        stt_done = time.monotonic()
        logger.info("Caller said: %s", transcript)
        logger.info("[timing] STT latency: %.2fs", stt_done - turn_start)

        if is_exit_phrase(transcript):
            logger.info("Malli: %s", GOODBYE_TEXT)
            pcm = await self._synthesize_pcm_async(GOODBYE_TEXT)
            yield TurnChunk(pcm=pcm, should_hang_up=True)
            return

        async for chunk in self._stream_reply(transcript, detected_language, turn_start, stt_done):
            yield chunk

    async def _stream_reply(
        self,
        transcript: str,
        detected_language: str,
        turn_start: float,
        stt_done: float,
    ) -> AsyncIterator[TurnChunk]:
        chunker = SentenceChunker()
        first_token_logged = False
        first_audio_logged = False
        llm_start = time.monotonic()

        async for text_delta in self._conversation.generate_reply_stream(transcript):
            if not first_token_logged:
                logger.info("[timing] LLM first-token latency: %.2fs", time.monotonic() - llm_start)
                first_token_logged = True

            for sentence in chunker.feed(text_delta):
                tts_start = time.monotonic()
                pcm = await self._synthesize_pcm_async(sentence, detected_language)
                if not first_audio_logged:
                    now = time.monotonic()
                    logger.info("[timing] TTS first-audio latency: %.2fs", now - tts_start)
                    logger.info("[timing] TOTAL time-to-first-audio: %.2fs", now - turn_start)
                    first_audio_logged = True
                logger.info("Malli: %s", sentence)
                yield TurnChunk(pcm=pcm)

        remaining = chunker.flush()
        if remaining:
            pcm = await self._synthesize_pcm_async(remaining, detected_language)
            logger.info("Malli: %s", remaining)
            yield TurnChunk(pcm=pcm)

    async def _transcribe(self, wav_path: Path) -> Tuple[str, str]:
        return await asyncio.to_thread(self._stt.transcribe_with_language, wav_path)

    async def _synthesize_pcm_async(self, text: str, language_code: Optional[str] = None) -> bytes:
        return await asyncio.to_thread(self._synthesize_pcm, text, language_code)

    def _synthesize_pcm(self, text: str, language_code: Optional[str] = None) -> bytes:
        wav_bytes = self._tts.synthesize(text, language_code=language_code)
        pcm, actual_rate = wav_bytes_to_pcm(wav_bytes)
        if actual_rate != self._sample_rate:
            pcm = resample_pcm16(pcm, from_rate=actual_rate, to_rate=self._sample_rate)
        return pcm
