import asyncio
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pytest

from app.conversation import ConversationManager
from app.prompts import GOODBYE_TEXT, GREETING_TEXT, NO_SPEECH_TEXT, THINKING_FILLER_TEXT, TURN_ERROR_TEXT
from app.stt import EmptyTranscriptionError, SttError
from app.tts import TtsError
from telephony.call_session import CallSession, TurnChunk
from telephony.pcm_wav import pcm_to_wav_bytes
from telephony.personalization import GREETING_KICKOFF_INSTRUCTION, build_personalized_system_prompt

SAMPLE_RATE = 8000


class FakeSTT:
    def __init__(
        self,
        transcript: str = "హలో",
        language_code: str = "te-IN",
        raise_exc: Exception | None = None,
    ) -> None:
        self.transcript = transcript
        self.language_code = language_code
        self.raise_exc = raise_exc
        self.received_paths: List[Path] = []

    def transcribe(self, wav_path: Path) -> str:
        self.received_paths.append(wav_path)
        if self.raise_exc:
            raise self.raise_exc
        return self.transcript

    def transcribe_with_language(self, wav_path: Path) -> Tuple[str, str]:
        self.received_paths.append(wav_path)
        if self.raise_exc:
            raise self.raise_exc
        return self.transcript, self.language_code


class FakeTTS:
    def __init__(self, sample_rate: int = SAMPLE_RATE, raise_exc: Exception | None = None) -> None:
        self.sample_rate = sample_rate
        self.raise_exc = raise_exc
        self.requested_texts: List[str] = []
        self.requested_language_codes: List[Optional[str]] = []

    def synthesize(self, text: str, language_code: Optional[str] = None) -> bytes:
        self.requested_texts.append(text)
        self.requested_language_codes.append(language_code)
        if self.raise_exc:
            raise self.raise_exc
        silence_pcm = np.zeros(int(self.sample_rate * 0.2), dtype=np.int16).tobytes()
        return pcm_to_wav_bytes(silence_pcm, self.sample_rate)


class FakeLanguageModel:
    def __init__(
        self, reply_text: str = "బాగున్నాను", reply_chunks: Optional[List[str]] = None
    ) -> None:
        self.reply_text = reply_text
        self.reply_chunks = reply_chunks
        self.call_count = 0
        self.stream_call_count = 0

    def reply(self, messages):
        self.call_count += 1
        return self.reply_text

    async def reply_stream(self, messages):
        self.stream_call_count += 1
        chunks = self.reply_chunks if self.reply_chunks is not None else [self.reply_text]
        for chunk in chunks:
            yield chunk


def _make_session(stt=None, tts=None, llm=None, llm_reply="బాగున్నాను", receiver_name=""):
    stt = stt or FakeSTT()
    tts = tts or FakeTTS()
    llm = llm or FakeLanguageModel(reply_text=llm_reply)
    if receiver_name:
        conversation = ConversationManager(
            llm=llm, system_prompt=build_personalized_system_prompt(receiver_name)
        )
    else:
        conversation = ConversationManager(llm=llm)
    session = CallSession(
        sample_rate=SAMPLE_RATE,
        stt=stt,
        tts=tts,
        conversation=conversation,
        receiver_name=receiver_name,
    )
    return session, stt, tts, conversation


def _collect_chunks(session: CallSession, pcm_bytes: bytes) -> List[TurnChunk]:
    async def _run() -> List[TurnChunk]:
        chunks: List[TurnChunk] = []
        async for chunk in session.handle_utterance_streaming(pcm_bytes):
            chunks.append(chunk)
        return chunks

    return asyncio.run(_run())


def test_greeting_pcm_synthesizes_greeting_text():
    session, _, tts, _ = _make_session()

    pcm = session.greeting_pcm()

    assert tts.requested_texts == [GREETING_TEXT]
    assert len(pcm) > 0


def test_greeting_pcm_without_name_never_calls_llm():
    """Phase 1 parity: no receiver name means zero added LLM latency/cost."""
    llm = FakeLanguageModel()
    session, _, _, _ = _make_session(llm=llm)

    session.greeting_pcm()

    assert llm.call_count == 0


def test_greeting_pcm_with_name_asks_llm_for_personalized_opening():
    llm = FakeLanguageModel(reply_text="హాయ్ రవి గారు! నేను మల్లి... నీ ఫ్రెండ్‌ని 😄 ఎలా ఉన్నావ్?")
    session, _, tts, conversation = _make_session(llm=llm, receiver_name="Ravi")

    pcm = session.greeting_pcm()

    assert llm.call_count == 1
    assert tts.requested_texts == ["హాయ్ రవి గారు! నేను మల్లి... నీ ఫ్రెండ్‌ని 😄 ఎలా ఉన్నావ్?"]
    assert len(pcm) > 0
    # The kickoff instruction (our own authored content) drove the LLM
    # call, and the personalized opening is now recorded as a real turn,
    # so the name stays in context for the rest of the call.
    assert conversation.history[1] == {"role": "user", "content": GREETING_KICKOFF_INSTRUCTION}
    assert conversation.history[2]["role"] == "assistant"
    assert "Receiver name: Ravi" in conversation.history[0]["content"]


def test_normal_utterance_generates_reply_and_updates_history():
    session, stt, tts, conversation = _make_session(llm_reply="అంతా బాగుంది")

    chunks = _collect_chunks(session, b"\x00\x01" * 100)

    assert len(chunks) == 1
    assert chunks[0].should_hang_up is False
    assert tts.requested_texts == ["అంతా బాగుంది"]
    assert len(stt.received_paths) == 1
    assert conversation.history[-2] == {"role": "user", "content": "హలో"}
    assert conversation.history[-1] == {"role": "assistant", "content": "అంతా బాగుంది"}


def test_streaming_reply_synthesizes_each_completed_sentence_as_its_own_chunk():
    """
    Core streaming behavior: a multi-sentence reply should produce more
    than one TurnChunk, with the first sentence synthesized before the
    LLM stream even finishes - not one chunk for the whole reply.
    """
    llm = FakeLanguageModel(reply_chunks=["బాగుంది.", " నువ్వేం చేస్తున్నావ్?"])
    session, _, tts, conversation = _make_session(llm=llm)

    chunks = _collect_chunks(session, b"\x00\x01" * 100)

    assert len(chunks) == 2
    assert tts.requested_texts == ["బాగుంది.", "నువ్వేం చేస్తున్నావ్?"]
    assert all(len(c.pcm) > 0 for c in chunks)
    assert conversation.history[-1] == {
        "role": "assistant",
        "content": "బాగుంది. నువ్వేం చేస్తున్నావ్?",
    }


def test_streaming_reply_flushes_trailing_unterminated_text():
    """A final delta with no closing punctuation must still be spoken, via flush()."""
    llm = FakeLanguageModel(reply_chunks=["సరే", " చెప్పు"])
    session, _, tts, _ = _make_session(llm=llm)

    chunks = _collect_chunks(session, b"\x00\x01" * 100)

    assert len(chunks) == 1
    assert tts.requested_texts == ["సరే చెప్పు"]


def test_detected_language_is_passed_through_to_tts():
    stt = FakeSTT(transcript="How are you?", language_code="en-IN")
    session, _, tts, _ = _make_session(stt=stt, llm_reply="I'm good, you?")

    _collect_chunks(session, b"\x00\x01" * 100)

    assert tts.requested_language_codes == ["en-IN"]


def test_empty_transcription_returns_no_speech_reply_without_calling_llm():
    stt = FakeSTT(raise_exc=EmptyTranscriptionError("nothing heard"))
    session, _, tts, conversation = _make_session(stt=stt)

    chunks = _collect_chunks(session, b"\x00\x01" * 100)

    assert len(chunks) == 1
    assert chunks[0].should_hang_up is False
    assert tts.requested_texts == [NO_SPEECH_TEXT]
    assert len(conversation.history) == 1  # only the system prompt - no turn recorded


def test_exit_phrase_returns_goodbye_and_signals_hangup_without_calling_llm():
    stt = FakeSTT(transcript="బై బై")
    llm = FakeLanguageModel()
    session, _, tts, conversation = _make_session(stt=stt, llm=llm)

    chunks = _collect_chunks(session, b"\x00\x01" * 100)

    assert len(chunks) == 1
    assert chunks[0].should_hang_up is True
    assert tts.requested_texts == [GOODBYE_TEXT]
    assert llm.call_count == 0
    assert llm.stream_call_count == 0


def test_stt_error_propagates_unwrapped():
    stt = FakeSTT(raise_exc=SttError("boom"))
    session, _, _, _ = _make_session(stt=stt)

    with pytest.raises(SttError, match="boom"):
        _collect_chunks(session, b"\x00\x01" * 100)


def test_tts_error_propagates_unwrapped():
    tts = FakeTTS(raise_exc=TtsError("tts boom"))
    session, _, _, _ = _make_session(tts=tts)

    with pytest.raises(TtsError, match="tts boom"):
        _collect_chunks(session, b"\x00\x01" * 100)


def test_reply_audio_is_resampled_to_session_rate_when_tts_rate_differs():
    tts = FakeTTS(sample_rate=16000)
    session, _, _, _ = _make_session(tts=tts)

    chunks = _collect_chunks(session, b"\x00\x01" * 100)

    # Resampled PCM should be decodable and non-empty, since the session
    # runs at 8kHz but the fake TTS produced 16kHz audio.
    assert len(chunks) == 1
    assert len(chunks[0].pcm) > 0


def test_turn_error_pcm_synthesizes_error_text_without_touching_history():
    """
    Regression test for a real call that ended when a turn silently
    errored out and the caller heard dead air indistinguishable from a
    dropped call. turn_error_pcm() gives the caller SOMETHING to hear
    instead - and since it isn't a real reply to anything the caller
    said, it must not be recorded into conversation history.
    """
    session, _, tts, conversation = _make_session()
    history_before = conversation.history

    pcm = asyncio.run(session.turn_error_pcm())

    assert tts.requested_texts == [TURN_ERROR_TEXT]
    assert len(pcm) > 0
    assert conversation.history == history_before


def test_thinking_filler_pcm_synthesizes_filler_text_without_touching_history():
    """
    Regression test for a real call where a single slow turn (16.8s to
    first audio, due to a network hiccup) produced enough dead air that
    the caller hung up before hearing anything. thinking_filler_pcm()
    lets the caller hear something while a slow reply is still generating.
    """
    session, _, tts, conversation = _make_session()
    history_before = conversation.history

    pcm = asyncio.run(session.thinking_filler_pcm())

    assert tts.requested_texts == [THINKING_FILLER_TEXT]
    assert len(pcm) > 0
    assert conversation.history == history_before


def test_feed_media_frame_delegates_to_accumulator():
    session, _, _, _ = _make_session()

    loud_frame = np.full(int(SAMPLE_RATE * 0.5), 5000, dtype=np.int16).tobytes()
    silent_frame = np.zeros(int(SAMPLE_RATE * 1.0), dtype=np.int16).tobytes()

    assert session.feed_media_frame(loud_frame) is None
    utterance = session.feed_media_frame(silent_frame)
    assert utterance is not None
    assert len(utterance) > 0
