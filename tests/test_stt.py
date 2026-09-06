"""
Unit tests for app/stt.py - all mocked, no real Sarvam API calls.
"""
from unittest.mock import MagicMock, patch

import pytest
from sarvamai.core.api_error import ApiError

from app.stt import EmptyTranscriptionError, SarvamSpeechToText, SttError


def _make_stt() -> SarvamSpeechToText:
    with patch("app.stt.SarvamAI"):
        return SarvamSpeechToText(api_key="fake-key", model="saaras:v3", language_code="te-IN")


def _mock_transcribe_response(transcript: str, language_code: str = None) -> MagicMock:
    response = MagicMock()
    response.transcript = transcript
    response.language_code = language_code
    return response


def test_transcribe_uses_configured_fixed_language_code(tmp_path):
    wav_path = tmp_path / "audio.wav"
    wav_path.write_bytes(b"fake wav data")
    stt = _make_stt()
    stt._client.speech_to_text.transcribe.return_value = _mock_transcribe_response(
        "హలో", language_code="te-IN"
    )

    result = stt.transcribe(wav_path)

    assert result == "హలో"
    call_kwargs = stt._client.speech_to_text.transcribe.call_args.kwargs
    assert call_kwargs["language_code"] == "te-IN"
    assert call_kwargs["model"] == "saaras:v3"
    assert call_kwargs["mode"] == "transcribe"


def test_transcribe_with_language_uses_unknown_for_auto_detect(tmp_path):
    wav_path = tmp_path / "audio.wav"
    wav_path.write_bytes(b"fake wav data")
    stt = _make_stt()
    stt._client.speech_to_text.transcribe.return_value = _mock_transcribe_response(
        "Hi there", language_code="en-IN"
    )

    transcript, detected_language = stt.transcribe_with_language(wav_path)

    assert transcript == "Hi there"
    assert detected_language == "en-IN"
    call_kwargs = stt._client.speech_to_text.transcribe.call_args.kwargs
    assert call_kwargs["language_code"] == "unknown"


def test_transcribe_with_language_falls_back_to_configured_language_if_undetected(tmp_path):
    """If Sarvam returns no language_code (e.g. low confidence), fall back
    to this instance's configured default rather than returning None."""
    wav_path = tmp_path / "audio.wav"
    wav_path.write_bytes(b"fake wav data")
    stt = _make_stt()
    stt._client.speech_to_text.transcribe.return_value = _mock_transcribe_response(
        "మళ్ళీ చెప్పు", language_code=None
    )

    transcript, detected_language = stt.transcribe_with_language(wav_path)

    assert transcript == "మళ్ళీ చెప్పు"
    assert detected_language == "te-IN"  # falls back to configured default


def test_transcribe_empty_transcript_raises(tmp_path):
    wav_path = tmp_path / "audio.wav"
    wav_path.write_bytes(b"fake wav data")
    stt = _make_stt()
    stt._client.speech_to_text.transcribe.return_value = _mock_transcribe_response("   ")

    with pytest.raises(EmptyTranscriptionError):
        stt.transcribe(wav_path)


def test_transcribe_with_language_empty_transcript_raises(tmp_path):
    wav_path = tmp_path / "audio.wav"
    wav_path.write_bytes(b"fake wav data")
    stt = _make_stt()
    stt._client.speech_to_text.transcribe.return_value = _mock_transcribe_response("")

    with pytest.raises(EmptyTranscriptionError):
        stt.transcribe_with_language(wav_path)


def test_transcribe_missing_file_raises_stt_error():
    stt = _make_stt()
    with pytest.raises(SttError, match="not found"):
        stt.transcribe("/nonexistent/path/audio.wav")


@pytest.mark.parametrize("status,match", [(401, "SARVAM_API_KEY"), (429, "rate limit"), (500, "service error")])
def test_transcribe_api_errors_produce_clear_messages(tmp_path, status, match):
    wav_path = tmp_path / "audio.wav"
    wav_path.write_bytes(b"fake wav data")
    stt = _make_stt()
    stt._client.speech_to_text.transcribe.side_effect = ApiError(status_code=status, body={})

    with pytest.raises(SttError, match=match):
        stt.transcribe(wav_path)


def test_credentials_never_appear_in_error_messages(tmp_path):
    wav_path = tmp_path / "audio.wav"
    wav_path.write_bytes(b"fake wav data")
    with patch("app.stt.SarvamAI"):
        stt = SarvamSpeechToText(
            api_key="super-secret-key-value", model="saaras:v3", language_code="te-IN"
        )
    stt._client.speech_to_text.transcribe.side_effect = ApiError(status_code=401, body={})

    with pytest.raises(SttError) as exc_info:
        stt.transcribe(wav_path)

    assert "super-secret-key-value" not in str(exc_info.value)
