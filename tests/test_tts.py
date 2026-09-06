"""
Unit tests for app/tts.py - all mocked, no real Sarvam API calls.
"""
import base64
from unittest.mock import MagicMock, patch

import pytest
from sarvamai.core.api_error import ApiError

from app.tts import SarvamTextToSpeech, TtsError, strip_emoji


def _make_tts() -> SarvamTextToSpeech:
    with patch("app.tts.SarvamAI"):
        return SarvamTextToSpeech(
            api_key="fake-key", model="bulbul:v3", speaker="ratan", language_code="te-IN"
        )


def _mock_convert_response(wav_bytes: bytes = b"fake-wav-bytes") -> MagicMock:
    response = MagicMock()
    response.audios = [base64.b64encode(wav_bytes).decode("ascii")]
    return response


# --- strip_emoji ---------------------------------------------------------


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("హాయ్ రవి గారు 😄 ఎలా ఉన్నావ్?", "హాయ్ రవి గారు ఎలా ఉన్నావ్?"),
        ("hello 👋 there 🎉", "hello there"),
        ("no emoji here", "no emoji here"),
        ("అవునా😂", "అవునా"),
    ],
)
def test_strip_emoji_removes_pictographic_symbols(raw, expected):
    assert strip_emoji(raw) == expected


def test_strip_emoji_leaves_plain_text_untouched():
    text = "నేను చాలా బాగున్నాను, నువ్వు ఎలా ఉన్నావ్?"
    assert strip_emoji(text) == text


# --- synthesize: existing behavior preserved ------------------------------


def test_synthesize_uses_configured_language_by_default():
    tts = _make_tts()
    tts._client.text_to_speech.convert.return_value = _mock_convert_response()

    tts.synthesize("హాయ్")

    call_kwargs = tts._client.text_to_speech.convert.call_args.kwargs
    assert call_kwargs["language_code"] == "te-IN"
    assert call_kwargs["speaker"] == "ratan"


def test_synthesize_empty_text_raises():
    tts = _make_tts()
    with pytest.raises(TtsError, match="empty"):
        tts.synthesize("")


# --- synthesize: new language override ------------------------------------


def test_synthesize_language_override_used_when_provided():
    tts = _make_tts()
    tts._client.text_to_speech.convert.return_value = _mock_convert_response()

    tts.synthesize("Hi there", language_code="en-IN")

    call_kwargs = tts._client.text_to_speech.convert.call_args.kwargs
    assert call_kwargs["language_code"] == "en-IN"


def test_synthesize_language_override_none_falls_back_to_configured():
    tts = _make_tts()
    tts._client.text_to_speech.convert.return_value = _mock_convert_response()

    tts.synthesize("హాయ్", language_code=None)

    call_kwargs = tts._client.text_to_speech.convert.call_args.kwargs
    assert call_kwargs["language_code"] == "te-IN"


# --- synthesize: emoji stripped before hitting the API --------------------


def test_synthesize_strips_emoji_before_calling_api():
    tts = _make_tts()
    tts._client.text_to_speech.convert.return_value = _mock_convert_response()

    tts.synthesize("హాయ్ రవి గారు 😄 ఎలా ఉన్నావ్?")

    call_kwargs = tts._client.text_to_speech.convert.call_args.kwargs
    assert "😄" not in call_kwargs["text"]
    assert call_kwargs["text"] == "హాయ్ రవి గారు ఎలా ఉన్నావ్?"


def test_synthesize_text_that_is_only_emoji_raises_empty_text_error():
    tts = _make_tts()
    with pytest.raises(TtsError, match="empty"):
        tts.synthesize("😄🎉")


# --- error handling (unchanged, sanity check) -----------------------------


@pytest.mark.parametrize("status,match", [(401, "SARVAM_API_KEY"), (429, "rate limit")])
def test_synthesize_api_errors_produce_clear_messages(status, match):
    tts = _make_tts()
    tts._client.text_to_speech.convert.side_effect = ApiError(status_code=status, body={})

    with pytest.raises(TtsError, match=match):
        tts.synthesize("హాయ్")


def test_credentials_never_appear_in_error_messages():
    with patch("app.tts.SarvamAI"):
        tts = SarvamTextToSpeech(
            api_key="super-secret-key", model="bulbul:v3", speaker="ratan", language_code="te-IN"
        )
    tts._client.text_to_speech.convert.side_effect = ApiError(status_code=401, body={})

    with pytest.raises(TtsError) as exc_info:
        tts.synthesize("హాయ్")

    assert "super-secret-key" not in str(exc_info.value)
