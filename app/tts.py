"""
Telugu Text-to-Speech via Sarvam AI (Bulbul model).

Exposes a small Protocol (TextToSpeech) so main.py depends on an
interface, not a concrete provider - Phase 2 or tests can swap in a fake.
"""
from __future__ import annotations

import logging
import re
from typing import Optional, Protocol

from sarvamai import SarvamAI
from sarvamai.core.api_error import ApiError

from app.audio import decode_base64_wav

logger = logging.getLogger("malli.tts")


class TtsError(Exception):
    """Raised when speech synthesis fails, with a human-readable message."""


# Emoji/pictographic symbols have nothing to synthesize on a phone call
# (audio-only - nobody can see them), and their TTS handling is
# unverified (could be silently dropped, or mis-pronounced depending on
# the engine). Stripped defensively before every synthesis call; casual/
# warm tone in the source text is otherwise left untouched.
_EMOJI_PATTERN = re.compile(
    "["
    "\U0001F300-\U0001F5FF"  # symbols & pictographs
    "\U0001F600-\U0001F64F"  # emoticons
    "\U0001F680-\U0001F6FF"  # transport & map symbols
    "\U0001F700-\U0001F7FF"  # alchemical / extended geometric shapes
    "\U0001F800-\U0001F8FF"  # supplemental arrows-C
    "\U0001F900-\U0001F9FF"  # supplemental symbols & pictographs
    "\U0001FA00-\U0001FAFF"  # symbols & pictographs extended-A, chess
    "\U00002600-\U000026FF"  # misc symbols
    "\U00002700-\U000027BF"  # dingbats
    "\U0001F1E6-\U0001F1FF"  # regional indicator symbols (flags)
    "\U0000FE0F"  # variation selector-16 (emoji presentation)
    "\U0000200D"  # zero-width joiner (compound emoji sequences)
    "]+",
    flags=re.UNICODE,
)


def strip_emoji(text: str) -> str:
    """Remove emoji/pictographic symbols and collapse the resulting whitespace."""
    return " ".join(_EMOJI_PATTERN.sub(" ", text).split())


class TextToSpeech(Protocol):
    def synthesize(self, text: str, language_code: Optional[str] = None) -> bytes:
        """Return WAV audio bytes for the given text."""
        ...


class SarvamTextToSpeech:
    def __init__(
        self,
        api_key: str,
        model: str,
        speaker: str,
        language_code: str,
    ) -> None:
        self._client = SarvamAI(api_subscription_key=api_key)
        self._model = model
        self._speaker = speaker
        self._language_code = language_code

    def synthesize(self, text: str, language_code: Optional[str] = None) -> bytes:
        """
        Convert `text` to speech and return WAV audio bytes.

        `language_code` optionally overrides the language this instance
        was configured with for just this call - used by the Phase 2
        phone-call path to speak a reply in whichever language the caller
        actually used (Telugu/English/mixed), verified against the real
        API for both. Omit it (or pass None) to use the configured
        default, exactly as before - Phase 1's main.py call sites are
        unaffected.

        Raises:
            TtsError: on empty input, API errors, or malformed responses.
        """
        cleaned_text = strip_emoji(text) if text else text
        if not cleaned_text or not cleaned_text.strip():
            raise TtsError("Cannot synthesize empty text.")

        try:
            response = self._client.text_to_speech.convert(
                text=cleaned_text,
                language_code=language_code or self._language_code,
                speaker=self._speaker,
                model=self._model,
                output_audio_codec="wav",
            )
        except ApiError as exc:
            raise TtsError(self._describe_api_error(exc)) from exc
        except Exception as exc:
            raise TtsError(
                f"Unexpected error while calling Sarvam text-to-speech.\n"
                f"Original error: {exc}"
            ) from exc

        if not response.audios:
            raise TtsError("Sarvam TTS returned no audio for this text.")

        return decode_base64_wav(response.audios[0])

    def _describe_api_error(self, exc: ApiError) -> str:
        status = getattr(exc, "status_code", "unknown")
        if status == 401 or status == 403:
            return (
                "Sarvam API rejected the request as unauthorized "
                f"(status {status}).\n"
                "Fix: check that SARVAM_API_KEY in .env is correct and active."
            )
        if status == 429:
            return (
                "Sarvam TTS rate limit exceeded (status 429). "
                "Wait a moment and try again."
            )
        if isinstance(status, int) and status >= 500:
            return (
                f"Sarvam TTS service error (status {status}). "
                "This is likely temporary - try again shortly."
            )
        return (
            f"Sarvam text-to-speech request failed (status {status}): {exc}"
        )
