"""
Telugu Speech-to-Text via Sarvam AI (Saaras model).

Exposes a small Protocol (SpeechToText) so main.py depends on an
interface, not a concrete provider - Phase 2 or tests can swap in a fake.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Protocol, Tuple

from sarvamai import SarvamAI
from sarvamai.core.api_error import ApiError

logger = logging.getLogger("malli.stt")


class SttError(Exception):
    """Raised when transcription fails, with a human-readable message."""


class EmptyTranscriptionError(SttError):
    """Raised when the API succeeds but no speech was recognized."""


class SpeechToText(Protocol):
    def transcribe(self, wav_path: Path) -> str:
        """Return the recognized text for the audio file at wav_path."""
        ...


class SarvamSpeechToText:
    def __init__(self, api_key: str, model: str, language_code: str) -> None:
        self._client = SarvamAI(api_subscription_key=api_key)
        self._model = model
        self._language_code = language_code

    def transcribe(self, wav_path: Path) -> str:
        """
        Transcribe the WAV file at wav_path, assuming the fixed
        language_code this instance was configured with.

        Raises:
            EmptyTranscriptionError: if no speech was recognized.
            SttError: on API errors or unreadable files.
        """
        transcript, _ = self._transcribe(wav_path, language_code=self._language_code)
        return transcript

    def transcribe_with_language(self, wav_path: Path) -> Tuple[str, str]:
        """
        Like transcribe(), but auto-detects the spoken language instead of
        assuming a fixed one, returning (transcript, detected_language_code
        e.g. "te-IN"/"en-IN"). Used by the Phase 2 phone-call path so
        Malli can mirror whichever language the caller actually used
        (Telugu, English, or a natural mix) rather than assuming Telugu -
        verified against the real API for both languages. Phase 1's
        main.py keeps using the plain transcribe() above, unchanged.

        Raises:
            EmptyTranscriptionError: if no speech was recognized.
            SttError: on API errors or unreadable files.
        """
        transcript, detected = self._transcribe(wav_path, language_code="unknown")
        return transcript, detected or self._language_code

    def _transcribe(self, wav_path: Path, language_code: str) -> Tuple[str, Optional[str]]:
        try:
            with open(wav_path, "rb") as audio_file:
                response = self._client.speech_to_text.transcribe(
                    file=audio_file,
                    model=self._model,
                    language_code=language_code,
                    mode="transcribe",
                )
        except FileNotFoundError as exc:
            raise SttError(f"Recorded audio file not found: {wav_path}") from exc
        except ApiError as exc:
            raise SttError(self._describe_api_error(exc)) from exc
        except Exception as exc:
            raise SttError(
                "Unexpected error while calling Sarvam speech-to-text.\n"
                f"Original error: {exc}"
            ) from exc

        transcript = (response.transcript or "").strip()
        if not transcript:
            raise EmptyTranscriptionError(
                "No speech was recognized in the recording."
            )
        return transcript, response.language_code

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
                "Sarvam STT rate limit exceeded (status 429). "
                "Wait a moment and try again."
            )
        if status == 400:
            return (
                "Sarvam STT rejected the audio (status 400). "
                "This usually means an unsupported audio format or a file "
                "that is too short/long. Try speaking for longer, or check "
                "the microphone recording."
            )
        if isinstance(status, int) and status >= 500:
            return (
                f"Sarvam STT service error (status {status}). "
                "This is likely temporary - try again shortly."
            )
        return f"Sarvam speech-to-text request failed (status {status}): {exc}"
