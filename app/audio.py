"""
Local microphone/speaker I/O.

This is the ONLY module that will be replaced in Phase 2, when the local
mic/speaker are swapped for a telephony audio stream (e.g. Exotel/Twilio).
Every other module talks to audio purely as WAV bytes on disk, so the
swap should not require changes elsewhere.
"""
from __future__ import annotations

import base64
import io
import logging
import tempfile
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Tuple

import numpy as np
import sounddevice as sd
import soundfile as sf

logger = logging.getLogger("malli.audio")


class AudioError(Exception):
    """Raised for microphone/speaker problems, with a human-readable message."""


def _no_input_device_message(original: Exception) -> str:
    return (
        "No working microphone was found.\n"
        "Fix:\n"
        "  1. Make sure a microphone is physically connected.\n"
        "  2. Check Windows Settings > Privacy & security > Microphone and "
        "allow desktop apps to access the microphone.\n"
        "  3. Check Windows Settings > Sound > Input and confirm a device "
        "is selected and shows input level when you speak.\n"
        f"Original error: {original}"
    )


def ensure_input_device_available() -> None:
    """Raise AudioError early with a clear message if no mic is usable."""
    try:
        devices = sd.query_devices()
    except Exception as exc:  # pragma: no cover - environment dependent
        raise AudioError(_no_input_device_message(exc)) from exc

    has_input = any(d.get("max_input_channels", 0) > 0 for d in devices)
    if not has_input:
        raise AudioError(
            _no_input_device_message(RuntimeError("no input-capable device in list"))
        )


def _resolve_input_samplerate(preferred_rate: int) -> int:
    """
    Try the preferred sample rate first; fall back to the input device's
    own default rate if the preferred one is not supported.
    """
    try:
        sd.check_input_settings(samplerate=preferred_rate, channels=1)
        return preferred_rate
    except Exception as exc:
        logger.warning(
            "Microphone does not support %d Hz (%s); falling back to device default.",
            preferred_rate,
            exc,
        )

    try:
        device_info = sd.query_devices(kind="input")
        default_rate = int(device_info["default_samplerate"])
        sd.check_input_settings(samplerate=default_rate, channels=1)
        return default_rate
    except Exception as exc:
        raise AudioError(_no_input_device_message(exc)) from exc


def record_audio(duration_seconds: int, preferred_sample_rate: int) -> Tuple[np.ndarray, int]:
    """
    Record mono audio from the default microphone.

    Returns:
        (samples, samplerate) - samples is an int16 numpy array shaped (n, 1).

    Raises:
        AudioError: with a human-readable explanation if recording fails.
    """
    ensure_input_device_available()
    samplerate = _resolve_input_samplerate(preferred_sample_rate)

    frame_count = int(duration_seconds * samplerate)
    try:
        samples = sd.rec(frame_count, samplerate=samplerate, channels=1, dtype="int16")
        sd.wait()
    except Exception as exc:
        raise AudioError(
            "Recording from the microphone failed.\n"
            "Fix: close other apps that might be using the microphone "
            "(Zoom, Teams, etc.) and try again.\n"
            f"Original error: {exc}"
        ) from exc

    return samples, samplerate


@contextmanager
def temp_wav_path(prefix: str = "malli_") -> Iterator[Path]:
    """Yield a path to a temp .wav file, deleting it afterwards."""
    tmp_dir = Path(tempfile.gettempdir()) / "malli_voice_agent"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    path = tmp_dir / f"{prefix}{uuid.uuid4().hex}.wav"
    try:
        yield path
    finally:
        try:
            if path.exists():
                path.unlink()
        except OSError:  # pragma: no cover - best-effort cleanup
            logger.debug("Could not delete temp file %s", path, exc_info=True)


def save_wav(path: Path, samples: np.ndarray, samplerate: int) -> None:
    try:
        sf.write(str(path), samples, samplerate, subtype="PCM_16")
    except Exception as exc:
        raise AudioError(
            f"Could not write audio file {path}.\nOriginal error: {exc}"
        ) from exc


def play_wav_bytes(wav_bytes: bytes) -> None:
    """Play raw WAV bytes through the default speaker (blocking)."""
    try:
        data, samplerate = sf.read(io.BytesIO(wav_bytes), dtype="float32")
    except Exception as exc:
        raise AudioError(
            f"Could not decode audio for playback.\nOriginal error: {exc}"
        ) from exc

    try:
        sd.play(data, samplerate)
        sd.wait()
    except Exception as exc:
        raise AudioError(
            "Playing audio through the speaker failed.\n"
            "Fix: check Windows Settings > Sound > Output and confirm a "
            "playback device is selected.\n"
            f"Original error: {exc}"
        ) from exc


def decode_base64_wav(base64_audio: str) -> bytes:
    try:
        return base64.b64decode(base64_audio)
    except Exception as exc:
        raise AudioError(f"Received malformed audio data.\nOriginal error: {exc}") from exc
