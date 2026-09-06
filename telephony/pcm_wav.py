"""
Conversion between Exotel's raw 16-bit PCM audio and WAV bytes.

Exotel's AgentStream WebSocket sends/expects raw 16-bit linear PCM mono
audio chunks (no WAV header). Sarvam's STT/TTS wrappers in app/stt.py and
app/tts.py work with whole WAV files/bytes (matching Phase 1's local-mic
design). Rather than modifying those Phase 1 modules, we wrap/unwrap PCM
into WAV at this transport boundary using the stdlib `wave` module.
"""
from __future__ import annotations

import io
import wave

import numpy as np

CHANNELS = 1
SAMPLE_WIDTH_BYTES = 2  # 16-bit


def pcm_to_wav_bytes(pcm_bytes: bytes, sample_rate: int) -> bytes:
    """Wrap raw 16-bit PCM mono audio in a WAV container."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(CHANNELS)
        wav_file.setsampwidth(SAMPLE_WIDTH_BYTES)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm_bytes)
    return buffer.getvalue()


def wav_bytes_to_pcm(wav_bytes: bytes) -> tuple[bytes, int]:
    """
    Unwrap a WAV file's raw PCM audio and sample rate.

    Returns:
        (pcm_bytes, sample_rate) - pcm_bytes is always 16-bit mono; if the
        source WAV has a different sample width or channel count, it is
        downmixed/converted first.
    """
    with wave.open(io.BytesIO(wav_bytes), "rb") as wav_file:
        sample_rate = wav_file.getframerate()
        channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        raw = wav_file.readframes(wav_file.getnframes())

    if sample_width != SAMPLE_WIDTH_BYTES:
        raw = _to_int16(raw, sample_width)

    if channels > 1:
        raw = _downmix_to_mono(raw, channels)

    return raw, sample_rate


def resample_pcm16(pcm_bytes: bytes, from_rate: int, to_rate: int) -> bytes:
    """Linearly resample 16-bit mono PCM from one sample rate to another."""
    if from_rate == to_rate or not pcm_bytes:
        return pcm_bytes

    samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float64)
    duration = len(samples) / from_rate
    target_length = max(1, int(round(duration * to_rate)))

    source_positions = np.linspace(0, len(samples) - 1, num=len(samples))
    target_positions = np.linspace(0, len(samples) - 1, num=target_length)
    resampled = np.interp(target_positions, source_positions, samples)

    return resampled.astype(np.int16).tobytes()


def _to_int16(raw: bytes, sample_width: int) -> bytes:
    if sample_width == 1:
        # 8-bit PCM is unsigned; convert to signed 16-bit.
        samples = np.frombuffer(raw, dtype=np.uint8).astype(np.int16)
        samples = (samples - 128) * 256
        return samples.tobytes()
    if sample_width == 4:
        samples = np.frombuffer(raw, dtype=np.int32)
        return (samples >> 16).astype(np.int16).tobytes()
    raise ValueError(f"Unsupported WAV sample width: {sample_width} bytes")


def _downmix_to_mono(raw: bytes, channels: int) -> bytes:
    samples = np.frombuffer(raw, dtype=np.int16).reshape(-1, channels)
    return samples.mean(axis=1).astype(np.int16).tobytes()
