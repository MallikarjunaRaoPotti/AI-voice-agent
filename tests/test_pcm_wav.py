import numpy as np
import pytest

from telephony.pcm_wav import pcm_to_wav_bytes, resample_pcm16, wav_bytes_to_pcm


def _sine_pcm16(freq_hz: float, duration_s: float, sample_rate: int) -> bytes:
    t = np.linspace(0, duration_s, int(sample_rate * duration_s), endpoint=False)
    samples = (np.sin(2 * np.pi * freq_hz * t) * 10000).astype(np.int16)
    return samples.tobytes()


def test_pcm_wav_round_trip_preserves_audio_and_rate():
    pcm = _sine_pcm16(440, 0.5, 8000)

    wav_bytes = pcm_to_wav_bytes(pcm, sample_rate=8000)
    round_tripped_pcm, sample_rate = wav_bytes_to_pcm(wav_bytes)

    assert sample_rate == 8000
    assert round_tripped_pcm == pcm


def test_resample_changes_length_proportionally():
    pcm_8k = _sine_pcm16(440, 1.0, 8000)

    resampled_16k = resample_pcm16(pcm_8k, from_rate=8000, to_rate=16000)

    samples_8k = len(pcm_8k) // 2
    samples_16k = len(resampled_16k) // 2
    assert samples_16k == pytest.approx(samples_8k * 2, abs=5)


def test_resample_noop_when_rates_match():
    pcm = _sine_pcm16(440, 0.1, 8000)
    assert resample_pcm16(pcm, from_rate=8000, to_rate=8000) == pcm


def test_resample_handles_empty_bytes():
    assert resample_pcm16(b"", from_rate=8000, to_rate=16000) == b""
