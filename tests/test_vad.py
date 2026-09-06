import numpy as np

from telephony.vad import UtteranceAccumulator, rms_energy

SAMPLE_RATE = 8000


def _frame(ms: int, amplitude: int) -> bytes:
    n = int(SAMPLE_RATE * ms / 1000)
    if amplitude == 0:
        samples = np.zeros(n, dtype=np.int16)
    else:
        samples = np.full(n, amplitude, dtype=np.int16)
    return samples.tobytes()


def test_returns_none_while_still_speaking():
    acc = UtteranceAccumulator(sample_rate=SAMPLE_RATE, min_speech_ms=300, silence_ms=700)
    assert acc.feed(_frame(100, 5000)) is None
    assert acc.feed(_frame(100, 5000)) is None


def test_short_silence_mid_speech_does_not_end_utterance():
    acc = UtteranceAccumulator(sample_rate=SAMPLE_RATE, min_speech_ms=200, silence_ms=700)
    acc.feed(_frame(300, 5000))  # speech
    result = acc.feed(_frame(100, 0))  # brief pause, well under silence_ms
    assert result is None


def test_returns_utterance_after_enough_trailing_silence():
    acc = UtteranceAccumulator(
        sample_rate=SAMPLE_RATE, min_speech_ms=200, silence_ms=300, energy_threshold=300
    )
    acc.feed(_frame(300, 5000))  # speech, exceeds min_speech_ms
    result = acc.feed(_frame(400, 0))  # silence, exceeds silence_ms

    assert result is not None
    assert len(result) > 0


def test_leading_silence_before_any_speech_is_dropped():
    acc = UtteranceAccumulator(sample_rate=SAMPLE_RATE, min_speech_ms=200, silence_ms=300)
    result = acc.feed(_frame(500, 0))
    assert result is None


def test_force_flushes_at_max_utterance_length():
    acc = UtteranceAccumulator(
        sample_rate=SAMPLE_RATE,
        min_speech_ms=100,
        silence_ms=10_000,  # never reached naturally in this test
        max_utterance_ms=500,
    )
    result = None
    for _ in range(10):
        result = acc.feed(_frame(100, 5000))
        if result is not None:
            break

    assert result is not None


def test_accumulator_resets_after_flush_for_next_utterance():
    acc = UtteranceAccumulator(
        sample_rate=SAMPLE_RATE, min_speech_ms=200, silence_ms=300, energy_threshold=300
    )
    acc.feed(_frame(300, 5000))
    first = acc.feed(_frame(400, 0))
    assert first is not None

    # Should behave like a fresh accumulator for the next utterance.
    assert acc.feed(_frame(100, 5000)) is None


def test_default_silence_ms_is_tuned_for_lower_latency():
    """
    Locks in a deliberate latency tuning: reduced from an earlier 700ms
    default to 500ms so Malli detects "caller finished speaking" faster,
    per the explicit "quick but don't cut them off" requirement - not an
    accidental regression if this ever changes back.
    """
    acc = UtteranceAccumulator(sample_rate=SAMPLE_RATE)
    assert acc._silence_ms == 500


def test_rms_energy_is_publicly_importable_for_barge_in_detection():
    # telephony/ws_bridge.py's barge-in check reuses this exact function -
    # verify it's exported (not the old private _rms_energy name) and
    # behaves sanely on silence vs loud audio.
    assert rms_energy(_frame(100, 0)) < rms_energy(_frame(100, 5000))
