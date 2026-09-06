"""
Minimal energy-based voice activity detection for streaming call audio.

Phase 1 used a fixed 6-second recording window per turn (see
app/audio.py record_audio). Over a live phone call there's no such fixed
window - we must detect when the caller has stopped talking from the
continuous incoming audio stream instead. This is a simple RMS-energy
threshold detector, not a trained VAD model - good enough to chunk speech
into turns for an MVP, not to reject background noise perfectly.

NOTE: `energy_threshold`'s default is a starting point, not verified
against real telephony audio (which has a different noise floor than a
local microphone) - tune it after the first real test call if utterances
are cut short or never end.
"""
from __future__ import annotations

import numpy as np

SAMPLE_WIDTH_BYTES = 2  # 16-bit PCM


class UtteranceAccumulator:
    def __init__(
        self,
        sample_rate: int,
        energy_threshold: int = 300,
        min_speech_ms: int = 300,
        silence_ms: int = 500,
        max_utterance_ms: int = 15000,
    ) -> None:
        self._sample_rate = sample_rate
        self._energy_threshold = energy_threshold
        self._min_speech_ms = min_speech_ms
        self._silence_ms = silence_ms
        self._max_utterance_ms = max_utterance_ms

        self._buffer = bytearray()
        self._speech_ms = 0.0
        self._trailing_silence_ms = 0.0
        self._has_started_speaking = False

    def feed(self, pcm16_frame: bytes) -> bytes | None:
        """
        Feed one chunk of raw 16-bit PCM mono audio.

        Returns the accumulated utterance (raw PCM bytes) once the caller
        has stopped speaking (min_speech_ms of speech followed by
        silence_ms of silence), or once max_utterance_ms is reached as a
        safety cap. Returns None while the utterance is still in progress.
        """
        if not pcm16_frame:
            return None

        frame_ms = (len(pcm16_frame) / SAMPLE_WIDTH_BYTES) / self._sample_rate * 1000
        is_speech = rms_energy(pcm16_frame) >= self._energy_threshold

        if is_speech:
            self._buffer.extend(pcm16_frame)
            self._has_started_speaking = True
            self._speech_ms += frame_ms
            self._trailing_silence_ms = 0.0
        elif self._has_started_speaking:
            # Keep buffering brief silence too, so short pauses mid-sentence
            # don't get clipped out of the returned utterance.
            self._buffer.extend(pcm16_frame)
            self._trailing_silence_ms += frame_ms
        else:
            # Silence before the caller has started speaking at all - drop it.
            return None

        total_ms = self._speech_ms + self._trailing_silence_ms
        ready = self._speech_ms >= self._min_speech_ms and (
            self._trailing_silence_ms >= self._silence_ms
            or total_ms >= self._max_utterance_ms
        )
        if ready:
            return self._flush()
        return None

    def _flush(self) -> bytes:
        result = bytes(self._buffer)
        self._buffer.clear()
        self._speech_ms = 0.0
        self._trailing_silence_ms = 0.0
        self._has_started_speaking = False
        return result


def rms_energy(pcm16_frame: bytes) -> float:
    """
    Public (used by both UtteranceAccumulator here and
    telephony/ws_bridge.py's barge-in detection, which needs the same
    "is this frame loud enough to be speech" check on frames arriving
    while Malli is still talking).
    """
    samples = np.frombuffer(pcm16_frame, dtype=np.int16).astype(np.float64)
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(samples**2)))
