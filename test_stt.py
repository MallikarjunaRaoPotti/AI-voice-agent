"""
Milestone 2: verify Sarvam Telugu STT works end-to-end.

Run with:
    python test_stt.py

This records a few seconds from your microphone and prints the Telugu
transcription. No speaker output is used.
"""
from __future__ import annotations

import logging
import sys

# Windows consoles often default to a non-UTF-8 codepage (e.g. cp1252),
# which cannot encode Telugu script and would crash print()/logging calls.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

from app.audio import AudioError, record_audio, save_wav, temp_wav_path
from app.stt import EmptyTranscriptionError, SarvamSpeechToText, SttError
from config import Config, ConfigError

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger("malli.test_stt")


def main() -> int:
    try:
        config = Config.load()
    except ConfigError as exc:
        print(f"\nConfiguration error:\n{exc}\n", file=sys.stderr)
        return 1

    logger.info(
        "Recording for %d seconds - speak a short Telugu sentence now...",
        config.record_seconds,
    )

    stt = SarvamSpeechToText(
        api_key=config.sarvam_api_key,
        model=config.sarvam_stt_model,
        language_code=config.language_code,
    )

    try:
        samples, samplerate = record_audio(config.record_seconds, config.mic_sample_rate)
        logger.info("Recording finished. Transcribing...")
        with temp_wav_path() as wav_path:
            save_wav(wav_path, samples, samplerate)
            transcript = stt.transcribe(wav_path)
    except EmptyTranscriptionError:
        print("\nNo speech was recognized. Try speaking louder/closer to the mic.\n")
        return 1
    except (AudioError, SttError) as exc:
        print(f"\nError:\n{exc}\n", file=sys.stderr)
        return 1

    print(f"\nTranscript: {transcript}\n")
    logger.info("Done. If the text above matches what you said, STT is working correctly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
