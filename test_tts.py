"""
Milestone 1: verify Sarvam Telugu TTS works end-to-end.

Run with:
    python test_tts.py

This synthesizes a short Telugu sentence with the configured MALE voice
and plays it through your speakers. No microphone is used.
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

from app.audio import AudioError, play_wav_bytes
from app.tts import SarvamTextToSpeech, TtsError
from config import Config, ConfigError

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger("malli.test_tts")

SAMPLE_TEXT = "హాయ్! నేను మల్లి. మీతో కొంచెం మాట్లాడటానికి వచ్చాను."


def main() -> int:
    try:
        config = Config.load()
    except ConfigError as exc:
        print(f"\nConfiguration error:\n{exc}\n", file=sys.stderr)
        return 1

    logger.info(
        "Synthesizing with model=%s speaker=%s language=%s",
        config.sarvam_tts_model,
        config.sarvam_tts_speaker,
        config.language_code,
    )
    logger.info("Text: %s", SAMPLE_TEXT)

    tts = SarvamTextToSpeech(
        api_key=config.sarvam_api_key,
        model=config.sarvam_tts_model,
        speaker=config.sarvam_tts_speaker,
        language_code=config.language_code,
    )

    try:
        audio_bytes = tts.synthesize(SAMPLE_TEXT)
        logger.info("Received %d bytes of audio. Playing...", len(audio_bytes))
        play_wav_bytes(audio_bytes)
    except (TtsError, AudioError) as exc:
        print(f"\nError:\n{exc}\n", file=sys.stderr)
        return 1

    logger.info("Done. If you heard Telugu speech, TTS is working correctly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
