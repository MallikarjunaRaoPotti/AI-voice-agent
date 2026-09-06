"""
Malli - Telugu AI voice agent, Phase 1 (local microphone/speaker demo).

Flow per turn:
    microphone -> Sarvam STT -> Gemini LLM -> Sarvam TTS -> speaker

Run with:
    python main.py
"""
from __future__ import annotations

import logging
import sys

# Windows consoles often default to a non-UTF-8 codepage (e.g. cp1252),
# which cannot encode Telugu script and would crash print()/logging calls.
# Force UTF-8 output before anything tries to print Telugu text.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

from app.audio import AudioError, play_wav_bytes, record_audio, save_wav, temp_wav_path
from app.conversation import ConversationManager, GeminiLanguageModel, LlmError
from app.prompts import GOODBYE_TEXT, GREETING_TEXT, NO_SPEECH_TEXT, is_exit_phrase
from app.stt import EmptyTranscriptionError, SarvamSpeechToText, SttError
from app.tts import SarvamTextToSpeech, TtsError
from config import Config, ConfigError

logger = logging.getLogger("malli")


def setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level, logging.INFO),
        format="[%(levelname)s] %(message)s",
    )
    # The Gemini SDK logs an internal recommendation notice (about using
    # Chat.send_message instead of Models.generate_content) that is not
    # actionable for us and would otherwise clutter the conversation output.
    logging.getLogger("google_genai").setLevel(logging.ERROR)


def speak(tts: SarvamTextToSpeech, text: str) -> None:
    logger.info("Malli: %s", text)
    audio_bytes = tts.synthesize(text)
    play_wav_bytes(audio_bytes)


def listen(config: Config, stt: SarvamSpeechToText) -> str:
    logger.info("Listening... (speak now, you have %d seconds)", config.record_seconds)
    samples, samplerate = record_audio(config.record_seconds, config.mic_sample_rate)
    with temp_wav_path() as wav_path:
        save_wav(wav_path, samples, samplerate)
        transcript = stt.transcribe(wav_path)
    logger.info("You said: %s", transcript)
    return transcript


def run() -> int:
    try:
        config = Config.load()
    except ConfigError as exc:
        print(f"\nConfiguration error:\n{exc}\n", file=sys.stderr)
        return 1

    setup_logging(config.log_level)
    logger.info("Malli started")
    logger.info(
        "Using Gemini model=%s, Sarvam STT model=%s, Sarvam TTS model=%s, speaker=%s",
        config.gemini_model,
        config.sarvam_stt_model,
        config.sarvam_tts_model,
        config.sarvam_tts_speaker,
    )

    tts = SarvamTextToSpeech(
        api_key=config.sarvam_api_key,
        model=config.sarvam_tts_model,
        speaker=config.sarvam_tts_speaker,
        language_code=config.language_code,
    )
    stt = SarvamSpeechToText(
        api_key=config.sarvam_api_key,
        model=config.sarvam_stt_model,
        language_code=config.language_code,
    )
    llm = GeminiLanguageModel(api_key=config.gemini_api_key, model=config.gemini_model)
    conversation = ConversationManager(llm=llm)

    print("=" * 60)
    print(" Malli - Telugu AI Voice Agent (Phase 1: local demo)")
    print(" Press Ctrl+C at any time to quit.")
    print("=" * 60)

    try:
        speak(tts, GREETING_TEXT)

        while True:
            try:
                user_text = listen(config, stt)
            except EmptyTranscriptionError:
                logger.info("No speech detected.")
                speak(tts, NO_SPEECH_TEXT)
                continue

            if is_exit_phrase(user_text):
                speak(tts, GOODBYE_TEXT)
                break

            logger.info("Generating response...")
            reply = conversation.generate_reply(user_text)
            speak(tts, reply)

    except KeyboardInterrupt:
        print("\nStopped by user.")
        return 0
    except (AudioError, SttError, TtsError, LlmError) as exc:
        print(f"\nError:\n{exc}\n", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(run())
