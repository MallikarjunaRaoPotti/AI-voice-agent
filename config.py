"""
Central configuration for Malli Voice Agent.

All provider-specific values (API keys, model names, speaker, audio
settings) are loaded from environment variables / a local .env file here,
so no other module should read os.environ directly. This keeps Phase 2
(telephony) able to swap providers/settings without touching business logic.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

logger = logging.getLogger("malli.config")

# Known-good male Telugu-capable Sarvam Bulbul speakers (as of writing).
# See README.md for how to verify/update this list against current docs.
DEFAULT_MALE_SPEAKER = "ratan"

DEFAULT_GEMINI_MODEL = "gemini-3.1-flash-lite"
DEFAULT_SARVAM_STT_MODEL = "saaras:v3"
DEFAULT_SARVAM_TTS_MODEL = "bulbul:v3"
DEFAULT_LANGUAGE_CODE = "te-IN"
DEFAULT_RECORD_SECONDS = 6
DEFAULT_MIC_SAMPLE_RATE = 16000
DEFAULT_LOG_LEVEL = "INFO"

# Phase 2 (telephony) defaults. Exotel accounts are pinned to one regional
# datacenter (e.g. https://api.in.exotel.com = Mumbai, https://api.exotel.com
# = Singapore), and hitting the wrong one returns a plain 401 that looks
# identical to a bad credential. This default is only a fallback - the
# correct value for any given account is shown verbatim as "Subdomain" on
# that account's Exotel dashboard API Credentials page and must be checked
# there, never assumed.
DEFAULT_EXOTEL_BASE_URL = "https://api.exotel.com"
DEFAULT_EXOTEL_STREAM_SAMPLE_RATE = 8000


class ConfigError(Exception):
    """Raised when required configuration is missing or invalid."""


def _env(name: str, default: str = "") -> str:
    value = os.getenv(name, default)
    return value.strip() if value else value


def _env_int(name: str, default: int) -> int:
    raw = _env(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        logger.warning(
            "Environment variable %s=%r is not a valid integer; using default %s",
            name,
            raw,
            default,
        )
        return default


@dataclass(frozen=True)
class Config:
    sarvam_api_key: str
    gemini_api_key: str

    gemini_model: str
    sarvam_stt_model: str
    sarvam_tts_model: str
    sarvam_tts_speaker: str
    language_code: str

    record_seconds: int
    mic_sample_rate: int
    log_level: str

    # Phase 2 (telephony) only. Left blank ("") if unset - Phase 1's
    # main.py never requires these, only server.py does (see
    # require_exotel_config below).
    exotel_api_key: str
    exotel_api_token: str
    exotel_account_sid: str
    exotel_exophone: str
    exotel_base_url: str
    public_base_url: str
    exotel_stream_sample_rate: int

    @staticmethod
    def load(env_file: str | os.PathLike | None = None) -> "Config":
        """
        Load configuration from a .env file (if present) and the process
        environment, validating that required secrets are set.

        Raises:
            ConfigError: with a human-readable message explaining exactly
            what is missing and how to fix it.
        """
        dotenv_path = Path(env_file) if env_file else Path(".env")
        if dotenv_path.exists():
            load_dotenv(dotenv_path=dotenv_path, override=False)
        else:
            # Still allow variables set directly in the environment.
            load_dotenv(override=False)

        sarvam_api_key = _env("SARVAM_API_KEY")
        gemini_api_key = _env("GEMINI_API_KEY")

        missing = []
        if not sarvam_api_key:
            missing.append("SARVAM_API_KEY")
        if not gemini_api_key:
            missing.append("GEMINI_API_KEY")

        if missing:
            raise ConfigError(
                "Missing required environment variable(s): "
                + ", ".join(missing)
                + ".\n"
                "Fix: copy .env.example to .env and fill in the missing "
                "value(s).\n"
                "  - SARVAM_API_KEY: get one at https://dashboard.sarvam.ai/\n"
                "  - GEMINI_API_KEY: get one at https://aistudio.google.com/apikey"
            )

        gemini_model = _env("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL
        sarvam_stt_model = _env("SARVAM_STT_MODEL") or DEFAULT_SARVAM_STT_MODEL
        sarvam_tts_model = _env("SARVAM_TTS_MODEL") or DEFAULT_SARVAM_TTS_MODEL
        sarvam_tts_speaker = _env("SARVAM_TTS_SPEAKER") or DEFAULT_MALE_SPEAKER
        language_code = _env("SARVAM_LANGUAGE_CODE") or DEFAULT_LANGUAGE_CODE

        record_seconds = _env_int("RECORD_SECONDS", DEFAULT_RECORD_SECONDS)
        mic_sample_rate = _env_int("MIC_SAMPLE_RATE", DEFAULT_MIC_SAMPLE_RATE)
        log_level = (_env("LOG_LEVEL") or DEFAULT_LOG_LEVEL).upper()

        for name, value in (
            ("GEMINI_MODEL", gemini_model),
            ("SARVAM_STT_MODEL", sarvam_stt_model),
            ("SARVAM_TTS_MODEL", sarvam_tts_model),
            ("SARVAM_TTS_SPEAKER", sarvam_tts_speaker),
        ):
            if not _env(name):
                logger.info(
                    "%s not set in .env; using default %r. "
                    "Verify this is still current in the provider docs.",
                    name,
                    value,
                )

        exotel_api_key = _env("EXOTEL_API_KEY")
        exotel_api_token = _env("EXOTEL_API_TOKEN")
        exotel_account_sid = _env("EXOTEL_ACCOUNT_SID")
        exotel_exophone = _env("EXOTEL_EXOPHONE")
        exotel_base_url = (_env("EXOTEL_BASE_URL") or DEFAULT_EXOTEL_BASE_URL).rstrip("/")
        public_base_url = _env("PUBLIC_BASE_URL").rstrip("/")
        exotel_stream_sample_rate = _env_int(
            "EXOTEL_STREAM_SAMPLE_RATE", DEFAULT_EXOTEL_STREAM_SAMPLE_RATE
        )

        return Config(
            sarvam_api_key=sarvam_api_key,
            gemini_api_key=gemini_api_key,
            gemini_model=gemini_model,
            sarvam_stt_model=sarvam_stt_model,
            sarvam_tts_model=sarvam_tts_model,
            sarvam_tts_speaker=sarvam_tts_speaker,
            language_code=language_code,
            record_seconds=record_seconds,
            mic_sample_rate=mic_sample_rate,
            log_level=log_level,
            exotel_api_key=exotel_api_key,
            exotel_api_token=exotel_api_token,
            exotel_account_sid=exotel_account_sid,
            exotel_exophone=exotel_exophone,
            exotel_base_url=exotel_base_url,
            public_base_url=public_base_url,
            exotel_stream_sample_rate=exotel_stream_sample_rate,
        )

    def require_exotel_config(self) -> None:
        """
        Raise ConfigError if any setting required to run the Phase 2
        telephony server (server.py) is missing. This is NOT called by
        Phase 1's main.py, which never needs Exotel credentials.
        """
        missing = [
            name
            for name, value in (
                ("EXOTEL_API_KEY", self.exotel_api_key),
                ("EXOTEL_API_TOKEN", self.exotel_api_token),
                ("EXOTEL_ACCOUNT_SID", self.exotel_account_sid),
                ("EXOTEL_EXOPHONE", self.exotel_exophone),
                ("PUBLIC_BASE_URL", self.public_base_url),
            )
            if not value
        ]
        if missing:
            raise ConfigError(
                "Missing required environment variable(s) for the phone-call "
                "server: " + ", ".join(missing) + ".\n"
                "Fix: fill these in .env.\n"
                "  - EXOTEL_API_KEY / EXOTEL_API_TOKEN / EXOTEL_ACCOUNT_SID: "
                "from your Exotel dashboard under Settings > API Settings.\n"
                "  - EXOTEL_EXOPHONE: the phone number assigned to your "
                "Exotel trial account.\n"
                "  - PUBLIC_BASE_URL: a publicly reachable https URL for "
                "this machine (e.g. from `ngrok http 8000`) - see README.md "
                "'Phase 2: Phone calls' section."
            )

    def __repr__(self) -> str:  # pragma: no cover - safety net for logging
        return (
            "Config(sarvam_api_key=***, gemini_api_key=***, "
            f"gemini_model={self.gemini_model!r}, "
            f"sarvam_stt_model={self.sarvam_stt_model!r}, "
            f"sarvam_tts_model={self.sarvam_tts_model!r}, "
            f"sarvam_tts_speaker={self.sarvam_tts_speaker!r}, "
            f"language_code={self.language_code!r}, "
            f"record_seconds={self.record_seconds}, "
            f"mic_sample_rate={self.mic_sample_rate}, "
            f"log_level={self.log_level!r}, "
            "exotel_api_key=***, exotel_api_token=***, "
            f"exotel_account_sid={self.exotel_account_sid!r}, "
            f"exotel_exophone={self.exotel_exophone!r}, "
            f"exotel_base_url={self.exotel_base_url!r}, "
            f"public_base_url={self.public_base_url!r}, "
            f"exotel_stream_sample_rate={self.exotel_stream_sample_rate})"
        )
