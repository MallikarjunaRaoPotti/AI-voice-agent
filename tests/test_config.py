import pytest

from config import Config, ConfigError


def _clear_malli_env(monkeypatch):
    for key in [
        "SARVAM_API_KEY",
        "GEMINI_API_KEY",
        "GEMINI_MODEL",
        "SARVAM_STT_MODEL",
        "SARVAM_TTS_MODEL",
        "SARVAM_TTS_SPEAKER",
        "SARVAM_LANGUAGE_CODE",
        "RECORD_SECONDS",
        "MIC_SAMPLE_RATE",
        "LOG_LEVEL",
        "EXOTEL_API_KEY",
        "EXOTEL_API_TOKEN",
        "EXOTEL_ACCOUNT_SID",
        "EXOTEL_EXOPHONE",
        "EXOTEL_BASE_URL",
        "PUBLIC_BASE_URL",
        "EXOTEL_STREAM_SAMPLE_RATE",
    ]:
        monkeypatch.delenv(key, raising=False)


def test_missing_both_keys_raises_clear_error(monkeypatch, tmp_path):
    _clear_malli_env(monkeypatch)
    empty_env = tmp_path / ".env"
    empty_env.write_text("", encoding="utf-8")

    with pytest.raises(ConfigError) as exc_info:
        Config.load(env_file=empty_env)

    message = str(exc_info.value)
    assert "SARVAM_API_KEY" in message
    assert "GEMINI_API_KEY" in message


def test_missing_gemini_key_only(monkeypatch, tmp_path):
    _clear_malli_env(monkeypatch)
    env_file = tmp_path / ".env"
    env_file.write_text("SARVAM_API_KEY=sarvam-test-key\n", encoding="utf-8")

    with pytest.raises(ConfigError) as exc_info:
        Config.load(env_file=env_file)

    message = str(exc_info.value)
    assert "GEMINI_API_KEY" in message
    assert "SARVAM_API_KEY" not in message.split("Fix:")[0]


def test_defaults_applied_when_optional_values_blank(monkeypatch, tmp_path):
    _clear_malli_env(monkeypatch)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "SARVAM_API_KEY=sarvam-test-key\nGEMINI_API_KEY=gemini-test-key\n",
        encoding="utf-8",
    )

    config = Config.load(env_file=env_file)

    assert config.sarvam_api_key == "sarvam-test-key"
    assert config.gemini_api_key == "gemini-test-key"
    assert config.gemini_model  # non-empty default
    assert config.sarvam_stt_model  # non-empty default
    assert config.sarvam_tts_model  # non-empty default
    assert config.sarvam_tts_speaker  # non-empty default
    assert config.language_code == "te-IN"
    assert config.record_seconds > 0
    assert config.mic_sample_rate > 0


def test_explicit_values_override_defaults(monkeypatch, tmp_path):
    _clear_malli_env(monkeypatch)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "SARVAM_API_KEY=k1\n"
        "GEMINI_API_KEY=k2\n"
        "GEMINI_MODEL=gemini-test\n"
        "SARVAM_STT_MODEL=saaras:v4\n"
        "SARVAM_TTS_MODEL=bulbul:v2\n"
        "SARVAM_TTS_SPEAKER=shubh\n"
        "RECORD_SECONDS=10\n"
        "MIC_SAMPLE_RATE=44100\n",
        encoding="utf-8",
    )

    config = Config.load(env_file=env_file)

    assert config.gemini_model == "gemini-test"
    assert config.sarvam_stt_model == "saaras:v4"
    assert config.sarvam_tts_model == "bulbul:v2"
    assert config.sarvam_tts_speaker == "shubh"
    assert config.record_seconds == 10
    assert config.mic_sample_rate == 44100


def test_config_repr_never_leaks_secrets(monkeypatch, tmp_path):
    _clear_malli_env(monkeypatch)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "SARVAM_API_KEY=super-secret-sarvam\nGEMINI_API_KEY=super-secret-gemini\n"
        "EXOTEL_API_KEY=super-secret-exotel-key\n"
        "EXOTEL_API_TOKEN=super-secret-exotel-token\n",
        encoding="utf-8",
    )

    config = Config.load(env_file=env_file)
    text = repr(config)

    assert "super-secret-sarvam" not in text
    assert "super-secret-gemini" not in text
    assert "super-secret-exotel-key" not in text
    assert "super-secret-exotel-token" not in text


def test_phase1_config_load_does_not_require_exotel_vars(monkeypatch, tmp_path):
    """Phase 1 (main.py) must keep working with zero Exotel configuration."""
    _clear_malli_env(monkeypatch)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "SARVAM_API_KEY=k1\nGEMINI_API_KEY=k2\n", encoding="utf-8"
    )

    config = Config.load(env_file=env_file)

    assert config.exotel_api_key == ""
    assert config.exotel_api_token == ""
    assert config.exotel_account_sid == ""
    assert config.exotel_exophone == ""
    assert config.public_base_url == ""
    assert config.exotel_base_url == "https://api.exotel.com"
    assert config.exotel_stream_sample_rate == 8000


def test_exotel_explicit_values_and_trailing_slash_stripped(monkeypatch, tmp_path):
    _clear_malli_env(monkeypatch)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "SARVAM_API_KEY=k1\n"
        "GEMINI_API_KEY=k2\n"
        "EXOTEL_API_KEY=ek\n"
        "EXOTEL_API_TOKEN=et\n"
        "EXOTEL_ACCOUNT_SID=sid123\n"
        "EXOTEL_EXOPHONE=+910000000000\n"
        "EXOTEL_BASE_URL=https://api.in.exotel.com/\n"
        "PUBLIC_BASE_URL=https://example.ngrok-free.app/\n"
        "EXOTEL_STREAM_SAMPLE_RATE=16000\n",
        encoding="utf-8",
    )

    config = Config.load(env_file=env_file)

    assert config.exotel_api_key == "ek"
    assert config.exotel_api_token == "et"
    assert config.exotel_account_sid == "sid123"
    assert config.exotel_exophone == "+910000000000"
    # Explicit override (Mumbai) must win over the default (Singapore),
    # and its trailing slash must be stripped just like PUBLIC_BASE_URL's.
    assert config.exotel_base_url == "https://api.in.exotel.com"
    assert config.public_base_url == "https://example.ngrok-free.app"
    assert config.exotel_stream_sample_rate == 16000


def test_require_exotel_config_raises_when_incomplete(monkeypatch, tmp_path):
    _clear_malli_env(monkeypatch)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "SARVAM_API_KEY=k1\nGEMINI_API_KEY=k2\n"
        "EXOTEL_API_KEY=ek\nEXOTEL_API_TOKEN=et\n",
        encoding="utf-8",
    )
    config = Config.load(env_file=env_file)

    with pytest.raises(ConfigError) as exc_info:
        config.require_exotel_config()

    message = str(exc_info.value)
    assert "EXOTEL_ACCOUNT_SID" in message
    assert "EXOTEL_EXOPHONE" in message
    assert "PUBLIC_BASE_URL" in message
    assert "EXOTEL_API_KEY" not in message.split("Fix:")[0]


def test_require_exotel_config_passes_when_complete(monkeypatch, tmp_path):
    _clear_malli_env(monkeypatch)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "SARVAM_API_KEY=k1\nGEMINI_API_KEY=k2\n"
        "EXOTEL_API_KEY=ek\nEXOTEL_API_TOKEN=et\n"
        "EXOTEL_ACCOUNT_SID=sid123\nEXOTEL_EXOPHONE=+910000000000\n"
        "PUBLIC_BASE_URL=https://example.ngrok-free.app\n",
        encoding="utf-8",
    )
    config = Config.load(env_file=env_file)

    config.require_exotel_config()  # should not raise
