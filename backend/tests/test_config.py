"""Tests for typed configuration, validation, and secret safety."""

import pytest
from pydantic import ValidationError

from app.config import Settings


def test_default_configuration() -> None:
    cfg = Settings(_env_file=None)
    assert cfg.app_env == "development"
    assert cfg.port == 8000
    assert cfg.log_level == "INFO"
    assert cfg.frontend_url == "http://localhost:3000"
    assert cfg.deepgram_stt_model == "nova-3"
    assert cfg.deepgram_language == "en"
    assert cfg.deepgram_tts_en_model == "aura-asteria-en"
    assert cfg.groq_model == "openai/gpt-oss-20b"
    assert cfg.enable_interruption is False
    assert cfg.enable_smart_turn is False
    assert cfg.enable_vad is False
    assert cfg.max_concurrent_sessions == 1
    assert cfg.max_session_duration_seconds == 180
    assert cfg.deepgram_api_key is None
    assert cfg.groq_api_key is None


def test_environment_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("PORT", "9000")
    monkeypatch.setenv("LOG_LEVEL", "warning")
    monkeypatch.setenv("FRONTEND_URL", "https://a.example.com, https://b.example.com")
    monkeypatch.setenv("MAX_CONCURRENT_SESSIONS", "2")
    monkeypatch.setenv("MAX_SESSION_DURATION_SECONDS", "240")
    monkeypatch.setenv("ENABLE_INTERRUPTION", "true")
    monkeypatch.setenv("DEEPGRAM_API_KEY", "dg-test-secret")
    monkeypatch.setenv("GROQ_API_KEY", "groq-test-secret")
    # Unrelated future milestone vars should be ignored safely.
    monkeypatch.setenv("SUPABASE_URL", "https://unused.supabase.co")

    cfg = Settings(_env_file=None)
    assert cfg.app_env == "production"
    assert cfg.port == 9000
    assert cfg.log_level == "WARNING"
    assert cfg.cors_origins == ["https://a.example.com", "https://b.example.com"]
    assert cfg.max_concurrent_sessions == 2
    assert cfg.max_session_duration_seconds == 240
    assert cfg.enable_interruption is True
    cfg.validate_provider_credentials()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"port": 0},
        {"port": 70000},
        {"max_concurrent_sessions": 0},
        {"max_session_duration_seconds": 0},
        {"max_session_duration_seconds": 9999},
        {"app_env": "invalid-env"},
        {"log_level": "NOISE"},
        {"frontend_url": "   "},
        {"frontend_url": "*"},
        {"frontend_url": "https://*.example.com"},
        {"frontend_url": "ftp://example.com"},
        {"frontend_url": "https://user:pass@example.com"},
        {"frontend_url": "https://example.com/path"},
        {"frontend_url": "https://example.com?a=1"},
        {"frontend_url": "https://example.com#frag"},
        {"frontend_url": "https://example.com:99999"},
        {"frontend_url": "https:///nohost"},
        {"frontend_url": "null"},
    ],
)
def test_invalid_configuration_rejected(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **kwargs)


def test_origin_normalization_and_matching() -> None:
    cfg = Settings(
        _env_file=None,
        frontend_url="HTTPS://Example.COM:443/, http://localhost:3000/, https://example.com",
    )
    assert cfg.cors_origins == ["https://example.com", "http://localhost:3000"]
    assert cfg.is_origin_allowed("https://example.com") is True
    assert cfg.is_origin_allowed("https://EXAMPLE.com:443/") is True
    assert cfg.is_origin_allowed("http://localhost:3000") is True
    assert cfg.is_origin_allowed("http://localhost:3001") is False
    assert cfg.is_origin_allowed("null") is False
    assert cfg.is_origin_allowed(None) is False
    assert cfg.is_origin_allowed("https://evil.example.com") is False


def test_missing_provider_credentials_fails_readiness_check() -> None:
    cfg = Settings(_env_file=None, deepgram_api_key="   ", groq_api_key="")
    with pytest.raises(ValueError, match="DEEPGRAM_API_KEY, GROQ_API_KEY"):
        cfg.validate_provider_credentials()

    only_dg = Settings(_env_file=None, deepgram_api_key="secret-dg", groq_api_key=None)
    with pytest.raises(ValueError) as exc_info:
        only_dg.validate_provider_credentials()
    assert "GROQ_API_KEY" in str(exc_info.value)
    assert "secret-dg" not in str(exc_info.value)


def test_secret_safe_representation_and_errors() -> None:
    dg_secret = "dg_super_secret_value_12345"
    groq_secret = "gsk_super_secret_value_67890"
    cfg = Settings(
        _env_file=None,
        deepgram_api_key=dg_secret,
        groq_api_key=groq_secret,
    )
    rendered = f"{cfg!r} {cfg!s} {cfg.model_dump()}"
    assert dg_secret not in rendered
    assert groq_secret not in rendered

    with pytest.raises(ValidationError) as exc_info:
        Settings(_env_file=None, port="not-a-port", deepgram_api_key=dg_secret)
    assert dg_secret not in str(exc_info.value)
    assert "not-a-port" not in str(exc_info.value)


def test_normalize_asyncpg_url_encodes_special_password_chars() -> None:
    from sqlalchemy.engine.url import make_url

    from app.db.session import normalize_asyncpg_url

    raw = "postgresql://postgres.ref:p@ss:word@aws-0-region.pooler.supabase.com:5432/postgres"
    normalized, connect_args = normalize_asyncpg_url(raw)
    sa_url = make_url(normalized)
    assert sa_url.drivername == "postgresql+asyncpg"
    assert sa_url.host == "aws-0-region.pooler.supabase.com"
    assert sa_url.port == 5432
    assert sa_url.username == "postgres.ref"
    assert connect_args["statement_cache_size"] == 0
    assert connect_args["prepared_statement_cache_size"] == 0
    assert connect_args["ssl"] == "require"

    # Already percent-encoded passwords must not be double-encoded.
    encoded = "postgresql://postgres.ref:p%40ss@aws-0-region.pooler.supabase.com:5432/postgres"
    norm_encoded, _ = normalize_asyncpg_url(encoded)
    assert "%2540" not in norm_encoded
    assert "p%40ss@" in norm_encoded
