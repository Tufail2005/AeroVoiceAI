"""Typed application configuration using pydantic-settings."""

from functools import lru_cache
from typing import Literal
from urllib.parse import urlsplit

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_DEFAULT_PORTS = {"http": 80, "https": 443}


def normalize_origin(raw: str) -> str:
    """Validate and normalize a single HTTP/HTTPS origin string.

    Rejects wildcards, embedded credentials, non-root paths, query strings,
    fragments, and invalid schemes, hostnames, or ports.
    """
    value = raw.strip()
    if not value or value.lower() == "null" or "*" in value:
        raise ValueError("Origin must be a concrete HTTP/HTTPS origin without wildcards.")

    parsed = urlsplit(value)
    scheme = parsed.scheme.lower()
    if scheme not in _DEFAULT_PORTS:
        raise ValueError("Origin scheme must be http or https.")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("Origin must not contain embedded credentials.")
    if parsed.path not in ("", "/"):
        raise ValueError("Origin must not contain a path other than an optional root slash.")
    if parsed.query or parsed.fragment:
        raise ValueError("Origin must not contain a query string or fragment.")

    host = parsed.hostname
    if not host or any(ch.isspace() for ch in host):
        raise ValueError("Origin must contain a valid hostname.")

    # Accessing parsed.port validates digits and range (raises ValueError if bad).
    port = parsed.port
    if port is not None and not (1 <= port <= 65535):
        raise ValueError("Origin port must be between 1 and 65535.")

    host_fmt = f"[{host}]" if ":" in host else host
    if port is not None and port != _DEFAULT_PORTS[scheme]:
        return f"{scheme}://{host_fmt}:{port}"
    return f"{scheme}://{host_fmt}"


class Settings(BaseSettings):
    """Application settings loaded from environment variables and optional .env file.

    Provider credentials are optional at startup so health checks and offline tests
    run without live API keys. Call ``validate_provider_credentials()`` before
    opening a voice session.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        hide_input_in_errors=True,
    )

    # Application
    app_env: Literal["development", "staging", "production", "test"] = "development"
    port: int = Field(default=8000, ge=1, le=65535)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    enable_diagnostic_logs: bool = False
    frontend_url: str = "http://localhost:3000"

    # Deepgram
    deepgram_api_key: SecretStr | None = None
    deepgram_stt_model: str = "nova-3"
    deepgram_language: str = "en"
    deepgram_endpointing_ms: int = Field(default=300, ge=0, le=5000)
    deepgram_utterance_end_ms: int = Field(default=1000, ge=0, le=5000)
    deepgram_numerals: bool = False
    deepgram_vad_events: bool = False
    deepgram_keyterms_enabled: bool = False
    deepgram_keyterms_max_terms: int = Field(default=40, ge=0, le=100)
    deepgram_tts_en_model: str = "aura-asteria-en"
    deepgram_tts_speed: float | None = Field(default=None, ge=0.7, le=1.5)
    enable_audio_diagnostics: bool = True

    # STT Provider & Fallback (default: native Deepgram STT without wrapper)
    stt_primary_provider: Literal["gemini", "deepgram"] = "deepgram"
    gemini_stt_model: str = "gemini-transcribe-live-1"
    gemini_stt_language: str = "en-IN"
    gemini_stt_mode: Literal["VERBATIM", "SMART"] = "VERBATIM"
    stt_fallback_enabled: bool = False
    stt_fallback_provider: Literal["deepgram"] = "deepgram"
    stt_connect_timeout_seconds: float = Field(default=8.0, gt=1.0, le=30.0)
    stt_custom_vocabulary_max_terms: int = Field(default=64, ge=0, le=200)
    stt_audio_queue_max_frames: int = Field(default=50, ge=10, le=200)

    # Cloudflare Workers AI (Milestone 7.2.7 / Phase 5 embeddings)
    cloudflare_account_id: SecretStr | None = None
    cloudflare_api_token: SecretStr | None = None
    embedding_provider: Literal["cloudflare", "gemini"] = "cloudflare"
    cloudflare_embedding_model: str = "@cf/baai/bge-base-en-v1.5"
    cloudflare_embedding_pooling: Literal["cls", "mean"] = "cls"
    embedding_dimensions: int = Field(default=768, ge=64, le=3072)

    # Groq
    groq_api_key: SecretStr | None = None
    groq_model: str = "openai/gpt-oss-20b"

    # LLM Provider Chain & Failover (Milestone 7.2.2 / 7.2.7)
    llm_primary_provider: str | None = None
    llm_primary_model: str | None = None
    llm_fallback_enabled: bool = False
    llm_fallback_1_provider: str | None = None
    llm_fallback_1_model: str | None = None
    llm_fallback_2_provider: str | None = None
    llm_fallback_2_model: str | None = None
    llm_request_timeout_seconds: float = Field(default=10.0, gt=1.0, le=60.0)
    llm_first_content_timeout_seconds: float = Field(default=2.2, gt=0.5, le=30.0)
    llm_total_first_content_budget_seconds: float = Field(default=3.8, gt=0.5, le=30.0)
    llm_turn_budget_seconds: float = Field(default=12.0, gt=1.0, le=60.0)
    llm_failover_strategy: Literal["sequential", "budgeted_chain", "health_aware"] = "budgeted_chain"
    llm_max_failover_duration_seconds: float = Field(default=12.0, gt=1.0, le=60.0)
    llm_cooldown_default_seconds: float = Field(default=60.0, gt=1.0, le=3600.0)
    llm_cooldown_max_seconds: float = Field(default=300.0, gt=10.0, le=3600.0)
    llm_gemini_reasoning_effort: Literal["none", "minimal", "low", "medium", "high"] | None = "minimal"
    llm_groq_reasoning_effort: Literal["none", "default", "low", "medium", "high"] | None = "low"
    llm_cloudflare_enable_thinking: bool | None = None
    llm_cloudflare_max_completion_tokens: int | None = Field(default=None, ge=64, le=1024)

    # Gemini (Milestone 3)
    gemini_api_key: SecretStr | None = None
    gemini_embedding_model: str = "gemini-embedding-2"
    gemini_embedding_dimensions: int = Field(default=768, ge=64, le=3072)
    gemini_document_model: str = "gemini-3.5-flash-lite"
    gemini_timeout_seconds: float = Field(default=25.0, gt=0.0, le=120.0)
    gemini_embedding_timeout_seconds: float = Field(default=10.0, gt=0.0, le=60.0)

    # Supabase Auth, Storage & PostgreSQL (Milestones 2–3)
    supabase_url: str | None = None
    supabase_publishable_key: SecretStr | None = None
    supabase_secret_key: SecretStr | None = None
    supabase_jwt_secret: SecretStr | None = None
    supabase_storage_bucket: str = "agent-knowledge"
    database_url: SecretStr | None = None
    migration_database_url: SecretStr | None = None
    db_pool_size: int = Field(default=2, ge=1, le=20)
    db_max_overflow: int = Field(default=1, ge=0, le=20)
    db_pool_timeout: float = Field(default=5.0, gt=0.0, le=60.0)
    db_connect_timeout: float = Field(default=5.0, gt=0.0, le=30.0)
    jwt_jwks_timeout_seconds: float = Field(default=5.0, gt=0.0, le=30.0)
    jwt_jwks_cache_ttl_seconds: int = Field(default=300, ge=10, le=86400)
    ws_auth_timeout_seconds: float = Field(default=10.0, gt=0.0, le=60.0)

    # Voice configuration
    enable_interruption: bool = False
    enable_turnsense: bool = False
    enable_smart_turn: bool = False
    enable_vad: bool = False
    vad_confidence: float = Field(default=0.65, ge=0.0, le=1.0)
    vad_start_secs: float = Field(default=0.20, ge=0.02, le=2.0)
    vad_stop_secs: float = Field(default=0.60, ge=0.1, le=5.0)
    vad_min_volume: float = Field(default=0.60, ge=0.0, le=1.0)
    turnsense_candidate_timeout_ms: int = Field(default=350, ge=100, le=2000)
    turnsense_pause_delay_ms: int = Field(default=300, ge=0, le=1000)
    turnsense_max_pause_ms: int = Field(default=750, ge=200, le=3000)
    turnsense_min_speech_ms: int = Field(default=150, ge=50, le=1000)

    # Resource & knowledge limits
    max_concurrent_sessions: int = Field(default=1, ge=1, le=100)
    max_session_duration_seconds: int = Field(default=180, ge=1, le=3600)
    max_ws_message_bytes: int = Field(default=64 * 1024, ge=64, le=1024 * 1024)
    max_upload_size_mb: int = Field(default=5, ge=1, le=50)
    max_document_pages: int = Field(default=30, ge=1, le=200)
    max_extracted_chars: int = Field(default=500_000, ge=10_000, le=2_000_000)

    # RAG & retrieval configuration (Milestone 3)
    rag_enabled: bool = True
    rag_retrieval_timeout_seconds: float = Field(default=8.0, gt=0.1, le=20.0)
    rag_top_k_candidates: int = Field(default=10, ge=3, le=50)
    rag_final_k: int = Field(default=5, ge=1, le=10)
    rag_adaptive_context_enabled: bool = True
    rag_adaptive_target_k: int = Field(default=3, ge=1, le=5)
    rag_adaptive_max_k: int = Field(default=5, ge=1, le=10)
    rag_rrf_k: int = Field(default=60, ge=1, le=200)
    rag_chunk_target_tokens: int = Field(default=420, ge=100, le=1000)
    rag_chunk_overlap_tokens: int = Field(default=50, ge=0, le=200)
    rag_max_chunk_tokens: int = Field(default=650, ge=200, le=2000)
    rag_defer_ingestion_during_call: bool = True
    rag_ack_enabled: bool = True
    rag_ack_delay_seconds: float = Field(default=0.35, gt=0.0, le=3.0)
    rag_ack_max_words: int = Field(default=8, ge=3, le=15)
    rag_ack_cooldown_seconds: float = Field(default=8.0, ge=0.0, le=60.0)

    # Business tools configuration (Milestone 5)
    business_timezone: str = "Asia/Kolkata"
    enable_demo_seed: bool = True
    tool_max_calls_per_turn: int = Field(default=3, ge=1, le=6)
    tool_max_llm_passes_per_turn: int = Field(default=4, ge=2, le=8)
    tool_timeout_seconds: float = Field(default=6.0, gt=0.5, le=20.0)
    tool_ack_delay_seconds: float = Field(default=0.9, gt=0.1, le=5.0)
    booking_confirmation_ttl_seconds: int = Field(default=120, ge=30, le=300)

    # Session history & observability (Milestone 6)
    enable_session_history: bool = True
    enable_transcript_storage: bool = False
    session_history_retention_days: int = Field(default=30, ge=1, le=365)
    telemetry_queue_max_size: int = Field(default=256, ge=16, le=4096)
    telemetry_batch_size: int = Field(default=25, ge=1, le=200)
    telemetry_flush_interval_seconds: float = Field(default=2.0, gt=0.1, le=30.0)
    telemetry_write_timeout_seconds: float = Field(default=10.0, gt=0.2, le=20.0)
    telemetry_max_retries: int = Field(default=2, ge=0, le=5)
    stale_session_timeout_seconds: int = Field(default=600, ge=60, le=86400)

    # Abuse prevention & public-demo guardrails (Milestone 7.1)
    public_demo_mode: bool = False
    trust_proxy_headers: bool = False
    idle_session_timeout_seconds: int = Field(default=45, ge=0, le=600)
    ws_max_inbound_audio_bytes_per_sec: int = Field(default=64_000, ge=8_000, le=512_000)
    rate_limit_ws_per_minute: int = Field(default=20, ge=1, le=600)
    rate_limit_auth_per_minute: int = Field(default=30, ge=1, le=600)
    rate_limit_user_per_minute: int = Field(default=120, ge=1, le=1200)
    rate_limit_uploads_per_hour: int = Field(default=10, ge=1, le=500)
    daily_voice_sessions_per_user: int = Field(default=0, ge=0, le=1000)
    telemetry_max_pending_finalizations: int = Field(default=4, ge=1, le=32)

    @field_validator(
        "deepgram_api_key",
        "cloudflare_account_id",
        "cloudflare_api_token",
        "groq_api_key",
        "gemini_api_key",
        "llm_primary_provider",
        "llm_primary_model",
        "llm_fallback_1_provider",
        "llm_fallback_1_model",
        "llm_fallback_2_provider",
        "llm_fallback_2_model",
        "supabase_url",
        "supabase_publishable_key",
        "supabase_secret_key",
        "supabase_jwt_secret",
        "database_url",
        "migration_database_url",
        mode="before",
    )
    @classmethod
    def _empty_str_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("supabase_url")
    @classmethod
    def _normalize_supabase_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return value.strip().rstrip("/")

    @field_validator("log_level", mode="before")
    @classmethod
    def _normalize_log_level(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().upper()
        return value

    @field_validator("app_env", mode="before")
    @classmethod
    def _normalize_app_env(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("frontend_url")
    @classmethod
    def _validate_frontend_url(cls, value: str) -> str:
        raw_origins = [origin.strip() for origin in value.split(",") if origin.strip()]
        if not raw_origins:
            raise ValueError("FRONTEND_URL must contain at least one valid origin.")
        normalized = [normalize_origin(origin) for origin in raw_origins]
        # Preserve order while deduplicating.
        return ",".join(dict.fromkeys(normalized))

    @property
    def cors_origins(self) -> list[str]:
        return [origin.strip() for origin in self.frontend_url.split(",") if origin.strip()]

    def is_origin_allowed(self, origin: str | None) -> bool:
        """Return True only when ``origin`` normalizes to a configured allowed origin."""
        if not origin:
            return False
        try:
            normalized = normalize_origin(origin)
        except ValueError:
            return False
        return normalized in self.cors_origins

    @property
    def is_cloudflare_configured(self) -> bool:
        return bool(
            self.cloudflare_account_id
            and self.cloudflare_account_id.get_secret_value().strip()
            and self.cloudflare_api_token
            and self.cloudflare_api_token.get_secret_value().strip()
        )

    @property
    def is_gemini_configured(self) -> bool:
        return bool(self.gemini_api_key and self.gemini_api_key.get_secret_value().strip())

    @property
    def is_storage_configured(self) -> bool:
        return bool(
            self.supabase_url
            and self.supabase_url.strip()
            and self.supabase_secret_key
            and self.supabase_secret_key.get_secret_value().strip()
        )

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    @property
    def is_database_configured(self) -> bool:
        return bool(self.database_url and self.database_url.get_secret_value().strip())

    @property
    def is_auth_configured(self) -> bool:
        has_url = bool(self.supabase_url and self.supabase_url.strip())
        has_secret = bool(
            self.supabase_jwt_secret and self.supabase_jwt_secret.get_secret_value().strip()
        )
        return has_url or has_secret

    @property
    def supabase_issuer(self) -> str | None:
        if not self.supabase_url:
            return None
        return f"{self.supabase_url}/auth/v1"

    @property
    def supabase_jwks_url(self) -> str | None:
        if not self.supabase_url:
            return None
        return f"{self.supabase_url}/auth/v1/.well-known/jwks.json"

    def resolved_llm_chain(self) -> list[tuple[str, str]]:
        """Return the ordered deduplicated ``(provider, model)`` fallback chain.

        Preserves backward compatibility: when ``LLM_PRIMARY_PROVIDER`` is unset,
        defaults to ``("groq", self.groq_model)``.
        """
        supported = {"cloudflare", "gemini", "groq"}
        entries: list[tuple[str, str]] = []

        primary_provider = (self.llm_primary_provider or "groq").strip().lower()
        if primary_provider not in supported:
            raise ValueError(f"Unsupported LLM_PRIMARY_PROVIDER: {primary_provider}")
        if primary_provider == "cloudflare":
            default_primary_model = "@cf/daily-co/phonellm-mini-alpha-2"
        elif primary_provider == "groq":
            default_primary_model = self.groq_model
        else:
            default_primary_model = "gemini-3.5-flash-lite"
        primary_model = (self.llm_primary_model or default_primary_model).strip()
        if not primary_model:
            raise ValueError("LLM_PRIMARY_MODEL must not be empty.")
        entries.append((primary_provider, primary_model))

        if self.llm_fallback_enabled:
            for idx, (raw_p, raw_m) in enumerate(
                (
                    (self.llm_fallback_1_provider, self.llm_fallback_1_model),
                    (self.llm_fallback_2_provider, self.llm_fallback_2_model),
                ),
                start=1,
            ):
                if not raw_p and not raw_m:
                    continue
                if not raw_p or not raw_m:
                    raise ValueError(
                        f"Both LLM_FALLBACK_{idx}_PROVIDER and LLM_FALLBACK_{idx}_MODEL must be set."
                    )
                prov = raw_p.strip().lower()
                if prov not in supported:
                    raise ValueError(f"Unsupported LLM_FALLBACK_{idx}_PROVIDER: {prov}")
                mod = raw_m.strip()
                if not mod:
                    raise ValueError(f"LLM_FALLBACK_{idx}_MODEL must not be empty.")
                pair = (prov, mod)
                if pair not in entries:
                    entries.append(pair)
        return entries

    def _has_provider_key(self, provider: str) -> bool:
        if provider == "cloudflare":
            return self.is_cloudflare_configured
        if provider == "gemini":
            return bool(self.gemini_api_key and self.gemini_api_key.get_secret_value().strip())
        if provider == "groq":
            return bool(self.groq_api_key and self.groq_api_key.get_secret_value().strip())
        return False

    @field_validator("stt_primary_provider", "stt_fallback_provider", mode="before")
    @classmethod
    def _normalize_stt_provider(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("embedding_provider", "cloudflare_embedding_pooling", mode="before")
    @classmethod
    def _normalize_embedding_settings(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("gemini_stt_mode", mode="before")
    @classmethod
    def _normalize_gemini_stt_mode(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().upper()
        return value

    @field_validator("deepgram_tts_speed", mode="before")
    @classmethod
    def _empty_speed_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    def validate_provider_credentials(self) -> None:
        """Raise ValueError naming any missing required provider credentials."""
        missing: list[str] = []
        if not self.deepgram_api_key or not self.deepgram_api_key.get_secret_value().strip():
            missing.append("DEEPGRAM_API_KEY")
        if (
            self.stt_primary_provider == "gemini"
            and not self.stt_fallback_enabled
            and not self.is_gemini_configured
        ):
            missing.append("GEMINI_API_KEY")
        chain = self.resolved_llm_chain()
        configured_llm = [p for p, _ in chain if self._has_provider_key(p)]
        if not configured_llm:
            needed_keys: set[str] = set()
            for p, _ in chain:
                if p == "cloudflare":
                    needed_keys.add("CLOUDFLARE_ACCOUNT_ID+CLOUDFLARE_API_TOKEN")
                else:
                    needed_keys.add(f"{p.upper()}_API_KEY")
            missing.append(" or ".join(sorted(needed_keys)))
        if missing:
            raise ValueError(
                f"Missing required provider credentials: {', '.join(missing)}"
            )

    def validate_production_config(self) -> list[str]:
        """Return security/config violations when running in ``APP_ENV=production``."""
        if self.app_env != "production":
            return []
        issues: list[str] = []
        for origin in self.cors_origins:
            parsed = urlsplit(origin)
            if parsed.scheme != "https":
                issues.append(f"FRONTEND_URL origin must use https:// in production: {origin}")
        if self.enable_demo_seed:
            issues.append("ENABLE_DEMO_SEED must be false in production.")
        if self.enable_smart_turn:
            issues.append("ENABLE_SMART_TURN must be false for the 512 MiB target deployment.")
        if self.migration_database_url is not None:
            issues.append("MIGRATION_DATABASE_URL must not be present in the production runtime.")
        if self.supabase_url and not self.supabase_url.lower().startswith("https://"):
            issues.append("SUPABASE_URL must use https:// in production.")
        return issues

    @property
    def effective_daily_voice_limit(self) -> int:
        if self.daily_voice_sessions_per_user > 0:
            return self.daily_voice_sessions_per_user
        return 20 if self.public_demo_mode else 0


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
