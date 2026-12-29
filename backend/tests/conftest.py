"""Pytest offline isolation guardrails.

Ensures ordinary test runs never read ``backend/.env``, never silently fall back
to a configured Supabase ``DATABASE_URL``, and never inherit real provider
credentials from the shell environment.

Opt-in external tests require explicit flags:
- ``RUN_LIVE_SUPABASE_TESTS=1`` and ``-m live`` for live Supabase/AI tests.
- ``TEST_POSTGRES_URL`` or ``RLS_TEST_DATABASE_URL`` and ``-m postgres`` for
  disposable local PostgreSQL integration tests.
"""

import os

import pytest

from app.config import Settings, get_settings

_SENSITIVE_ENV_VARS = (
    "DATABASE_URL",
    "MIGRATION_DATABASE_URL",
    "SUPABASE_URL",
    "SUPABASE_SECRET_KEY",
    "SUPABASE_JWT_SECRET",
    "SUPABASE_PUBLISHABLE_KEY",
    "DEEPGRAM_API_KEY",
    "GROQ_API_KEY",
    "GEMINI_API_KEY",
    "CLOUDFLARE_API_TOKEN",
    "CLOUDFLARE_ACCOUNT_ID",
)

_ALLOW_LIVE = os.getenv("RUN_LIVE_SUPABASE_TESTS") == "1"

if not _ALLOW_LIVE:
    # Prevent pydantic-settings from reading backend/.env during offline tests.
    Settings.model_config["env_file"] = None
    for _var in _SENSITIVE_ENV_VARS:
        os.environ.pop(_var, None)
    get_settings.cache_clear()


@pytest.fixture(autouse=True)
def _reset_settings_cache() -> None:
    """Keep cached Settings isolated between tests."""
    get_settings.cache_clear()
