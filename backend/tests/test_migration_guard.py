"""Regression tests for M7.4.2.2 fail-closed migration test isolation guard."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from app.db.migration_guard import (
    EXPECTED_DB_ENV,
    EXPECTED_HOST_ENV,
    EXPECTED_PORT_ENV,
    TEST_MODE_ENV,
    MigrationGuardError,
    resolve_test_mode_migration_url,
    validate_disposable_migration_url,
)

BACKEND_DIR = Path(__file__).resolve().parent.parent


def _base_test_env(**overrides: str) -> dict[str, str]:
    env = {
        TEST_MODE_ENV: "1",
        EXPECTED_HOST_ENV: "127.0.0.1",
        EXPECTED_PORT_ENV: "55432",
        EXPECTED_DB_ENV: "aerovoice_test_abc123",
    }
    env.update(overrides)
    return env


def test_1_missing_migration_url_aborts() -> None:
    env = _base_test_env()
    with pytest.raises(MigrationGuardError, match="MIGRATION_DATABASE_URL"):
        resolve_test_mode_migration_url(env)


def test_2_only_database_url_cannot_trigger_migration() -> None:
    env = _base_test_env(
        DATABASE_URL="postgresql+asyncpg://postgres:s3cr3t@127.0.0.1:55432/aerovoice_test_abc123"
    )
    with pytest.raises(MigrationGuardError, match="MIGRATION_DATABASE_URL") as exc:
        resolve_test_mode_migration_url(env)
    assert "s3cr3t" not in str(exc.value)


@pytest.mark.parametrize(
    "remote_url",
    [
        "postgresql+asyncpg://admin:pw_secret@db.example.supabase.co:5432/postgres",
        "postgresql+asyncpg://admin:pw_secret@localhost.evil.example:55432/aerovoice_test_abc123",
        "postgresql+asyncpg://admin:pw_secret@127.0.0.1.nip.io:55432/aerovoice_test_abc123",
        "postgresql+asyncpg://admin:pw_secret@10.0.0.5:55432/aerovoice_test_abc123",
        "postgresql+asyncpg://admin:pw_secret@aws-0-ap-south-1.pooler.supabase.com:6543/postgres",
    ],
)
def test_3_remote_and_spoofed_urls_are_rejected(remote_url: str) -> None:
    with pytest.raises(MigrationGuardError) as exc:
        validate_disposable_migration_url(
            remote_url,
            expected_host="127.0.0.1",
            expected_port=55432,
            expected_database="aerovoice_test_abc123",
        )
    assert "pw_secret" not in str(exc.value)


def test_4_inherited_production_url_rejected() -> None:
    prod_url = "postgresql+asyncpg://postgres.proj:top_secret_pw@aws-0-ap-south-1.pooler.supabase.com:5432/postgres"
    env = _base_test_env(MIGRATION_DATABASE_URL=prod_url)
    with pytest.raises(MigrationGuardError) as exc:
        resolve_test_mode_migration_url(env)
    assert "top_secret_pw" not in str(exc.value)


def test_5_valid_disposable_local_target_succeeds() -> None:
    valid_url = "postgresql+asyncpg://postgres:local_pw@127.0.0.1:55432/aerovoice_test_abc123"
    env = _base_test_env(MIGRATION_DATABASE_URL=valid_url)
    assert resolve_test_mode_migration_url(env) == valid_url
    target = validate_disposable_migration_url(
        valid_url,
        expected_host="127.0.0.1",
        expected_port=55432,
        expected_database="aerovoice_test_abc123",
    )
    assert target.host == "127.0.0.1"
    assert target.port == 55432
    assert target.database == "aerovoice_test_abc123"


def test_6_accidental_local_target_mismatch_rejected() -> None:
    # Wrong database name on loopback
    with pytest.raises(MigrationGuardError, match="database mismatch"):
        validate_disposable_migration_url(
            "postgresql+asyncpg://postgres:local_pw@127.0.0.1:55432/other_local_db",
            expected_host="127.0.0.1",
            expected_port=55432,
            expected_database="aerovoice_test_abc123",
        )
    # Wrong port on loopback
    with pytest.raises(MigrationGuardError, match="port mismatch"):
        validate_disposable_migration_url(
            "postgresql+asyncpg://postgres:local_pw@127.0.0.1:5432/aerovoice_test_abc123",
            expected_host="127.0.0.1",
            expected_port=55432,
            expected_database="aerovoice_test_abc123",
        )
    # Missing explicit port
    with pytest.raises(MigrationGuardError, match="explicit valid port"):
        validate_disposable_migration_url(
            "postgresql+asyncpg://postgres:local_pw@127.0.0.1/aerovoice_test_abc123",
            expected_host="127.0.0.1",
            expected_port=55432,
            expected_database="aerovoice_test_abc123",
        )


def test_7_credentials_never_appear_in_failure_output() -> None:
    secret_user = "ultra_secret_user_99"
    secret_pw = "ultra_secret_pass_99"
    bad_url = f"postgresql+asyncpg://{secret_user}:{secret_pw}@evil.example.com:5432/prod_db?sslmode=require"
    with pytest.raises(MigrationGuardError) as exc:
        validate_disposable_migration_url(
            bad_url,
            expected_host="127.0.0.1",
            expected_port=55432,
            expected_database="aerovoice_test_abc123",
        )
    msg = str(exc.value)
    assert secret_user not in msg
    assert secret_pw not in msg
    assert "sslmode" not in msg


def test_8_alembic_subprocess_cannot_load_dotenv_in_isolated_mode() -> None:
    # Run Alembic in a clean subprocess with AEROVOICE_MIGRATION_TEST_MODE=1 and no
    # MIGRATION_DATABASE_URL. Even if backend/.env exists on disk, Alembic must fail
    # closed without reading it or connecting to any database.
    safe_env = {
        k: v
        for k, v in os.environ.items()
        if k in ("PATH", "PATHEXT", "SYSTEMROOT", "WINDIR", "COMSPEC", "TEMP", "TMP", "HOME", "USERPROFILE")
    }
    safe_env[TEST_MODE_ENV] = "1"
    safe_env[EXPECTED_HOST_ENV] = "127.0.0.1"
    safe_env[EXPECTED_PORT_ENV] = "55432"
    safe_env[EXPECTED_DB_ENV] = "aerovoice_test_isolated"
    safe_env["DATABASE_URL"] = "postgresql+asyncpg://postgres:fake_pw@127.0.0.1:55432/aerovoice_test_isolated"

    proc = subprocess.run(
        [sys.executable, "-m", "alembic", "current"],
        cwd=str(BACKEND_DIR),
        env=safe_env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode != 0
    combined = proc.stdout + proc.stderr
    assert "MIGRATION_DATABASE_URL" in combined
    assert "fake_pw" not in combined
