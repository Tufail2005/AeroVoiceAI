"""Dedicated isolated disposable PostgreSQL test runner for AeroVoiceAI.

Creates a fresh local ``pgvector/pgvector:pg16`` Docker container with a unique
database name, ephemeral localhost port, and random local-only credentials.
Runs Alembic migrations (upgrade/downgrade/upgrade) under ``AEROVOICE_MIGRATION_TEST_MODE=1``
with a sanitized subprocess environment so real ``backend/.env`` or inherited
remote credentials can never be loaded.
"""

from __future__ import annotations

import os
import secrets
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROVISION_SQL = BACKEND_DIR / "scripts" / "provision_runtime_role.sql"
PG_IMAGE = "pgvector/pgvector:pg16"

# Explicit allowlist of harmless OS variables forwarded to child processes.
_SAFE_ENV_KEYS = (
    "PATH",
    "PATHEXT",
    "SYSTEMROOT",
    "WINDIR",
    "COMSPEC",
    "TEMP",
    "TMP",
    "TMPDIR",
    "HOME",
    "USERPROFILE",
    "HOMEDRIVE",
    "HOMEPATH",
    "LOCALAPPDATA",
    "APPDATA",
    "VIRTUAL_ENV",
    "UV_CACHE_DIR",
    "PYTHONUTF8",
    "PYTHONIOENCODING",
)


def _find_free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _sanitized_base_env() -> dict[str, str]:
    env: dict[str, str] = {}
    for key in _SAFE_ENV_KEYS:
        val = os.environ.get(key)
        if val is not None:
            env[key] = val
    env["PYTHONUTF8"] = "1"
    env["APP_ENV"] = "test"
    return env


def _run(cmd: list[str], *, env: dict[str, str] | None = None, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=str(BACKEND_DIR),
        env=env,
        text=True,
        capture_output=False,
        check=check,
    )


def _wait_for_pg(container_name: str, db_name: str, timeout_s: float = 30.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        # Check over TCP (127.0.0.1) so we do not mistake the initdb bootstrap server for ready.
        res = subprocess.run(
            [
                "docker",
                "exec",
                container_name,
                "psql",
                "-h",
                "127.0.0.1",
                "-U",
                "postgres",
                "-d",
                db_name,
                "-c",
                "SELECT 1;",
            ],
            capture_output=True,
            text=True,
        )
        if res.returncode == 0:
            return
        time.sleep(0.5)
    raise RuntimeError(f"Disposable PostgreSQL container {container_name} did not become ready in {timeout_s}s.")


def main(argv: list[str] | None = None) -> int:
    if shutil.which("docker") is None:
        print("ERROR: docker CLI not found on PATH.", file=sys.stderr)
        return 2

    run_id = secrets.token_hex(6)
    db_name = f"aerovoice_test_{run_id}"
    container_name = f"aerovoice-pg-test-{run_id}"
    port = _find_free_loopback_port()
    admin_password = secrets.token_urlsafe(18)
    runtime_password = secrets.token_urlsafe(18)

    migration_url = f"postgresql+asyncpg://postgres:{admin_password}@127.0.0.1:{port}/{db_name}"
    runtime_url = f"postgresql+asyncpg://aerovoice_runtime:{runtime_password}@127.0.0.1:{port}/{db_name}"

    pytest_args = argv if argv is not None else sys.argv[1:]
    if not pytest_args:
        pytest_args = [
            "-o",
            "addopts=",
            "tests/test_rls_postgres.py",
            "tests/test_milestone_7_4_2_1.py",
            "tests/test_m7422_postgres_matrix.py",
            "-v",
        ]

    base_env = _sanitized_base_env()
    test_env = dict(base_env)
    test_env.update(
        {
            "AEROVOICE_MIGRATION_TEST_MODE": "1",
            "AEROVOICE_TEST_DB_HOST": "127.0.0.1",
            "AEROVOICE_TEST_DB_PORT": str(port),
            "AEROVOICE_TEST_DB_NAME": db_name,
            "MIGRATION_DATABASE_URL": migration_url,
            "TEST_POSTGRES_URL": migration_url,
            "RLS_TEST_DATABASE_URL": runtime_url,
            "M7421_TEST_DATABASE_URL": migration_url,
            "M7422_TEST_ADMIN_URL": migration_url,
            "M7422_TEST_RUNTIME_URL": runtime_url,
        }
    )

    print(f"[disposable-pg] Starting {container_name} ({PG_IMAGE}) on 127.0.0.1:{port}/{db_name}")
    try:
        _run(
            [
                "docker",
                "run",
                "-d",
                "--rm",
                "--name",
                container_name,
                "-e",
                f"POSTGRES_PASSWORD={admin_password}",
                "-e",
                f"POSTGRES_DB={db_name}",
                "-p",
                f"127.0.0.1:{port}:5432",
                PG_IMAGE,
            ],
            env=base_env,
        )
        _wait_for_pg(container_name, db_name)

        print("[disposable-pg] Enabling pgvector extension...")
        _run(
            [
                "docker",
                "exec",
                container_name,
                "psql",
                "-v",
                "ON_ERROR_STOP=1",
                "-U",
                "postgres",
                "-d",
                db_name,
                "-c",
                "CREATE EXTENSION IF NOT EXISTS vector;",
            ],
            env=base_env,
        )

        print("[disposable-pg] Running Alembic upgrade head (0001 -> 0005)...")
        _run([sys.executable, "-m", "alembic", "upgrade", "head"], env=test_env)

        print("[disposable-pg] Verifying Alembic downgrade 0004_session_history...")
        _run([sys.executable, "-m", "alembic", "downgrade", "0004_session_history"], env=test_env)

        print("[disposable-pg] Re-running Alembic upgrade head (0004 -> 0005)...")
        _run([sys.executable, "-m", "alembic", "upgrade", "head"], env=test_env)

        print("[disposable-pg] Provisioning least-privileged aerovoice_runtime role...")
        sql_text = PROVISION_SQL.read_text(encoding="utf-8")
        res = subprocess.run(
            [
                "docker",
                "exec",
                "-i",
                container_name,
                "psql",
                "-v",
                "ON_ERROR_STOP=1",
                "-U",
                "postgres",
                "-d",
                db_name,
            ],
            input=sql_text,
            text=True,
            check=True,
        )
        _ = res
        _run(
            [
                "docker",
                "exec",
                container_name,
                "psql",
                "-v",
                "ON_ERROR_STOP=1",
                "-U",
                "postgres",
                "-d",
                db_name,
                "-c",
                f"ALTER ROLE aerovoice_runtime WITH PASSWORD '{runtime_password}';",
            ],
            env=base_env,
        )

        print(f"[disposable-pg] Running pytest: {' '.join(pytest_args)}")
        proc = _run([sys.executable, "-m", "pytest", *pytest_args], env=test_env, check=False)
        return proc.returncode
    finally:
        print(f"[disposable-pg] Removing container {container_name}...")
        subprocess.run(
            ["docker", "rm", "-f", container_name],
            capture_output=True,
            text=True,
            check=False,
        )


if __name__ == "__main__":
    raise SystemExit(main())
