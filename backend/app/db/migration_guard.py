"""Fail-closed destination validation for isolated/disposable Alembic test migrations."""

from __future__ import annotations

import ipaddress
import os
import socket
from dataclasses import dataclass

from sqlalchemy.engine import URL, make_url

TEST_MODE_ENV = "AEROVOICE_MIGRATION_TEST_MODE"
EXPECTED_DB_ENV = "AEROVOICE_TEST_DB_NAME"
EXPECTED_PORT_ENV = "AEROVOICE_TEST_DB_PORT"
EXPECTED_HOST_ENV = "AEROVOICE_TEST_DB_HOST"

_ALLOWED_PG_SCHEMES = frozenset({"postgresql", "postgresql+asyncpg", "postgresql+psycopg", "postgres"})


class MigrationGuardError(RuntimeError):
    """Raised when a test migration destination fails safety checks.

    Error messages must never contain usernames, passwords, or raw query strings.
    """


@dataclass(frozen=True)
class ValidatedMigrationTarget:
    drivername: str
    host: str
    port: int
    database: str


def is_test_migration_mode(env: dict[str, str] | os._Environ[str] | None = None) -> bool:
    source = os.environ if env is None else env
    return source.get(TEST_MODE_ENV, "").strip() == "1"


def _sanitize_target(parsed: URL) -> str:
    return (
        f"scheme={parsed.drivername!r} "
        f"host={parsed.host!r} "
        f"port={parsed.port!r} "
        f"database={parsed.database!r}"
    )


def _ensure_loopback_host(host: str, port: int, *, label: str) -> None:
    """Require ``host`` to be an explicit loopback IP or resolve strictly to loopback IPs."""
    stripped = host.strip().lower().strip("[]")
    if not stripped:
        raise MigrationGuardError(f"Rejected migration target with empty host ({label}).")

    # Direct IP literal check first.
    try:
        ip = ipaddress.ip_address(stripped)
    except ValueError:
        ip = None

    if ip is not None:
        if not ip.is_loopback:
            raise MigrationGuardError(f"Rejected non-loopback IP migration target ({label}).")
        return

    # Only allow the exact canonical hostname "localhost"; reject arbitrary DNS names
    # (prevents localhost.evil.com, nip.io, or remote hosts masquerading as local).
    if stripped != "localhost":
        raise MigrationGuardError(f"Rejected non-local hostname migration target ({label}).")

    try:
        infos = socket.getaddrinfo(stripped, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise MigrationGuardError(
            f"Unable to verify loopback resolution for migration target ({label})."
        ) from exc

    if not infos:
        raise MigrationGuardError(f"No resolved addresses for migration target ({label}).")

    for info in infos:
        addr = info[4][0]
        try:
            resolved_ip = ipaddress.ip_address(addr.split("%", 1)[0])
        except ValueError as exc:
            raise MigrationGuardError(
                f"Invalid resolved address for migration target ({label})."
            ) from exc
        if not resolved_ip.is_loopback:
            raise MigrationGuardError(
                f"Rejected hostname resolving to non-loopback address ({label})."
            )


def validate_disposable_migration_url(
    raw_url: str,
    *,
    expected_database: str | None = None,
    expected_port: int | None = None,
    expected_host: str | None = None,
) -> ValidatedMigrationTarget:
    """Validate that ``raw_url`` targets only the intended disposable local PostgreSQL DB."""
    value = (raw_url or "").strip()
    if not value:
        raise MigrationGuardError(
            "MIGRATION_DATABASE_URL is required and cannot be empty in isolated test mode."
        )

    try:
        parsed = make_url(value)
    except Exception as exc:
        raise MigrationGuardError(
            "MIGRATION_DATABASE_URL could not be parsed as a valid SQLAlchemy URL."
        ) from exc

    label = _sanitize_target(parsed)

    if parsed.drivername.lower() not in _ALLOWED_PG_SCHEMES:
        raise MigrationGuardError(f"Unsupported database scheme for test migration ({label}).")

    host = parsed.host or ""
    port = parsed.port
    database = (parsed.database or "").strip()

    if not host:
        raise MigrationGuardError(f"Migration target is missing a host ({label}).")
    if port is None or not (1 <= port <= 65535):
        raise MigrationGuardError(f"Migration target must specify an explicit valid port ({label}).")
    if not database:
        raise MigrationGuardError(f"Migration target is missing a database name ({label}).")

    _ensure_loopback_host(host, port, label=label)

    if expected_host is not None:
        exp_host = expected_host.strip().lower().strip("[]")
        actual_host = host.strip().lower().strip("[]")
        if actual_host != exp_host:
            raise MigrationGuardError(
                f"Migration host mismatch: expected {exp_host!r} ({label})."
            )

    if expected_port is None:
        raise MigrationGuardError(
            f"Expected disposable port ({EXPECTED_PORT_ENV}) is required in isolated test mode ({label})."
        )
    if port != expected_port:
        raise MigrationGuardError(
            f"Migration port mismatch: expected {expected_port} ({label})."
        )

    if expected_database is None or not expected_database.strip():
        raise MigrationGuardError(
            f"Expected disposable database name ({EXPECTED_DB_ENV}) is required in isolated test mode ({label})."
        )
    if database != expected_database.strip():
        raise MigrationGuardError(
            f"Migration database mismatch: expected {expected_database.strip()!r} ({label})."
        )

    return ValidatedMigrationTarget(
        drivername=parsed.drivername.lower(),
        host=host,
        port=port,
        database=database,
    )


def resolve_test_mode_migration_url(
    env: dict[str, str] | os._Environ[str] | None = None,
) -> str:
    """Resolve and validate ``MIGRATION_DATABASE_URL`` strictly from ``env`` (never ``.env``)."""
    source = os.environ if env is None else env
    raw = source.get("MIGRATION_DATABASE_URL", "").strip()
    if not raw:
        raise MigrationGuardError(
            "MIGRATION_DATABASE_URL must be explicitly set in isolated test mode; "
            "fallback to DATABASE_URL or backend/.env is forbidden."
        )

    raw_port = source.get(EXPECTED_PORT_ENV, "").strip()
    expected_port: int | None = None
    if raw_port:
        try:
            expected_port = int(raw_port)
        except ValueError as exc:
            raise MigrationGuardError(
                f"{EXPECTED_PORT_ENV} must be a valid integer port."
            ) from exc

    expected_db = source.get(EXPECTED_DB_ENV, "").strip() or None
    expected_host = source.get(EXPECTED_HOST_ENV, "").strip() or None

    validate_disposable_migration_url(
        raw,
        expected_database=expected_db,
        expected_port=expected_port,
        expected_host=expected_host,
    )
    return raw
