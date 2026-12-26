"""Async SQLAlchemy engine, bounded pool, and transaction-local tenant identity."""

import asyncio
import json
import logging
import uuid
from typing import Any
from urllib.parse import parse_qsl, quote, unquote, urlencode, urlsplit, urlunsplit

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import NullPool

from app.config import Settings

logger = logging.getLogger(__name__)

_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


def normalize_asyncpg_url(raw_url: str) -> tuple[str, dict[str, Any]]:
    """Normalize a PostgreSQL URL for SQLAlchemy + asyncpg without leaking credentials.

    Translates ``sslmode`` into asyncpg's ``ssl`` connect arg and disables
    prepared-statement caching (``statement_cache_size=0``) so connections work
    safely through Supabase Supavisor transaction pooling as well as direct/session modes.
    """
    value = raw_url.strip()
    if not value:
        raise ValueError("Database URL is empty.")

    parsed = urlsplit(value)
    scheme = parsed.scheme.lower()
    if scheme in ("postgres", "postgresql"):
        async_scheme = "postgresql+asyncpg"
    elif scheme == "postgresql+asyncpg":
        async_scheme = scheme
    else:
        raise ValueError("Database URL must use the postgresql:// scheme.")

    if not parsed.hostname:
        raise ValueError("Database URL must include a valid hostname.")

    query_pairs = parse_qsl(parsed.query, keep_blank_values=True)
    filtered_pairs: list[tuple[str, str]] = []
    sslmode: str | None = None
    for k, v in query_pairs:
        if k.lower() == "sslmode":
            sslmode = v.strip().lower()
        else:
            filtered_pairs.append((k, v))

    connect_args: dict[str, Any] = {
        "statement_cache_size": 0,
        "prepared_statement_cache_size": 0,
    }
    if sslmode == "disable":
        connect_args["ssl"] = False
    elif sslmode in ("require", "verify-ca", "verify-full", "prefer"):
        connect_args["ssl"] = "require"
    elif parsed.hostname.lower() not in _LOCAL_HOSTS:
        connect_args["ssl"] = "require"

    # Re-encode userinfo so special chars (e.g. '@') don't break SQLAlchemy make_url().
    host = f"[{parsed.hostname}]" if ":" in parsed.hostname else parsed.hostname
    netloc = f"{host}:{parsed.port}" if parsed.port is not None else host
    if parsed.username is not None:
        user_enc = quote(unquote(parsed.username), safe="")
        if parsed.password is not None:
            pass_enc = quote(unquote(parsed.password), safe="")
            netloc = f"{user_enc}:{pass_enc}@{netloc}"
        else:
            netloc = f"{user_enc}@{netloc}"

    normalized = urlunsplit(
        (async_scheme, netloc, parsed.path, urlencode(filtered_pairs), "")
    )
    return normalized, connect_args


class DatabaseManager:
    """Owns a single bounded async SQLAlchemy engine for the FastAPI process."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._engine: AsyncEngine | None = None
        self._session_factory: async_sessionmaker[AsyncSession] | None = None
        self._configured = bool(
            settings.database_url and settings.database_url.get_secret_value().strip()
        )
        if self._configured:
            raw_url = settings.database_url.get_secret_value()  # type: ignore[union-attr]
            url, connect_args = normalize_asyncpg_url(raw_url)
            connect_args["timeout"] = settings.db_connect_timeout
            self._engine = create_async_engine(
                url,
                pool_size=settings.db_pool_size,
                max_overflow=settings.db_max_overflow,
                pool_timeout=settings.db_pool_timeout,
                pool_pre_ping=True,
                connect_args=connect_args,
            )
            self._session_factory = async_sessionmaker(
                self._engine,
                expire_on_commit=False,
                class_=AsyncSession,
            )

    @property
    def is_configured(self) -> bool:
        return self._configured

    @property
    def engine(self) -> AsyncEngine | None:
        return self._engine

    def session_factory(self) -> async_sessionmaker[AsyncSession]:
        if self._session_factory is None:
            raise RuntimeError("Database is not configured.")
        return self._session_factory

    def pool_status(self) -> dict[str, int] | None:
        if self._engine is None:
            return None
        pool = self._engine.sync_engine.pool
        if isinstance(pool, NullPool):
            return {"checkedout": 0, "size": 0}
        return {
            "size": pool.size(),
            "checkedout": pool.checkedout(),
            "checkedin": pool.checkedin(),
            "overflow": pool.overflow(),
        }

    async def check_ready(self, timeout_seconds: float | None = None) -> bool:
        """Run a bounded ``SELECT 1`` check without exposing internal errors.

        Defaults to ``settings.db_connect_timeout`` so cold TLS + pooler handshakes
        do not fail prematurely at a hardcoded 3s ceiling.
        """
        if self._engine is None:
            return False
        timeout = (
            self._settings.db_connect_timeout
            if timeout_seconds is None
            else timeout_seconds
        )
        try:
            async with asyncio.timeout(timeout):
                async with self._engine.connect() as conn:
                    await conn.execute(text("SELECT 1"))
            return True
        except Exception as exc:
            logger.warning(
                "db_readiness_check_failed",
                extra={"exception_type": type(exc).__name__},
            )
            return False

    async def dispose(self) -> None:
        if self._engine is not None:
            await self._engine.dispose()
            logger.info("db_engine_disposed")


async def set_transaction_identity(session: AsyncSession, user_id: uuid.UUID) -> None:
    """Bind the verified user UUID to the current PostgreSQL transaction only.

    Uses ``set_config(..., true)`` so the setting is automatically cleared on
    commit or rollback and can never leak across pooled connections.
    """
    uid = str(user_id)
    claims = json.dumps({"sub": uid, "role": "authenticated"}, separators=(",", ":"))
    await session.execute(
        text(
            "SELECT set_config('app.current_user_id', :uid, true), "
            "set_config('request.jwt.claims', :claims, true)"
        ),
        {"uid": uid, "claims": claims},
    )


async def set_transaction_identity_and_agent(
    session: AsyncSession,
    user_id: uuid.UUID,
    agent_id: uuid.UUID,
) -> None:
    """Bind verified user and agent UUIDs in a single SQL round-trip."""
    uid = str(user_id)
    claims = json.dumps({"sub": uid, "role": "authenticated"}, separators=(",", ":"))
    await session.execute(
        text(
            "SELECT set_config('app.current_user_id', :uid, true), "
            "set_config('request.jwt.claims', :claims, true), "
            "set_config('app.current_agent_id', :aid, true)"
        ),
        {"uid": uid, "claims": claims, "aid": str(agent_id)},
    )


async def set_transaction_agent_scope(session: AsyncSession, agent_id: uuid.UUID) -> None:
    """Optionally bind a verified agent UUID to the current PostgreSQL transaction.

    Adds defense-in-depth for retrieval queries alongside explicit WHERE filtering.
    Automatically cleared on commit or rollback because ``is_local=true``.
    """
    await session.execute(
        text("SELECT set_config('app.current_agent_id', :aid, true)"),
        {"aid": str(agent_id)},
    )
