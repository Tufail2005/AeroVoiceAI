"""Alembic async migration environment scoped to AeroVoiceAI-owned tables only."""

import asyncio
import os
from logging.config import fileConfig

from alembic import context
from sqlalchemy import pool
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import create_async_engine

from app.config import get_settings
from app.db.base import Base
from app.db import models  # noqa: F401 - register ORM metadata
from app.db.migration_guard import is_test_migration_mode, resolve_test_mode_migration_url
from app.db.session import normalize_asyncpg_url

config = context.config
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata

_OWNED_TABLES = frozenset({"organizations", "agents"})


def _get_migration_url() -> tuple[str, dict[str, object]]:
    if is_test_migration_mode():
        # In isolated test mode, fail closed strictly from explicit env vars and never load .env.
        return normalize_asyncpg_url(resolve_test_mode_migration_url())
    raw = os.getenv("MIGRATION_DATABASE_URL", "").strip()
    if not raw:
        settings = get_settings()
        if settings.migration_database_url is not None:
            raw = settings.migration_database_url.get_secret_value().strip()
    if not raw:
        raise RuntimeError(
            "MIGRATION_DATABASE_URL must be set to run Alembic migrations."
        )
    return normalize_asyncpg_url(raw)


def _include_object(
    obj: object,
    name: str | None,
    type_: str,
    reflected: bool,
    compare_to: object,
) -> bool:
    # Restrict autogenerate/reflection strictly to AeroVoiceAI-owned tables in public.
    if type_ == "table":
        schema = getattr(obj, "schema", None)
        if schema not in (None, "public"):
            return False
        if name is not None and name not in _OWNED_TABLES:
            return False
    return True


def run_migrations_offline() -> None:
    """Emit SQL without connecting to a database."""
    url, _ = _get_migration_url()
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        include_object=_include_object,
        compare_type=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection: Connection) -> None:
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        include_object=_include_object,
        compare_type=True,
    )
    with context.begin_transaction():
        context.run_migrations()


async def run_async_migrations() -> None:
    url, connect_args = _get_migration_url()
    connectable = create_async_engine(
        url,
        poolclass=pool.NullPool,
        connect_args=connect_args,
    )
    try:
        async with connectable.connect() as connection:
            await connection.run_sync(do_run_migrations)
    finally:
        await connectable.dispose()


def run_migrations_online() -> None:
    asyncio.run(run_async_migrations())


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
