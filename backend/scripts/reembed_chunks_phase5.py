"""Re-embed ready document_chunks using Cloudflare Workers AI while preserving RLS.

Uses ``Settings()`` for database and Cloudflare credentials (never logs secrets).
Updates ``document_chunks.embedding`` and ``embedding_model`` strictly inside
transactions scoped via ``set_transaction_identity`` so RLS remains enforced.

Usage:
    cd backend
    uv run python scripts/reembed_chunks_phase5.py --dry-run
    uv run python scripts/reembed_chunks_phase5.py
"""

from __future__ import annotations

import argparse
import asyncio
import time
import uuid
from dataclasses import dataclass

from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from app.config import Settings
from app.db.session import DatabaseManager, normalize_asyncpg_url, set_transaction_identity
from app.rag.embeddings import CloudflareEmbeddingClient


@dataclass(frozen=True)
class TenantScope:
    owner_id: uuid.UUID
    organization_id: uuid.UUID
    agent_id: uuid.UUID


@dataclass(frozen=True)
class ChunkToEmbed:
    chunk_id: uuid.UUID
    document_title: str
    content: str
    current_model: str | None


def _format_pgvector(vec: list[float]) -> str:
    return "[" + ",".join(f"{v:.8f}" for v in vec) + "]"


async def _discover_scopes(
    settings: Settings,
    *,
    user_id_override: uuid.UUID | None,
) -> list[TenantScope]:
    """Discover distinct (owner_id, organization_id, agent_id) scopes with ready chunks."""
    if user_id_override is not None:
        db = DatabaseManager(settings)
        try:
            factory = db.session_factory()
            async with factory() as session:
                async with session.begin():
                    await set_transaction_identity(session, user_id_override)
                    res = await session.execute(
                        text(
                            """
                            SELECT DISTINCT d.organization_id, d.agent_id
                            FROM public.documents d
                            INNER JOIN public.document_chunks c ON c.document_id = d.id
                            WHERE d.status = 'ready'
                            ORDER BY d.organization_id, d.agent_id
                            """
                        )
                    )
                    return [
                        TenantScope(
                            owner_id=user_id_override,
                            organization_id=uuid.UUID(str(r["organization_id"])),
                            agent_id=uuid.UUID(str(r["agent_id"])),
                        )
                        for r in res.mappings().all()
                    ]
        finally:
            await db.dispose()

    if settings.migration_database_url is None:
        raise RuntimeError(
            "MIGRATION_DATABASE_URL is not set; pass --user-id <uuid> to scope under RLS."
        )
    url, connect_args = normalize_asyncpg_url(settings.migration_database_url.get_secret_value())
    engine = create_async_engine(url, connect_args=connect_args)
    try:
        async with engine.connect() as conn:
            res = await conn.execute(
                text(
                    """
                    SELECT DISTINCT o.owner_id, d.organization_id, d.agent_id
                    FROM public.documents d
                    INNER JOIN public.organizations o ON o.id = d.organization_id
                    INNER JOIN public.document_chunks c ON c.document_id = d.id
                    WHERE d.status = 'ready'
                    ORDER BY o.owner_id, d.organization_id, d.agent_id
                    """
                )
            )
            return [
                TenantScope(
                    owner_id=uuid.UUID(str(r["owner_id"])),
                    organization_id=uuid.UUID(str(r["organization_id"])),
                    agent_id=uuid.UUID(str(r["agent_id"])),
                )
                for r in res.mappings().all()
            ]
    finally:
        await engine.dispose()


async def _fetch_scope_chunks(db: DatabaseManager, scope: TenantScope) -> list[ChunkToEmbed]:
    factory = db.session_factory()
    async with factory() as session:
        async with session.begin():
            await set_transaction_identity(session, scope.owner_id)
            res = await session.execute(
                text(
                    """
                    SELECT
                        c.id AS chunk_id,
                        d.display_title AS document_title,
                        c.content,
                        c.embedding_model
                    FROM public.document_chunks c
                    INNER JOIN public.documents d
                        ON d.id = c.document_id
                       AND d.organization_id = c.organization_id
                       AND d.agent_id = c.agent_id
                    WHERE d.status = 'ready'
                      AND c.organization_id = :org_id
                      AND c.agent_id = :agent_id
                    ORDER BY d.display_title ASC, c.chunk_index ASC
                    """
                ),
                {"org_id": scope.organization_id, "agent_id": scope.agent_id},
            )
            return [
                ChunkToEmbed(
                    chunk_id=uuid.UUID(str(r["chunk_id"])),
                    document_title=str(r["document_title"]),
                    content=str(r["content"]),
                    current_model=r["embedding_model"],
                )
                for r in res.mappings().all()
            ]


async def _update_scope_embeddings(
    db: DatabaseManager,
    scope: TenantScope,
    chunks: list[ChunkToEmbed],
    vectors: list[list[float]],
    model_name: str,
) -> int:
    if len(chunks) != len(vectors):
        raise RuntimeError(f"Vector count mismatch: {len(vectors)} != {len(chunks)}")

    factory = db.session_factory()
    updated = 0
    async with factory() as session:
        async with session.begin():
            await set_transaction_identity(session, scope.owner_id)
            for chunk, vec in zip(chunks, vectors, strict=True):
                res = await session.execute(
                    text(
                        """
                        UPDATE public.document_chunks
                        SET embedding = CAST(:vec AS vector),
                            embedding_model = :model
                        WHERE id = :chunk_id
                          AND organization_id = :org_id
                          AND agent_id = :agent_id
                        """
                    ),
                    {
                        "vec": _format_pgvector(vec),
                        "model": model_name,
                        "chunk_id": chunk.chunk_id,
                        "org_id": scope.organization_id,
                        "agent_id": scope.agent_id,
                    },
                )
                updated += res.rowcount or 0
    return updated


async def main() -> None:
    parser = argparse.ArgumentParser(description="Re-embed document_chunks with Cloudflare Workers AI (RLS-safe).")
    parser.add_argument("--dry-run", action="store_true", help="Inspect chunks without calling Cloudflare or updating DB.")
    parser.add_argument("--user-id", type=str, default=None, help="Optional owner UUID to avoid using MIGRATION_DATABASE_URL.")
    parser.add_argument("--batch-size", type=int, default=16, help="Chunks per Cloudflare embedding batch request.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    settings = Settings()
    if not settings.is_database_configured:
        raise RuntimeError("DATABASE_URL is not configured.")
    if not args.dry_run and not settings.is_cloudflare_configured:
        raise RuntimeError("CLOUDFLARE_ACCOUNT_ID / CLOUDFLARE_API_TOKEN are not configured.")

    user_override = uuid.UUID(args.user_id) if args.user_id else None
    scopes = await _discover_scopes(settings, user_id_override=user_override)
    if not scopes:
        print("No ready document_chunks scopes found.")
        return

    db = DatabaseManager(settings)
    embedder = (
        None
        if args.dry_run
        else CloudflareEmbeddingClient(
            account_id=settings.cloudflare_account_id.get_secret_value(),  # type: ignore[union-attr]
            api_token=settings.cloudflare_api_token.get_secret_value(),  # type: ignore[union-attr]
            model=settings.cloudflare_embedding_model,
            pooling=settings.cloudflare_embedding_pooling,
            dimensions=settings.embedding_dimensions,
            timeout_seconds=settings.gemini_embedding_timeout_seconds,
        )
    )

    total_chunks = 0
    total_updated = 0
    try:
        for scope in scopes:
            chunks = await _fetch_scope_chunks(db, scope)
            if not chunks:
                continue
            total_chunks += len(chunks)
            models = sorted({c.current_model or "NULL" for c in chunks})
            print(
                f"Scope org={scope.organization_id} agent={scope.agent_id}: "
                f"{len(chunks)} chunks (current models: {', '.join(models)})"
            )
            if args.dry_run:
                continue

            assert embedder is not None
            vectors = await embedder.embed_documents(
                [(c.document_title, c.content) for c in chunks],
                batch_size=args.batch_size,
            )
            updated = await _update_scope_embeddings(
                db, scope, chunks, vectors, embedder.model
            )
            total_updated += updated
            print(
                f"  Updated {updated}/{len(chunks)} chunks -> "
                f"{embedder.model} (pooling={embedder.pooling}, dim={embedder.dimensions})"
            )
    finally:
        if embedder is not None:
            await embedder.aclose()
        await db.dispose()

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if args.dry_run:
        print(f"DRY RUN complete: {total_chunks} chunks found in {elapsed_ms:.1f} ms.")
    else:
        print(
            f"Re-embed complete: {total_updated}/{total_chunks} chunks updated "
            f"with {settings.cloudflare_embedding_model} "
            f"(pooling={settings.cloudflare_embedding_pooling}) in {elapsed_ms:.1f} ms."
        )


if __name__ == "__main__":
    asyncio.run(main())
