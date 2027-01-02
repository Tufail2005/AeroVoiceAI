"""Re-chunk and re-embed an agent's ready PDF documents with Cloudflare Workers AI.

Uses deterministic ``pdfplumber`` extraction + subheading-aware ``chunk_document``
(no Gemini API call required), then embeds with Cloudflare ``@cf/baai/bge-base-en-v1.5``
(``pooling="cls"``) and replaces ``document_chunks`` strictly inside RLS-enforced
``set_transaction_identity`` transactions.

Usage:
    cd backend
    uv run python scripts/rechunk_and_reembed_phase7.py --agent-id <uuid> --dry-run
    uv run python scripts/rechunk_and_reembed_phase7.py --agent-id <uuid>
"""

from __future__ import annotations

import argparse
import asyncio
import time
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy import delete, text, update
from sqlalchemy.ext.asyncio import create_async_engine

from app.config import Settings
from app.db.models import Document, DocumentChunk
from app.db.session import DatabaseManager, normalize_asyncpg_url, set_transaction_identity
from app.rag.chunking import chunk_document
from app.rag.embeddings import CloudflareEmbeddingClient
from app.rag.extraction import _extract_pdf_sync
from app.rag.storage import SupabaseStorageClient


@dataclass(frozen=True)
class DocumentTarget:
    document_id: uuid.UUID
    organization_id: uuid.UUID
    agent_id: uuid.UUID
    owner_id: uuid.UUID
    display_title: str
    storage_path: str
    content_type: str


async def _find_documents(settings: Settings, agent_id: uuid.UUID) -> list[DocumentTarget]:
    url = (
        settings.migration_database_url.get_secret_value()
        if settings.migration_database_url is not None
        else settings.database_url.get_secret_value()  # type: ignore[union-attr]
    )
    async_url, connect_args = normalize_asyncpg_url(url)
    engine = create_async_engine(async_url, connect_args=connect_args)
    try:
        async with engine.connect() as conn:
            res = await conn.execute(
                text(
                    """
                    SELECT d.id, d.organization_id, d.agent_id, o.owner_id,
                           d.display_title, d.storage_path, d.content_type
                    FROM public.documents d
                    INNER JOIN public.organizations o ON o.id = d.organization_id
                    WHERE d.agent_id = :agent_id
                      AND d.status = 'ready'
                      AND d.content_type = 'application/pdf'
                    ORDER BY d.display_title ASC
                    """
                ),
                {"agent_id": agent_id},
            )
            return [
                DocumentTarget(
                    document_id=uuid.UUID(str(r["id"])),
                    organization_id=uuid.UUID(str(r["organization_id"])),
                    agent_id=uuid.UUID(str(r["agent_id"])),
                    owner_id=uuid.UUID(str(r["owner_id"])),
                    display_title=str(r["display_title"]),
                    storage_path=str(r["storage_path"]),
                    content_type=str(r["content_type"]),
                )
                for r in res.mappings().all()
            ]
    finally:
        await engine.dispose()


async def main() -> None:
    parser = argparse.ArgumentParser(description="Re-chunk and re-embed ready PDFs (RLS-safe).")
    parser.add_argument("--agent-id", required=True, help="Target agent UUID.")
    parser.add_argument("--dry-run", action="store_true", help="Print new chunks without embedding or DB write.")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    t0 = time.perf_counter()
    agent_id = uuid.UUID(args.agent_id)
    settings = Settings()
    if not settings.is_database_configured:
        raise RuntimeError("DATABASE_URL is not configured.")
    if not args.dry_run and not settings.is_cloudflare_configured:
        raise RuntimeError("CLOUDFLARE_ACCOUNT_ID / CLOUDFLARE_API_TOKEN are not configured.")

    targets = await _find_documents(settings, agent_id)
    if not targets:
        print(f"No ready PDF documents found for agent_id={agent_id}.")
        return

    storage = SupabaseStorageClient(settings)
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

    try:
        for target in targets:
            raw_bytes = await storage.download_bytes(target.storage_path)
            extracted, _complex_pages = _extract_pdf_sync(
                raw_bytes,
                title=target.display_title,
                max_pages=settings.max_document_pages,
                max_chars=settings.max_extracted_chars,
            )
            drafts = chunk_document(extracted)
            print(f"\nDocument: {target.display_title} ({target.document_id}) -> {len(drafts)} chunks")
            for d in drafts:
                preview = d.content.replace("\n", " ")[:70]
                print(
                    f"  [{d.chunk_index:2d}] {d.chunk_type:9s} p{d.page_start}-{d.page_end} "
                    f"len={len(d.content):4d} sec={d.section_title!r} | {preview}"
                )

            if args.dry_run:
                continue

            assert embedder is not None
            vectors = await embedder.embed_documents(
                [(target.display_title, d.content) for d in drafts],
                batch_size=args.batch_size,
            )
            if len(vectors) != len(drafts):
                raise RuntimeError(f"Vector count mismatch: {len(vectors)} != {len(drafts)}")

            factory = db.session_factory()
            now = datetime.now(tz=UTC)
            async with factory() as session:
                async with session.begin():
                    await set_transaction_identity(session, target.owner_id)
                    await session.execute(
                        delete(DocumentChunk).where(
                            DocumentChunk.document_id == target.document_id,
                            DocumentChunk.organization_id == target.organization_id,
                            DocumentChunk.agent_id == target.agent_id,
                        )
                    )
                    for draft, vec in zip(drafts, vectors, strict=True):
                        session.add(
                            DocumentChunk(
                                id=uuid.uuid4(),
                                document_id=target.document_id,
                                organization_id=target.organization_id,
                                agent_id=target.agent_id,
                                chunk_index=draft.chunk_index,
                                content=draft.content,
                                embedding=vec,
                                page_start=draft.page_start,
                                page_end=draft.page_end,
                                section_title=draft.section_title,
                                chunk_type=draft.chunk_type,
                                token_count=draft.token_count,
                                chunk_metadata=draft.metadata,
                                embedding_model=embedder.model,
                            )
                        )
                    await session.execute(
                        update(Document)
                        .where(
                            Document.id == target.document_id,
                            Document.organization_id == target.organization_id,
                            Document.agent_id == target.agent_id,
                        )
                        .values(
                            page_count=extracted.page_count,
                            chunk_count=len(drafts),
                            updated_at=now,
                        )
                    )
            print(
                f"  Persisted {len(drafts)} chunks with {embedder.model} "
                f"(pooling={embedder.pooling}, dim={embedder.dimensions})."
            )
    finally:
        if embedder is not None:
            await embedder.aclose()
        await db.dispose()

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    mode = "DRY RUN" if args.dry_run else "DONE"
    print(f"\n{mode} in {elapsed_ms:.1f} ms.")


if __name__ == "__main__":
    asyncio.run(main())
