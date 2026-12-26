"""Bounded single-process document ingestion coordinator.

Limits active ingestion to one file at a time (no Redis/Celery/external worker).
Never holds a database transaction during Storage or Gemini HTTP calls.
Guards atomic ``ready`` transition against concurrent document deletion.
"""

import asyncio
import logging
import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import delete, select, update

from app.config import Settings
from app.db.models import Document, DocumentChunk
from app.db.session import DatabaseManager, set_transaction_identity
from app.rag.chunking import chunk_document
from app.rag.embeddings import EmbeddingError, GeminiEmbeddingClient
from app.rag.extraction import ExtractionError, extract_document
from app.rag.storage import StorageError, SupabaseStorageClient

logger = logging.getLogger(__name__)


class DocumentIngestionCoordinator:
    """Serializes document ingestion tasks inside the single FastAPI worker."""

    def __init__(
        self,
        *,
        settings: Settings,
        db: DatabaseManager,
        storage: SupabaseStorageClient,
        embedder: GeminiEmbeddingClient | None = None,
    ) -> None:
        self._settings = settings
        self._db = db
        self._storage = storage
        self._embedder = embedder
        self._lock = asyncio.Semaphore(1)
        self._tasks: set[asyncio.Task[None]] = set()
        self._reserved_uploads: int = 0

    @property
    def is_busy(self) -> bool:
        return self._lock.locked() or self._reserved_uploads > 0

    def try_reserve_upload(self, *, active_voice_sessions: int) -> bool:
        """Atomically reserve an upload slot when no voice call or ingestion is active."""
        if active_voice_sessions > 0 or self.is_busy:
            return False
        self._reserved_uploads += 1
        return True

    def release_upload(self) -> None:
        """Release a previously reserved upload slot (idempotent floor at 0)."""
        if self._reserved_uploads > 0:
            self._reserved_uploads -= 1

    def schedule(
        self,
        *,
        user_id: uuid.UUID,
        organization_id: uuid.UUID,
        agent_id: uuid.UUID,
        document_id: uuid.UUID,
    ) -> asyncio.Task[None]:
        """Schedule bounded background ingestion and keep a tracked task reference."""
        task = asyncio.create_task(
            self.ingest(
                user_id=user_id,
                organization_id=organization_id,
                agent_id=agent_id,
                document_id=document_id,
            )
        )
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    async def shutdown(self) -> None:
        """Cancel and await any active ingestion tasks on application shutdown."""
        for task in list(self._tasks):
            if not task.done():
                task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
            self._tasks.clear()

    def _get_embedder(self) -> GeminiEmbeddingClient:
        if self._embedder is not None:
            return self._embedder
        if not self._settings.is_gemini_configured:
            raise EmbeddingError(
                "embedding_unconfigured",
                "Gemini API key is not configured for embeddings.",
            )
        return GeminiEmbeddingClient(
            api_key=self._settings.gemini_api_key.get_secret_value(),  # type: ignore[union-attr]
            model=self._settings.gemini_embedding_model,
            dimensions=self._settings.gemini_embedding_dimensions,
            timeout_seconds=self._settings.gemini_embedding_timeout_seconds,
        )

    async def _mark_failed(
        self,
        *,
        user_id: uuid.UUID,
        document_id: uuid.UUID,
        code: str,
        message: str,
    ) -> None:
        now = datetime.now(tz=UTC)
        factory = self._db.session_factory()
        async with factory() as session:
            async with session.begin():
                await set_transaction_identity(session, user_id)
                await session.execute(
                    update(Document)
                    .where(Document.id == document_id, Document.status != "deleting")
                    .values(
                        status="failed",
                        failure_code=code[:80],
                        sanitized_failure_message=message[:400],
                        updated_at=now,
                    )
                )

    async def ingest(
        self,
        *,
        user_id: uuid.UUID,
        organization_id: uuid.UUID,
        agent_id: uuid.UUID,
        document_id: uuid.UUID,
    ) -> None:
        """Execute full extract -> chunk -> embed -> persist pipeline for one document."""
        async with self._lock:
            now = datetime.now(tz=UTC)
            storage_path: str | None = None
            content_type: str | None = None
            display_title: str = "Untitled Document"

            # 1. Atomically transition pending/failed -> processing in a short transaction.
            factory = self._db.session_factory()
            async with factory() as session:
                async with session.begin():
                    await set_transaction_identity(session, user_id)
                    result = await session.execute(
                        select(Document).where(
                            Document.id == document_id,
                            Document.organization_id == organization_id,
                            Document.agent_id == agent_id,
                        )
                    )
                    doc = result.scalar_one_or_none()
                    if doc is None or doc.status == "deleting":
                        return
                    storage_path = doc.storage_path
                    content_type = doc.content_type
                    display_title = doc.display_title
                    doc.status = "processing"
                    doc.processing_started_at = now
                    doc.failure_code = None
                    doc.sanitized_failure_message = None
                    doc.updated_at = now

            try:
                # 2. Download source bytes from private Storage (no DB transaction held).
                assert storage_path is not None and content_type is not None
                raw_bytes = await self._storage.download_bytes(storage_path)

                # 3. Extract structured content (TXT / pdfplumber / optional Gemini Flash-Lite).
                gemini_key = (
                    self._settings.gemini_api_key.get_secret_value()
                    if self._settings.is_gemini_configured
                    else None
                )
                extracted = await extract_document(
                    data=raw_bytes,
                    content_type=content_type,
                    title=display_title,
                    max_pages=self._settings.max_document_pages,
                    max_chars=self._settings.max_extracted_chars,
                    gemini_api_key=gemini_key,
                    gemini_document_model=self._settings.gemini_document_model,
                    gemini_timeout_seconds=self._settings.gemini_timeout_seconds,
                )

                # 4. Deterministic structure-aware chunking.
                drafts = chunk_document(
                    extracted,
                    target_tokens=self._settings.rag_chunk_target_tokens,
                    overlap_tokens=self._settings.rag_chunk_overlap_tokens,
                    max_tokens=self._settings.rag_max_chunk_tokens,
                )
                if not drafts:
                    raise ExtractionError(
                        "no_chunks_produced",
                        "No searchable content could be extracted from this document.",
                    )

                # 5. Generate exactly one 768-d embedding per chunk (no DB TX held).
                embedder = self._get_embedder()
                vectors = await embedder.embed_documents(
                    [(display_title, d.content) for d in drafts]
                )
                if len(vectors) != len(drafts):
                    raise EmbeddingError(
                        "embedding_count_mismatch",
                        "Embedding count did not match chunk count.",
                    )

                # 6. Atomically replace chunks & mark ready (guarded against deletion).
                finished_at = datetime.now(tz=UTC)
                async with factory() as session:
                    async with session.begin():
                        await set_transaction_identity(session, user_id)
                        check = await session.execute(
                            select(Document)
                            .where(
                                Document.id == document_id,
                                Document.organization_id == organization_id,
                                Document.agent_id == agent_id,
                            )
                            .with_for_update()
                        )
                        doc_row = check.scalar_one_or_none()
                        if doc_row is None or doc_row.status == "deleting":
                            logger.info(
                                "ingestion_discarded_deleted_document",
                                extra={"document_id": str(document_id)},
                            )
                            return

                        # Remove any prior chunks (safe on retry).
                        await session.execute(
                            delete(DocumentChunk).where(
                                DocumentChunk.document_id == document_id
                            )
                        )
                        for draft, vec in zip(drafts, vectors, strict=True):
                            session.add(
                                DocumentChunk(
                                    id=uuid.uuid4(),
                                    document_id=document_id,
                                    organization_id=organization_id,
                                    agent_id=agent_id,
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
                                    created_at=finished_at,
                                )
                            )

                        doc_row.status = "ready"
                        doc_row.page_count = extracted.page_count
                        doc_row.chunk_count = len(drafts)
                        doc_row.failure_code = None
                        doc_row.sanitized_failure_message = None
                        doc_row.processed_at = finished_at
                        doc_row.updated_at = finished_at

                logger.info(
                    "document_ingestion_completed",
                    extra={
                        "document_id": str(document_id),
                        "agent_id": str(agent_id),
                        "page_count": extracted.page_count,
                        "chunk_count": len(drafts),
                        "used_gemini": extracted.used_gemini,
                    },
                )
            except asyncio.CancelledError:
                logger.info(
                    "document_ingestion_cancelled",
                    extra={"document_id": str(document_id)},
                )
                try:
                    await self._mark_failed(
                        user_id=user_id,
                        document_id=document_id,
                        code="ingestion_cancelled",
                        message="Processing was interrupted. Click Retry to process again.",
                    )
                except Exception:
                    pass
                raise
            except (StorageError, ExtractionError, EmbeddingError) as exc:
                logger.warning(
                    "document_ingestion_failed",
                    extra={"document_id": str(document_id), "error_code": exc.code},
                )
                await self._mark_failed(
                    user_id=user_id,
                    document_id=document_id,
                    code=exc.code,
                    message=exc.message,
                )
            except Exception as exc:
                logger.error(
                    "document_ingestion_unexpected_error",
                    extra={
                        "document_id": str(document_id),
                        "exception_type": type(exc).__name__,
                    },
                )
                await self._mark_failed(
                    user_id=user_id,
                    document_id=document_id,
                    code="ingestion_error",
                    message="Document processing failed. Please retry.",
                )
