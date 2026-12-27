"""Authenticated document knowledge base API routes scoped strictly to agent & org."""

import logging
import uuid
from datetime import UTC, datetime

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Request,
    Response,
    UploadFile,
    status,
)
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth import AuthenticatedUser, get_current_user, get_tenant_db
from app.config import Settings
from app.db.models import Agent, Document, Organization
from app.rag.ingestion import DocumentIngestionCoordinator
from app.rag.storage import (
    StorageError,
    SupabaseStorageClient,
    build_storage_path,
    validate_storage_path,
)
from app.rag.validation import UploadValidationError, validate_upload_bytes
from app.rate_limit import SlidingWindowLimiter
from app.schemas import DocumentResponse
from app.session_manager import SessionManager

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/agents/{agent_id}/documents")

_READ_CHUNK_BYTES = 64 * 1024


async def _get_owned_agent(
    session: AsyncSession,
    *,
    agent_id: uuid.UUID,
    owner_id: uuid.UUID,
) -> Agent:
    result = await session.execute(
        select(Agent)
        .join(Organization, Organization.id == Agent.organization_id)
        .where(Agent.id == agent_id, Organization.owner_id == owner_id)
    )
    agent = result.scalar_one_or_none()
    if agent is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": "not_found", "message": "Agent not found."},
        )
    return agent


async def _read_bounded_upload(upload: UploadFile, max_bytes: int) -> bytes:
    """Read upload incrementally, rejecting files exceeding ``max_bytes`` immediately."""
    chunks: list[bytes] = []
    total = 0
    while True:
        part = await upload.read(_READ_CHUNK_BYTES)
        if not part:
            break
        total += len(part)
        if total > max_bytes:
            max_mb = max_bytes // (1024 * 1024)
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_ENTITY_TOO_LARGE,
                detail={
                    "code": "file_too_large",
                    "message": f"File exceeds the maximum allowed size of {max_mb} MB.",
                },
            )
        chunks.append(part)
    return b"".join(chunks)


def _check_ingestion_admission(request: Request) -> None:
    """Reject heavy ingestion when an active voice call is running if configured."""
    settings: Settings = request.app.state.settings
    manager: SessionManager = request.app.state.session_manager
    if settings.rag_defer_ingestion_during_call and manager.active_sessions > 0:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "code": "voice_session_active",
                "message": "End the active voice conversation before uploading or retrying documents.",
            },
        )


@router.get("", response_model=list[DocumentResponse])
async def list_documents(
    agent_id: uuid.UUID,
    user: AuthenticatedUser = Depends(get_current_user),
    session: AsyncSession = Depends(get_tenant_db),
) -> list[DocumentResponse]:
    """List knowledge documents belonging to the caller's specified agent."""
    agent = await _get_owned_agent(session, agent_id=agent_id, owner_id=user.user_id)
    result = await session.execute(
        select(Document)
        .where(
            Document.agent_id == agent.id,
            Document.organization_id == agent.organization_id,
            Document.status != "deleting",
        )
        .order_by(Document.created_at.desc())
    )
    return [DocumentResponse.model_validate(d) for d in result.scalars().all()]


@router.get("/{document_id}", response_model=DocumentResponse)
async def get_document(
    agent_id: uuid.UUID,
    document_id: uuid.UUID,
    user: AuthenticatedUser = Depends(get_current_user),
    session: AsyncSession = Depends(get_tenant_db),
) -> DocumentResponse:
    """Return metadata and processing status for one authorized document."""
    agent = await _get_owned_agent(session, agent_id=agent_id, owner_id=user.user_id)
    result = await session.execute(
        select(Document).where(
            Document.id == document_id,
            Document.agent_id == agent.id,
            Document.organization_id == agent.organization_id,
        )
    )
    doc = result.scalar_one_or_none()
    if doc is None or doc.status == "deleting":
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": "not_found", "message": "Document not found."},
        )
    return DocumentResponse.model_validate(doc)


@router.post("", response_model=DocumentResponse, status_code=status.HTTP_201_CREATED)
async def upload_document(
    agent_id: uuid.UUID,
    request: Request,
    file: UploadFile = File(...),
    display_title: str | None = Form(default=None),
    user: AuthenticatedUser = Depends(get_current_user),
    session: AsyncSession = Depends(get_tenant_db),
) -> DocumentResponse:
    """Validate, upload to private Storage, persist metadata, and schedule ingestion."""
    settings: Settings = request.app.state.settings
    storage: SupabaseStorageClient = request.app.state.storage
    coordinator: DocumentIngestionCoordinator = request.app.state.ingestion_coordinator
    manager: SessionManager = request.app.state.session_manager

    upload_limiter: SlidingWindowLimiter | None = getattr(
        request.app.state, "upload_rate_limiter", None
    )
    if upload_limiter is not None:
        allowed, retry_after = upload_limiter.allow(f"user:{user.user_id}")
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail={
                    "code": "upload_rate_limited",
                    "message": "Document upload limit reached. Please try again later.",
                },
                headers={"Retry-After": str(retry_after)},
            )

    _check_ingestion_admission(request)
    if not storage.is_configured:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "code": "storage_unavailable",
                "message": "Document storage is not configured.",
            },
        )

    if settings.rag_defer_ingestion_during_call and not coordinator.try_reserve_upload(
        active_voice_sessions=manager.active_sessions
    ):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "code": "voice_session_active",
                "message": "A voice session or another document upload is currently active. Please wait a moment.",
            },
        )
    reserved = settings.rag_defer_ingestion_during_call
    try:
        agent = await _get_owned_agent(session, agent_id=agent_id, owner_id=user.user_id)
        raw_bytes = await _read_bounded_upload(file, settings.max_upload_size_bytes)

        try:
            validated = validate_upload_bytes(
                filename=file.filename,
                declared_content_type=file.content_type,
                data=raw_bytes,
                max_bytes=settings.max_upload_size_bytes,
                display_title=display_title,
            )
        except UploadValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={"code": exc.code, "message": exc.message},
            ) from exc

        # Reject duplicate content for the same agent (different agents may upload the same file).
        dup_check = await session.execute(
            select(Document.id).where(
                Document.agent_id == agent.id,
                Document.content_sha256 == validated.content_sha256,
                Document.status != "deleting",
            )
        )
        if dup_check.scalar_one_or_none() is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail={
                    "code": "duplicate_document",
                    "message": "This exact file has already been uploaded to this agent.",
                },
            )

        doc_id = uuid.uuid4()
        storage_path = build_storage_path(
            organization_id=agent.organization_id,
            agent_id=agent.id,
            document_id=doc_id,
            content_type=validated.content_type,
        )

        # Upload raw bytes to private Storage first; compensate if DB insert fails.
        try:
            await storage.upload_bytes(
                storage_path,
                validated.data,
                content_type=validated.content_type,
            )
        except StorageError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail={"code": exc.code, "message": exc.message},
            ) from exc

        now = datetime.now(tz=UTC)
        doc = Document(
            id=doc_id,
            organization_id=agent.organization_id,
            agent_id=agent.id,
            uploaded_by=user.user_id,
            original_filename=validated.original_filename,
            display_title=validated.display_title,
            storage_path=storage_path,
            content_type=validated.content_type,
            file_size_bytes=validated.file_size_bytes,
            content_sha256=validated.content_sha256,
            status="pending",
            chunk_count=0,
            created_at=now,
            updated_at=now,
        )
        session.add(doc)
        try:
            await session.flush()
        except IntegrityError as exc:
            await session.rollback()
            try:
                await storage.delete_object(storage_path)
            except StorageError:
                logger.warning("storage_compensation_failed", extra={"document_id": str(doc_id)})
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail={
                    "code": "duplicate_document",
                    "message": "This exact file has already been uploaded to this agent.",
                },
            ) from exc

        # Commit metadata before scheduling background ingestion so the worker sees the row.
        await session.commit()

        coordinator.schedule(
            user_id=user.user_id,
            organization_id=agent.organization_id,
            agent_id=agent.id,
            document_id=doc.id,
        )
        logger.info(
            "document_uploaded",
            extra={
                "organization_id": str(agent.organization_id),
                "agent_id": str(agent.id),
                "document_id": str(doc.id),
                "content_type": validated.content_type,
                "file_size_bytes": validated.file_size_bytes,
            },
        )
        return DocumentResponse.model_validate(doc)
    finally:
        if reserved:
            coordinator.release_upload()


@router.post("/{document_id}/retry", response_model=DocumentResponse)
async def retry_document(
    agent_id: uuid.UUID,
    document_id: uuid.UUID,
    request: Request,
    user: AuthenticatedUser = Depends(get_current_user),
    session: AsyncSession = Depends(get_tenant_db),
) -> DocumentResponse:
    """Retry ingestion for a failed or stale pending/processing document."""
    coordinator: DocumentIngestionCoordinator = request.app.state.ingestion_coordinator
    upload_limiter: SlidingWindowLimiter | None = getattr(
        request.app.state, "upload_rate_limiter", None
    )
    if upload_limiter is not None:
        allowed, retry_after = upload_limiter.allow(f"user:{user.user_id}")
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail={
                    "code": "upload_rate_limited",
                    "message": "Document upload limit reached. Please try again later.",
                },
                headers={"Retry-After": str(retry_after)},
            )

    _check_ingestion_admission(request)

    agent = await _get_owned_agent(session, agent_id=agent_id, owner_id=user.user_id)
    result = await session.execute(
        select(Document)
        .where(
            Document.id == document_id,
            Document.agent_id == agent.id,
            Document.organization_id == agent.organization_id,
        )
        .with_for_update()
    )
    doc = result.scalar_one_or_none()
    if doc is None or doc.status == "deleting":
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": "not_found", "message": "Document not found."},
        )
    if doc.status == "ready":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "code": "document_already_ready",
                "message": "This document is already indexed and ready.",
            },
        )
    if doc.status == "processing" and coordinator.is_busy:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "code": "document_processing",
                "message": "This document is currently being processed.",
            },
        )

    doc.status = "pending"
    doc.failure_code = None
    doc.sanitized_failure_message = None
    doc.updated_at = datetime.now(tz=UTC)
    await session.flush()
    await session.commit()

    coordinator.schedule(
        user_id=user.user_id,
        organization_id=agent.organization_id,
        agent_id=agent.id,
        document_id=doc.id,
    )
    return DocumentResponse.model_validate(doc)


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(
    agent_id: uuid.UUID,
    document_id: uuid.UUID,
    request: Request,
    user: AuthenticatedUser = Depends(get_current_user),
    session: AsyncSession = Depends(get_tenant_db),
) -> Response:
    """Exclude document immediately from retrieval, delete Storage object, and remove row."""
    storage: SupabaseStorageClient = request.app.state.storage
    agent = await _get_owned_agent(session, agent_id=agent_id, owner_id=user.user_id)
    result = await session.execute(
        select(Document)
        .where(
            Document.id == document_id,
            Document.agent_id == agent.id,
            Document.organization_id == agent.organization_id,
        )
        .with_for_update()
    )
    doc = result.scalar_one_or_none()
    if doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": "not_found", "message": "Document not found."},
        )

    storage_path = doc.storage_path
    validate_storage_path(
        storage_path,
        organization_id=agent.organization_id,
        agent_id=agent.id,
    )

    # Transition to deleting immediately so retrieval & in-flight ingestion exclude it.
    doc.status = "deleting"
    doc.updated_at = datetime.now(tz=UTC)
    await session.flush()
    await session.commit()

    if storage.is_configured:
        try:
            await storage.delete_object(storage_path)
        except StorageError as exc:
            logger.warning(
                "document_storage_delete_failed",
                extra={"document_id": str(document_id), "error_code": exc.code},
            )
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail={
                    "code": "storage_delete_failed",
                    "message": "Document was removed from search but storage cleanup failed. Please retry deletion.",
                },
            ) from exc

    # Delete metadata row (cascades document_chunks automatically).
    await session.delete(doc)
    await session.flush()
    await session.commit()
    logger.info(
        "document_deleted",
        extra={
            "organization_id": str(agent.organization_id),
            "agent_id": str(agent.id),
            "document_id": str(document_id),
        },
    )
    return Response(status_code=status.HTTP_204_NO_CONTENT)
