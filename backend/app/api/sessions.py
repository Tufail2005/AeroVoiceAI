"""Authenticated session history and inspection REST APIs (Milestone 6)."""

import base64
import json
import uuid
from datetime import datetime
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from pydantic import BaseModel
from sqlalchemy import and_, delete, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth import AuthenticatedUser, get_current_user
from app.db.models import (
    Organization,
    VoiceGeneration,
    VoiceInterruptionEvent,
    VoiceRetrievalEvent,
    VoiceSession,
    VoiceToolEvent,
    VoiceTurn,
)
from app.db.session import DatabaseManager, set_transaction_identity
from app.voice.telemetry import cleanup_expired_sessions

router = APIRouter(prefix="/api/sessions", tags=["sessions"])


def _get_db(request: Request) -> DatabaseManager:
    db: DatabaseManager = request.app.state.db
    if not db.is_configured:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"code": "database_unavailable", "message": "Database is not configured."},
        )
    return db


def _encode_cursor(started_at: datetime, session_id: uuid.UUID) -> str:
    raw = json.dumps({"t": started_at.isoformat(), "id": str(session_id)}, separators=(",", ":"))
    return base64.urlsafe_b64encode(raw.encode("utf-8")).decode("ascii")


def _decode_cursor(cursor: str) -> tuple[datetime, uuid.UUID]:
    try:
        payload = json.loads(base64.urlsafe_b64decode(cursor.encode("ascii")).decode("utf-8"))
        return datetime.fromisoformat(payload["t"]), uuid.UUID(payload["id"])
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": "invalid_cursor", "message": "Invalid pagination cursor."},
        )


class SessionSummaryOut(BaseModel):
    id: str
    agent_id: str | None
    agent_name_snapshot: str
    voice_id_snapshot: str
    started_at: datetime
    ready_at: datetime | None
    ended_at: datetime | None
    duration_ms: int | None
    status: str
    end_reason: str | None
    transcripts_retained: bool
    total_user_turns: int
    total_assistant_generations: int
    confirmed_interruptions: int
    temporary_pauses: int
    recovered_pauses: int
    rag_query_count: int
    tool_execution_count: int
    error_count: int
    telemetry_status: str
    init_metrics: dict[str, Any]
    is_terminal: bool
    median_response_ms: float | None = None


class SessionListResponse(BaseModel):
    items: list[SessionSummaryOut]
    next_cursor: str | None
    has_more: bool


class VoiceTurnOut(BaseModel):
    turn_id: int
    transcript_text: str | None
    committed_at: datetime | None
    status: str
    resolution_reason: str | None
    timing_metrics: dict[str, Any]


class VoiceGenerationOut(BaseModel):
    generation_id: int
    turn_id: int | None
    generation_type: str
    turn_category: str
    response_text: str | None
    completion_status: str
    interruption_reason: str | None
    started_at: datetime | None
    completed_at: datetime | None
    server_tx_status: str
    browser_playback_status: str
    latency_metrics: dict[str, Any]


class VoiceRetrievalOut(BaseModel):
    event_key: str
    turn_id: int | None
    generation_id: int | None
    status: str
    strategy: str | None
    evidence_status: str | None
    embedding_ms: float | None
    vector_search_ms: float | None
    fts_search_ms: float | None
    fusion_ms: float | None
    total_ms: float | None
    cancel_to_cleanup_ms: float | None
    candidate_count: int
    selected_count: int
    sources: list[dict[str, Any]]
    reason: str | None
    created_at: datetime


class VoiceToolOut(BaseModel):
    execution_id: str
    turn_id: int | None
    generation_id: int | None
    tool_name: str
    execution_status: str
    confirmation_status: str | None
    booking_reference: str | None
    auth_duration_ms: float | None
    execution_duration_ms: float | None
    sanitized_summary: str | None
    error_code: str | None
    started_at: datetime | None
    completed_at: datetime | None
    created_at: datetime


class VoiceInterruptionOut(BaseModel):
    candidate_id: int
    interrupted_generation_id: int | None
    decision: str
    reason: str | None
    onset_at: datetime | None
    pause_requested: bool
    pause_acknowledged: bool
    resume_requested: bool
    resume_acknowledged: bool
    cancellation_requested: bool
    playback_cleared: bool
    candidate_duration_ms: float | None
    cancellation_latency_ms: float | None
    recovery_latency_ms: float | None
    pause_to_resume_ms: float | None
    metadata: dict[str, Any]
    created_at: datetime


class SessionDetailOut(BaseModel):
    session: SessionSummaryOut
    turns: list[VoiceTurnOut]
    generations: list[VoiceGenerationOut]
    retrievals: list[VoiceRetrievalOut]
    tools: list[VoiceToolOut]
    interruptions: list[VoiceInterruptionOut]


def _to_summary(row: VoiceSession, median_response_ms: float | None = None) -> SessionSummaryOut:
    return SessionSummaryOut(
        id=str(row.id),
        agent_id=str(row.agent_id) if row.agent_id else None,
        agent_name_snapshot=row.agent_name_snapshot,
        voice_id_snapshot=row.voice_id_snapshot,
        started_at=row.started_at,
        ready_at=row.ready_at,
        ended_at=row.ended_at,
        duration_ms=row.duration_ms,
        status=row.status,
        end_reason=row.end_reason,
        transcripts_retained=row.transcripts_retained,
        total_user_turns=row.total_user_turns,
        total_assistant_generations=row.total_assistant_generations,
        confirmed_interruptions=row.confirmed_interruptions,
        temporary_pauses=row.temporary_pauses,
        recovered_pauses=row.recovered_pauses,
        rag_query_count=row.rag_query_count,
        tool_execution_count=row.tool_execution_count,
        error_count=row.error_count,
        telemetry_status=row.telemetry_status,
        init_metrics=row.init_metrics or {},
        is_terminal=row.is_terminal,
        median_response_ms=median_response_ms,
    )


async def _get_owned_session_row(
    db_sess: AsyncSession,
    user: AuthenticatedUser,
    session_id: uuid.UUID,
) -> VoiceSession:
    await set_transaction_identity(db_sess, user.user_id)
    row = (
        await db_sess.execute(
            select(VoiceSession)
            .join(Organization, Organization.id == VoiceSession.organization_id)
            .where(
                VoiceSession.id == session_id,
                Organization.owner_id == user.user_id,
            )
        )
    ).scalar_one_or_none()
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": "session_not_found", "message": "Session not found."},
        )
    return row


@router.get("", response_model=SessionListResponse)
async def list_sessions(
    request: Request,
    agent_id: uuid.UUID | None = Query(default=None),
    status_filter: str | None = Query(default=None, alias="status"),
    date_from: datetime | None = Query(default=None),
    date_to: datetime | None = Query(default=None),
    min_duration_ms: int | None = Query(default=None, ge=0),
    max_duration_ms: int | None = Query(default=None, ge=0),
    used_rag: bool | None = Query(default=None),
    used_tools: bool | None = Query(default=None),
    interrupted: bool | None = Query(default=None),
    limit: int = Query(default=20, ge=1, le=100),
    cursor: str | None = Query(default=None),
    user: AuthenticatedUser = Depends(get_current_user),
) -> SessionListResponse:
    db = _get_db(request)
    cursor_pair = _decode_cursor(cursor) if cursor else None

    async with db.session_factory()() as db_sess:
        async with db_sess.begin():
            await set_transaction_identity(db_sess, user.user_id)
            stmt = (
                select(VoiceSession)
                .join(Organization, Organization.id == VoiceSession.organization_id)
                .where(Organization.owner_id == user.user_id)
            )
            if agent_id is not None:
                stmt = stmt.where(VoiceSession.agent_id == agent_id)
            if status_filter is not None and status_filter.strip():
                stmt = stmt.where(VoiceSession.status == status_filter.strip())
            if date_from is not None:
                stmt = stmt.where(VoiceSession.started_at >= date_from)
            if date_to is not None:
                stmt = stmt.where(VoiceSession.started_at <= date_to)
            if min_duration_ms is not None:
                stmt = stmt.where(VoiceSession.duration_ms >= min_duration_ms)
            if max_duration_ms is not None:
                stmt = stmt.where(VoiceSession.duration_ms <= max_duration_ms)
            if used_rag is True:
                stmt = stmt.where(VoiceSession.rag_query_count > 0)
            elif used_rag is False:
                stmt = stmt.where(VoiceSession.rag_query_count == 0)
            if used_tools is True:
                stmt = stmt.where(VoiceSession.tool_execution_count > 0)
            elif used_tools is False:
                stmt = stmt.where(VoiceSession.tool_execution_count == 0)
            if interrupted is True:
                stmt = stmt.where(VoiceSession.confirmed_interruptions > 0)
            elif interrupted is False:
                stmt = stmt.where(VoiceSession.confirmed_interruptions == 0)

            if cursor_pair is not None:
                cur_t, cur_id = cursor_pair
                stmt = stmt.where(
                    or_(
                        VoiceSession.started_at < cur_t,
                        and_(VoiceSession.started_at == cur_t, VoiceSession.id < cur_id),
                    )
                )

            stmt = stmt.order_by(VoiceSession.started_at.desc(), VoiceSession.id.desc()).limit(limit + 1)
            rows = list((await db_sess.execute(stmt)).scalars().all())

    has_more = len(rows) > limit
    page = rows[:limit]
    next_cursor = _encode_cursor(page[-1].started_at, page[-1].id) if has_more and page else None
    return SessionListResponse(
        items=[_to_summary(r) for r in page],
        next_cursor=next_cursor,
        has_more=has_more,
    )


@router.get("/{session_id}", response_model=SessionDetailOut)
async def get_session_detail(
    session_id: uuid.UUID,
    request: Request,
    user: AuthenticatedUser = Depends(get_current_user),
) -> SessionDetailOut:
    db = _get_db(request)
    async with db.session_factory()() as db_sess:
        async with db_sess.begin():
            row = await _get_owned_session_row(db_sess, user, session_id)
            turns = list(
                (
                    await db_sess.execute(
                        select(VoiceTurn)
                        .where(VoiceTurn.session_id == session_id)
                        .order_by(VoiceTurn.turn_id.asc())
                    )
                ).scalars().all()
            )
            generations = list(
                (
                    await db_sess.execute(
                        select(VoiceGeneration)
                        .where(VoiceGeneration.session_id == session_id)
                        .order_by(VoiceGeneration.generation_id.asc())
                    )
                ).scalars().all()
            )
            retrievals = list(
                (
                    await db_sess.execute(
                        select(VoiceRetrievalEvent)
                        .where(VoiceRetrievalEvent.session_id == session_id)
                        .order_by(VoiceRetrievalEvent.created_at.asc())
                    )
                ).scalars().all()
            )
            tools = list(
                (
                    await db_sess.execute(
                        select(VoiceToolEvent)
                        .where(VoiceToolEvent.session_id == session_id)
                        .order_by(VoiceToolEvent.created_at.asc())
                    )
                ).scalars().all()
            )
            interruptions = list(
                (
                    await db_sess.execute(
                        select(VoiceInterruptionEvent)
                        .where(VoiceInterruptionEvent.session_id == session_id)
                        .order_by(VoiceInterruptionEvent.candidate_id.asc())
                    )
                ).scalars().all()
            )

    return SessionDetailOut(
        session=_to_summary(row),
        turns=[
            VoiceTurnOut(
                turn_id=t.turn_id,
                transcript_text=t.transcript_text if row.transcripts_retained else None,
                committed_at=t.committed_at,
                status=t.status,
                resolution_reason=t.resolution_reason,
                timing_metrics=t.timing_metrics or {},
            )
            for t in turns
        ],
        generations=[
            VoiceGenerationOut(
                generation_id=g.generation_id,
                turn_id=g.turn_id,
                generation_type=g.generation_type,
                turn_category=g.turn_category,
                response_text=g.response_text if row.transcripts_retained else None,
                completion_status=g.completion_status,
                interruption_reason=g.interruption_reason,
                started_at=g.started_at,
                completed_at=g.completed_at,
                server_tx_status=g.server_tx_status,
                browser_playback_status=g.browser_playback_status,
                latency_metrics=g.latency_metrics or {},
            )
            for g in generations
        ],
        retrievals=[
            VoiceRetrievalOut(
                event_key=r.event_key,
                turn_id=r.turn_id,
                generation_id=r.generation_id,
                status=r.status,
                strategy=r.strategy,
                evidence_status=r.evidence_status,
                embedding_ms=r.embedding_ms,
                vector_search_ms=r.vector_search_ms,
                fts_search_ms=r.fts_search_ms,
                fusion_ms=r.fusion_ms,
                total_ms=r.total_ms,
                cancel_to_cleanup_ms=r.cancel_to_cleanup_ms,
                candidate_count=r.candidate_count,
                selected_count=r.selected_count,
                sources=r.sources or [],
                reason=r.reason,
                created_at=r.created_at,
            )
            for r in retrievals
        ],
        tools=[
            VoiceToolOut(
                execution_id=t.execution_id,
                turn_id=t.turn_id,
                generation_id=t.generation_id,
                tool_name=t.tool_name,
                execution_status=t.execution_status,
                confirmation_status=t.confirmation_status,
                booking_reference=t.booking_reference,
                auth_duration_ms=t.auth_duration_ms,
                execution_duration_ms=t.execution_duration_ms,
                sanitized_summary=t.sanitized_summary,
                error_code=t.error_code,
                started_at=t.started_at,
                completed_at=t.completed_at,
                created_at=t.created_at,
            )
            for t in tools
        ],
        interruptions=[
            VoiceInterruptionOut(
                candidate_id=i.candidate_id,
                interrupted_generation_id=i.interrupted_generation_id,
                decision=i.decision,
                reason=i.reason,
                onset_at=i.onset_at,
                pause_requested=i.pause_requested,
                pause_acknowledged=i.pause_acknowledged,
                resume_requested=i.resume_requested,
                resume_acknowledged=i.resume_acknowledged,
                cancellation_requested=i.cancellation_requested,
                playback_cleared=i.playback_cleared,
                candidate_duration_ms=i.candidate_duration_ms,
                cancellation_latency_ms=i.cancellation_latency_ms,
                recovery_latency_ms=i.recovery_latency_ms,
                pause_to_resume_ms=i.pause_to_resume_ms,
                metadata=i.event_metadata or {},
                created_at=i.created_at,
            )
            for i in interruptions
        ],
    )


@router.get("/{session_id}/turns", response_model=list[VoiceTurnOut])
async def get_session_turns(
    session_id: uuid.UUID,
    request: Request,
    user: AuthenticatedUser = Depends(get_current_user),
) -> list[VoiceTurnOut]:
    detail = await get_session_detail(session_id, request, user)
    return detail.turns


@router.get("/{session_id}/tools", response_model=list[VoiceToolOut])
async def get_session_tools(
    session_id: uuid.UUID,
    request: Request,
    user: AuthenticatedUser = Depends(get_current_user),
) -> list[VoiceToolOut]:
    detail = await get_session_detail(session_id, request, user)
    return detail.tools


@router.get("/{session_id}/knowledge", response_model=list[VoiceRetrievalOut])
async def get_session_knowledge(
    session_id: uuid.UUID,
    request: Request,
    user: AuthenticatedUser = Depends(get_current_user),
) -> list[VoiceRetrievalOut]:
    detail = await get_session_detail(session_id, request, user)
    return detail.retrievals


@router.get("/{session_id}/interruptions", response_model=list[VoiceInterruptionOut])
async def get_session_interruptions(
    session_id: uuid.UUID,
    request: Request,
    user: AuthenticatedUser = Depends(get_current_user),
) -> list[VoiceInterruptionOut]:
    detail = await get_session_detail(session_id, request, user)
    return detail.interruptions


@router.delete("/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_session(
    session_id: uuid.UUID,
    request: Request,
    user: AuthenticatedUser = Depends(get_current_user),
) -> Response:
    db = _get_db(request)
    async with db.session_factory()() as db_sess:
        async with db_sess.begin():
            row = await _get_owned_session_row(db_sess, user, session_id)
            await db_sess.execute(delete(VoiceSession).where(VoiceSession.id == row.id))
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/retention/cleanup")
async def run_retention_cleanup(
    request: Request,
    user: AuthenticatedUser = Depends(get_current_user),
) -> dict[str, int]:
    """Trigger bounded retention cleanup for the authenticated owner's expired sessions."""
    db = _get_db(request)
    settings = request.app.state.settings
    deleted = await cleanup_expired_sessions(
        db,
        user_id=user.user_id,
        retention_days=settings.session_history_retention_days,
    )
    return {
        "deleted_sessions": deleted,
        "retention_days": settings.session_history_retention_days,
    }
