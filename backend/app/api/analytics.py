"""Database-aggregated analytics endpoints for the dashboard (Milestone 6)."""

import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from sqlalchemy import text

from app.auth import AuthenticatedUser, get_current_user
from app.db.session import DatabaseManager, set_transaction_identity
from app.voice.percentiles import summarize_latency

router = APIRouter(prefix="/api/analytics", tags=["analytics"])

_RANGE_HOURS = {"24h": 24, "7d": 24 * 7, "30d": 24 * 30}


def _get_db(request: Request) -> DatabaseManager:
    db: DatabaseManager = request.app.state.db
    if not db.is_configured:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"code": "database_unavailable", "message": "Database is not configured."},
        )
    return db


def _resolve_window(
    range_key: str,
    date_from: datetime | None,
    date_to: datetime | None,
) -> tuple[datetime, datetime]:
    now = datetime.now(UTC)
    if date_from is not None and date_to is not None:
        if date_to < date_from:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={"code": "invalid_date_range", "message": "date_to must be after date_from."},
            )
        if (date_to - date_from) > timedelta(days=90):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={"code": "date_range_too_large", "message": "Maximum analytics window is 90 days."},
            )
        return date_from, date_to
    hours = _RANGE_HOURS.get(range_key, 24 * 30)
    return now - timedelta(hours=hours), now


def _agent_clause(agent_id: uuid.UUID | None, alias: str = "vs") -> tuple[str, dict[str, Any]]:
    if agent_id is None:
        return "", {}
    return f" AND {alias}.agent_id = :agent_id ", {"agent_id": agent_id}


@router.get("/overview")
async def get_analytics_overview(
    request: Request,
    range_key: str = Query(default="30d", alias="range"),
    agent_id: uuid.UUID | None = Query(default=None),
    date_from: datetime | None = Query(default=None),
    date_to: datetime | None = Query(default=None),
    user: AuthenticatedUser = Depends(get_current_user),
) -> dict[str, Any]:
    db = _get_db(request)
    start_dt, end_dt = _resolve_window(range_key, date_from, date_to)
    agent_sql, agent_params = _agent_clause(agent_id, "vs")
    params: dict[str, Any] = {
        "uid": user.user_id,
        "start_dt": start_dt,
        "end_dt": end_dt,
        **agent_params,
    }

    async with db.session_factory()() as sess:
        async with sess.begin():
            await set_transaction_identity(sess, user.user_id)
            row = (
                await sess.execute(
                    text(
                        f"""
                        SELECT
                            COUNT(*)::int AS total_sessions,
                            COUNT(*) FILTER (WHERE vs.status = 'completed')::int AS completed_sessions,
                            COUNT(*) FILTER (WHERE vs.status = 'disconnected')::int AS disconnected_sessions,
                            COUNT(*) FILTER (WHERE vs.status = 'timed_out')::int AS timed_out_sessions,
                            COUNT(*) FILTER (WHERE vs.status = 'failed')::int AS failed_sessions,
                            COUNT(*) FILTER (WHERE vs.telemetry_status IN ('degraded', 'partial', 'stale_reconciled'))::int AS incomplete_telemetry_sessions,
                            AVG(vs.duration_ms)::float AS avg_duration_ms,
                            COALESCE(SUM(vs.total_user_turns), 0)::int AS total_turns,
                            COALESCE(SUM(vs.total_assistant_generations), 0)::int AS total_assistant_generations,
                            COALESCE(SUM(vs.rag_query_count), 0)::int AS total_rag_queries,
                            COALESCE(SUM(vs.tool_execution_count), 0)::int AS total_tool_executions,
                            COALESCE(SUM(vs.confirmed_interruptions), 0)::int AS confirmed_interruptions,
                            COALESCE(SUM(vs.temporary_pauses), 0)::int AS temporary_pauses,
                            COALESCE(SUM(vs.recovered_pauses), 0)::int AS recovered_pauses,
                            COUNT(*) FILTER (WHERE vs.rag_query_count > 0)::int AS sessions_with_rag,
                            COUNT(*) FILTER (WHERE vs.tool_execution_count > 0)::int AS sessions_with_tools,
                            percentile_cont(0.5) WITHIN GROUP (ORDER BY (vs.init_metrics->>'total_server_init_ms')::float)
                                FILTER (WHERE vs.init_metrics ? 'total_server_init_ms' AND (vs.init_metrics->>'total_server_init_ms') IS NOT NULL) AS ready_p50_ms,
                            percentile_cont(0.95) WITHIN GROUP (ORDER BY (vs.init_metrics->>'total_server_init_ms')::float)
                                FILTER (WHERE vs.init_metrics ? 'total_server_init_ms' AND (vs.init_metrics->>'total_server_init_ms') IS NOT NULL) AS ready_p95_ms,
                            COUNT(*) FILTER (WHERE vs.init_metrics ? 'total_server_init_ms' AND (vs.init_metrics->>'total_server_init_ms') IS NOT NULL)::int AS ready_sample_count
                        FROM voice_sessions vs
                        JOIN organizations o ON o.id = vs.organization_id
                        WHERE o.owner_id = :uid
                          AND vs.started_at >= :start_dt
                          AND vs.started_at <= :end_dt
                          {agent_sql}
                        """
                    ),
                    params,
                )
            ).mappings().one()

            # Response latency p50/p95 across generations (never averages of averages).
            gen_lat = (
                await sess.execute(
                    text(
                        f"""
                        SELECT
                            COUNT(*) FILTER (WHERE (vg.latency_metrics->>'turn_commit_to_first_audio_ms') IS NOT NULL)::int AS resp_count,
                            percentile_cont(0.5) WITHIN GROUP (ORDER BY (vg.latency_metrics->>'turn_commit_to_first_audio_ms')::float)
                                FILTER (WHERE (vg.latency_metrics->>'turn_commit_to_first_audio_ms') IS NOT NULL) AS resp_p50_ms,
                            percentile_cont(0.95) WITHIN GROUP (ORDER BY (vg.latency_metrics->>'turn_commit_to_first_audio_ms')::float)
                                FILTER (WHERE (vg.latency_metrics->>'turn_commit_to_first_audio_ms') IS NOT NULL) AS resp_p95_ms
                        FROM voice_generations vg
                        JOIN voice_sessions vs ON vs.id = vg.session_id
                        JOIN organizations o ON o.id = vs.organization_id
                        WHERE o.owner_id = :uid
                          AND vg.completion_status = 'completed'
                          AND vs.started_at >= :start_dt
                          AND vs.started_at <= :end_dt
                          {agent_sql}
                        """
                    ),
                    params,
                )
            ).mappings().one()

            # Deduplicated committed bookings count from authoritative appointments table.
            booking_row = (
                await sess.execute(
                    text(
                        f"""
                        SELECT COUNT(*)::int AS committed_bookings
                        FROM appointments a
                        JOIN organizations o ON o.id = a.organization_id
                        WHERE o.owner_id = :uid
                          AND a.status = 'confirmed'
                          AND a.created_at >= :start_dt
                          AND a.created_at <= :end_dt
                          {"AND a.agent_id = :agent_id" if agent_id is not None else ""}
                        """
                    ),
                    params,
                )
            ).mappings().one()

            # Daily/hourly activity buckets.
            bucket = "hour" if (end_dt - start_dt) <= timedelta(hours=48) else "day"
            activity_rows = (
                await sess.execute(
                    text(
                        f"""
                        SELECT
                            date_trunc('{bucket}', vs.started_at) AS bucket_at,
                            COUNT(*)::int AS sessions,
                            COUNT(*) FILTER (WHERE vs.status = 'completed')::int AS completed,
                            COUNT(*) FILTER (WHERE vs.status = 'failed')::int AS failed
                        FROM voice_sessions vs
                        JOIN organizations o ON o.id = vs.organization_id
                        WHERE o.owner_id = :uid
                          AND vs.started_at >= :start_dt
                          AND vs.started_at <= :end_dt
                          {agent_sql}
                        GROUP BY 1
                        ORDER BY 1 ASC
                        """
                    ),
                    params,
                )
            ).mappings().all()

    total = int(row["total_sessions"] or 0)
    completed = int(row["completed_sessions"] or 0)
    failed = int(row["failed_sessions"] or 0)
    return {
        "window": {"start": start_dt.isoformat(), "end": end_dt.isoformat(), "range": range_key},
        "total_sessions": total,
        "completed_sessions": completed,
        "disconnected_sessions": int(row["disconnected_sessions"] or 0),
        "timed_out_sessions": int(row["timed_out_sessions"] or 0),
        "failed_sessions": failed,
        "failure_rate": round(failed / total, 4) if total > 0 else None,
        "incomplete_telemetry_sessions": int(row["incomplete_telemetry_sessions"] or 0),
        "completion_rate": round(completed / total, 4) if total > 0 else None,
        "avg_duration_ms": round(row["avg_duration_ms"], 1) if row["avg_duration_ms"] is not None else None,
        "total_turns": int(row["total_turns"] or 0),
        "total_assistant_generations": int(row["total_assistant_generations"] or 0),
        "avg_turns_per_session": round(row["total_turns"] / total, 2) if total > 0 else None,
        "rag_usage_rate": round(row["sessions_with_rag"] / total, 4) if total > 0 else None,
        "total_rag_queries": int(row["total_rag_queries"] or 0),
        "total_tool_executions": int(row["total_tool_executions"] or 0),
        "committed_bookings": int(booking_row["committed_bookings"] or 0),
        "confirmed_interruptions": int(row["confirmed_interruptions"] or 0),
        "temporary_pauses": int(row["temporary_pauses"] or 0),
        "recovered_pauses": int(row["recovered_pauses"] or 0),
        "response_latency": {
            "count": int(gen_lat["resp_count"] or 0),
            "p50_ms": round(gen_lat["resp_p50_ms"], 2) if gen_lat["resp_p50_ms"] is not None else None,
            "p95_ms": round(gen_lat["resp_p95_ms"], 2) if gen_lat["resp_p95_ms"] is not None else None,
            "unit": "ms",
        },
        "session_ready_latency": {
            "count": int(row["ready_sample_count"] or 0),
            "p50_ms": round(row["ready_p50_ms"], 2) if row["ready_p50_ms"] is not None else None,
            "p95_ms": round(row["ready_p95_ms"], 2) if row["ready_p95_ms"] is not None else None,
            "unit": "ms",
        },
        "activity": [
            {
                "bucket": r["bucket_at"].isoformat(),
                "sessions": r["sessions"],
                "completed": r["completed"],
                "failed": r["failed"],
            }
            for r in activity_rows
        ],
    }


@router.get("/latency")
async def get_analytics_latency(
    request: Request,
    range_key: str = Query(default="30d", alias="range"),
    agent_id: uuid.UUID | None = Query(default=None),
    user: AuthenticatedUser = Depends(get_current_user),
) -> dict[str, Any]:
    db = _get_db(request)
    start_dt, end_dt = _resolve_window(range_key, None, None)
    agent_sql, agent_params = _agent_clause(agent_id, "vs")
    params: dict[str, Any] = {"uid": user.user_id, "start_dt": start_dt, "end_dt": end_dt, **agent_params}

    async with db.session_factory()() as sess:
        async with sess.begin():
            await set_transaction_identity(sess, user.user_id)
            gen_rows = (
                await sess.execute(
                    text(
                        f"""
                        SELECT vg.turn_category, vg.latency_metrics
                        FROM voice_generations vg
                        JOIN voice_sessions vs ON vs.id = vg.session_id
                        JOIN organizations o ON o.id = vs.organization_id
                        WHERE o.owner_id = :uid
                          AND vg.completion_status = 'completed'
                          AND vs.started_at >= :start_dt
                          AND vs.started_at <= :end_dt
                          {agent_sql}
                        ORDER BY vg.created_at DESC
                        LIMIT 2000
                        """
                    ),
                    params,
                )
            ).mappings().all()

            rag_rows = (
                await sess.execute(
                    text(
                        f"""
                        SELECT re.embedding_ms, re.vector_search_ms, re.fts_search_ms, re.total_ms
                        FROM voice_retrieval_events re
                        JOIN voice_sessions vs ON vs.id = re.session_id
                        JOIN organizations o ON o.id = vs.organization_id
                        WHERE o.owner_id = :uid
                          AND re.status = 'completed'
                          AND vs.started_at >= :start_dt
                          AND vs.started_at <= :end_dt
                          {agent_sql}
                        LIMIT 2000
                        """
                    ),
                    params,
                )
            ).mappings().all()

            tool_rows = (
                await sess.execute(
                    text(
                        f"""
                        SELECT te.auth_duration_ms, te.execution_duration_ms
                        FROM voice_tool_events te
                        JOIN voice_sessions vs ON vs.id = te.session_id
                        JOIN organizations o ON o.id = vs.organization_id
                        WHERE o.owner_id = :uid
                          AND vs.started_at >= :start_dt
                          AND vs.started_at <= :end_dt
                          {agent_sql}
                        LIMIT 2000
                        """
                    ),
                    params,
                )
            ).mappings().all()

    def _extract(rows: list[Any], key: str) -> list[float | None]:
        return [
            (r["latency_metrics"] or {}).get(key)
            for r in rows
        ]

    by_category: dict[str, list[float | None]] = {}
    for r in gen_rows:
        cat = r["turn_category"] or "ordinary"
        by_category.setdefault(cat, []).append((r["latency_metrics"] or {}).get("turn_commit_to_first_audio_ms"))

    return {
        "window": {"start": start_dt.isoformat(), "end": end_dt.isoformat(), "range": range_key},
        "overall": {
            "llm_ttft_ms": summarize_latency(_extract(gen_rows, "llm_ttft_ms")),
            "tts_ttfb_ms": summarize_latency(_extract(gen_rows, "tts_ttfb_ms")),
            "turn_commit_to_first_audio_ms": summarize_latency(_extract(gen_rows, "turn_commit_to_first_audio_ms")),
            "vad_stop_to_first_audio_sent_ms": summarize_latency(
                _extract(gen_rows, "vad_stop_to_first_audio_sent_ms"),
                unavailable_reason="vad_stop_not_available",
            ),
            "rag_total_ms": summarize_latency([r["total_ms"] for r in rag_rows]),
            "rag_embedding_ms": summarize_latency([r["embedding_ms"] for r in rag_rows]),
            "rag_vector_ms": summarize_latency([r["vector_search_ms"] for r in rag_rows]),
            "rag_fts_ms": summarize_latency([r["fts_search_ms"] for r in rag_rows]),
            "tool_auth_ms": summarize_latency([r["auth_duration_ms"] for r in tool_rows]),
            "tool_execution_ms": summarize_latency([r["execution_duration_ms"] for r in tool_rows]),
        },
        "by_category": {
            cat: summarize_latency(vals) for cat, vals in sorted(by_category.items())
        },
    }


@router.get("/agents")
async def get_analytics_agents(
    request: Request,
    range_key: str = Query(default="30d", alias="range"),
    user: AuthenticatedUser = Depends(get_current_user),
) -> list[dict[str, Any]]:
    db = _get_db(request)
    start_dt, end_dt = _resolve_window(range_key, None, None)
    async with db.session_factory()() as sess:
        async with sess.begin():
            await set_transaction_identity(sess, user.user_id)
            rows = (
                await sess.execute(
                    text(
                        """
                        SELECT
                            vs.agent_id,
                            MAX(vs.agent_name_snapshot) AS agent_name,
                            COUNT(*)::int AS total_sessions,
                            COUNT(*) FILTER (WHERE vs.status = 'completed')::int AS completed_sessions,
                            COUNT(*) FILTER (WHERE vs.status = 'failed')::int AS failed_sessions,
                            AVG(vs.duration_ms)::float AS avg_duration_ms,
                            COALESCE(SUM(vs.total_user_turns), 0)::int AS total_turns,
                            COALESCE(SUM(vs.rag_query_count), 0)::int AS rag_queries,
                            COALESCE(SUM(vs.tool_execution_count), 0)::int AS tool_executions,
                            COALESCE(SUM(vs.confirmed_interruptions), 0)::int AS confirmed_interruptions
                        FROM voice_sessions vs
                        JOIN organizations o ON o.id = vs.organization_id
                        WHERE o.owner_id = :uid
                          AND vs.started_at >= :start_dt
                          AND vs.started_at <= :end_dt
                        GROUP BY vs.agent_id
                        ORDER BY total_sessions DESC
                        """
                    ),
                    {"uid": user.user_id, "start_dt": start_dt, "end_dt": end_dt},
                )
            ).mappings().all()

    return [
        {
            "agent_id": str(r["agent_id"]) if r["agent_id"] else None,
            "agent_name": r["agent_name"],
            "total_sessions": r["total_sessions"],
            "completed_sessions": r["completed_sessions"],
            "failed_sessions": r["failed_sessions"],
            "completion_rate": round(r["completed_sessions"] / r["total_sessions"], 4) if r["total_sessions"] > 0 else None,
            "avg_duration_ms": round(r["avg_duration_ms"], 1) if r["avg_duration_ms"] is not None else None,
            "total_turns": r["total_turns"],
            "rag_queries": r["rag_queries"],
            "tool_executions": r["tool_executions"],
            "confirmed_interruptions": r["confirmed_interruptions"],
        }
        for r in rows
    ]


@router.get("/tools")
async def get_analytics_tools(
    request: Request,
    range_key: str = Query(default="30d", alias="range"),
    agent_id: uuid.UUID | None = Query(default=None),
    user: AuthenticatedUser = Depends(get_current_user),
) -> list[dict[str, Any]]:
    db = _get_db(request)
    start_dt, end_dt = _resolve_window(range_key, None, None)
    agent_sql, agent_params = _agent_clause(agent_id, "vs")
    params: dict[str, Any] = {"uid": user.user_id, "start_dt": start_dt, "end_dt": end_dt, **agent_params}
    async with db.session_factory()() as sess:
        async with sess.begin():
            await set_transaction_identity(sess, user.user_id)
            rows = (
                await sess.execute(
                    text(
                        f"""
                        SELECT
                            te.tool_name,
                            COUNT(*)::int AS total_executions,
                            COUNT(*) FILTER (WHERE te.execution_status IN ('completed', 'booking_committed', 'idempotent_replay', 'confirmation_required'))::int AS succeeded,
                            COUNT(*) FILTER (WHERE te.execution_status IN ('failed', 'unauthorized', 'slot_conflict', 'outcome_unknown'))::int AS failed,
                            percentile_cont(0.5) WITHIN GROUP (ORDER BY te.execution_duration_ms)
                                FILTER (WHERE te.execution_duration_ms IS NOT NULL) AS p50_ms,
                            percentile_cont(0.95) WITHIN GROUP (ORDER BY te.execution_duration_ms)
                                FILTER (WHERE te.execution_duration_ms IS NOT NULL) AS p95_ms
                        FROM voice_tool_events te
                        JOIN voice_sessions vs ON vs.id = te.session_id
                        JOIN organizations o ON o.id = vs.organization_id
                        WHERE o.owner_id = :uid
                          AND vs.started_at >= :start_dt
                          AND vs.started_at <= :end_dt
                          {agent_sql}
                        GROUP BY te.tool_name
                        ORDER BY total_executions DESC
                        """
                    ),
                    params,
                )
            ).mappings().all()

    return [
        {
            "tool_name": r["tool_name"],
            "total_executions": r["total_executions"],
            "succeeded": r["succeeded"],
            "failed": r["failed"],
            "p50_ms": round(r["p50_ms"], 2) if r["p50_ms"] is not None else None,
            "p95_ms": round(r["p95_ms"], 2) if r["p95_ms"] is not None else None,
        }
        for r in rows
    ]


@router.get("/interruptions")
async def get_analytics_interruptions(
    request: Request,
    range_key: str = Query(default="30d", alias="range"),
    agent_id: uuid.UUID | None = Query(default=None),
    user: AuthenticatedUser = Depends(get_current_user),
) -> dict[str, Any]:
    db = _get_db(request)
    start_dt, end_dt = _resolve_window(range_key, None, None)
    agent_sql, agent_params = _agent_clause(agent_id, "vs")
    params: dict[str, Any] = {"uid": user.user_id, "start_dt": start_dt, "end_dt": end_dt, **agent_params}
    async with db.session_factory()() as sess:
        async with sess.begin():
            await set_transaction_identity(sess, user.user_id)
            row = (
                await sess.execute(
                    text(
                        f"""
                        SELECT
                            COUNT(*)::int AS total_candidates,
                            COUNT(*) FILTER (WHERE ie.decision = 'confirmed')::int AS confirmed,
                            COUNT(*) FILTER (WHERE ie.decision = 'recovered')::int AS recovered_pauses,
                            COUNT(*) FILTER (WHERE ie.decision = 'rejected')::int AS rejected,
                            COUNT(*) FILTER (WHERE ie.pause_requested)::int AS pauses_requested,
                            COUNT(*) FILTER (WHERE ie.pause_acknowledged)::int AS pauses_acknowledged,
                            percentile_cont(0.5) WITHIN GROUP (ORDER BY ie.cancellation_latency_ms)
                                FILTER (WHERE ie.cancellation_latency_ms IS NOT NULL) AS cancel_p50_ms,
                            percentile_cont(0.5) WITHIN GROUP (ORDER BY ie.recovery_latency_ms)
                                FILTER (WHERE ie.recovery_latency_ms IS NOT NULL) AS recovery_p50_ms
                        FROM voice_interruption_events ie
                        JOIN voice_sessions vs ON vs.id = ie.session_id
                        JOIN organizations o ON o.id = vs.organization_id
                        WHERE o.owner_id = :uid
                          AND vs.started_at >= :start_dt
                          AND vs.started_at <= :end_dt
                          {agent_sql}
                        """
                    ),
                    params,
                )
            ).mappings().one()

    return {
        "total_candidates": row["total_candidates"],
        "confirmed": row["confirmed"],
        "recovered_pauses": row["recovered_pauses"],
        "rejected": row["rejected"],
        "pauses_requested": row["pauses_requested"],
        "pauses_acknowledged": row["pauses_acknowledged"],
        "cancel_p50_ms": round(row["cancel_p50_ms"], 2) if row["cancel_p50_ms"] is not None else None,
        "recovery_p50_ms": round(row["recovery_p50_ms"], 2) if row["recovery_p50_ms"] is not None else None,
    }


@router.get("/knowledge")
async def get_analytics_knowledge(
    request: Request,
    range_key: str = Query(default="30d", alias="range"),
    agent_id: uuid.UUID | None = Query(default=None),
    user: AuthenticatedUser = Depends(get_current_user),
) -> dict[str, Any]:
    db = _get_db(request)
    start_dt, end_dt = _resolve_window(range_key, None, None)
    agent_sql, agent_params = _agent_clause(agent_id, "vs")
    params: dict[str, Any] = {"uid": user.user_id, "start_dt": start_dt, "end_dt": end_dt, **agent_params}
    async with db.session_factory()() as sess:
        async with sess.begin():
            await set_transaction_identity(sess, user.user_id)
            row = (
                await sess.execute(
                    text(
                        f"""
                        SELECT
                            COUNT(*)::int AS total_events,
                            COUNT(*) FILTER (WHERE re.status = 'completed')::int AS completed,
                            COUNT(*) FILTER (WHERE re.status = 'skipped')::int AS skipped,
                            COUNT(*) FILTER (WHERE re.status = 'cancelled')::int AS cancelled,
                            COUNT(*) FILTER (WHERE re.status IN ('failed', 'timeout'))::int AS failed,
                            COUNT(*) FILTER (WHERE re.evidence_status = 'sufficient')::int AS sufficient,
                            COUNT(*) FILTER (WHERE re.evidence_status = 'weak')::int AS weak,
                            COUNT(*) FILTER (WHERE re.evidence_status = 'insufficient')::int AS insufficient,
                            percentile_cont(0.5) WITHIN GROUP (ORDER BY re.total_ms)
                                FILTER (WHERE re.status = 'completed' AND re.total_ms IS NOT NULL) AS total_p50_ms,
                            percentile_cont(0.95) WITHIN GROUP (ORDER BY re.total_ms)
                                FILTER (WHERE re.status = 'completed' AND re.total_ms IS NOT NULL) AS total_p95_ms
                        FROM voice_retrieval_events re
                        JOIN voice_sessions vs ON vs.id = re.session_id
                        JOIN organizations o ON o.id = vs.organization_id
                        WHERE o.owner_id = :uid
                          AND vs.started_at >= :start_dt
                          AND vs.started_at <= :end_dt
                          {agent_sql}
                        """
                    ),
                    params,
                )
            ).mappings().one()

    return {
        "total_events": row["total_events"],
        "completed": row["completed"],
        "skipped": row["skipped"],
        "cancelled": row["cancelled"],
        "failed": row["failed"],
        "evidence": {
            "sufficient": row["sufficient"],
            "weak": row["weak"],
            "insufficient": row["insufficient"],
        },
        "total_p50_ms": round(row["total_p50_ms"], 2) if row["total_p50_ms"] is not None else None,
        "total_p95_ms": round(row["total_p95_ms"], 2) if row["total_p95_ms"] is not None else None,
    }
