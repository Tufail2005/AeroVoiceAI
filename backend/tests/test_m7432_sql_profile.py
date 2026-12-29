"""Baseline & post-optimization SQL lifecycle profiler for M7.4.3.2 Part 3.

Runs strictly against the guarded disposable PostgreSQL container created by:
    uv run python scripts/run_disposable_pg_tests.py -o addopts= tests/test_m7432_sql_profile.py -v -s

Measures exact sequential SQL statements, phase timings, local disposable PG latency,
and controlled ~157ms RTT simulation via an async TCP loopback relay (78.5ms each way).
"""

from __future__ import annotations

import asyncio
import json
import os
import socket
import time
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from pydantic import SecretStr
from sqlalchemy import event, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.config import Settings
from app.db.models import Agent, AgentTool, AppointmentSlot, Organization
from app.db.session import DatabaseManager, normalize_asyncpg_url
from app.tools.confirmation import OfferedSlot, SessionToolMemory
from app.tools.execution import ToolExecutor
from app.voice.metrics import SessionMetrics

_RUNTIME_URL = os.environ.get("M7422_TEST_RUNTIME_URL", "").strip()
_ADMIN_URL = os.environ.get("M7422_TEST_ADMIN_URL", "").strip()

pytestmark = [
    pytest.mark.postgres,
    pytest.mark.skipif(
        not (_RUNTIME_URL and _ADMIN_URL),
        reason="Run via scripts/run_disposable_pg_tests.py.",
    ),
]


class _RTTDelayRelay:
    """Async TCP loopback relay injecting symmetric one-way delay (half_rtt each way)."""

    def __init__(self, target_host: str, target_port: int, *, rtt_ms: float = 157.0) -> None:
        self._target_host = target_host
        self._target_port = target_port
        self._half_s = (rtt_ms / 2.0) / 1000.0
        self._server: asyncio.Server | None = None
        self.port: int = 0
        self._tasks: set[asyncio.Task[None]] = set()

    async def start(self) -> None:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            self.port = int(s.getsockname()[1])
        self._server = await asyncio.start_server(self._handle_client, "127.0.0.1", self.port)

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
        for t in list(self._tasks):
            t.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)

    async def _pipe(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            while True:
                data = await reader.read(65536)
                if not data:
                    break
                if self._half_s > 0:
                    await asyncio.sleep(self._half_s)
                writer.write(data)
                await writer.drain()
        except (ConnectionResetError, BrokenPipeError, asyncio.CancelledError):
            pass
        finally:
            try:
                writer.close()
            except Exception:
                pass

    async def _handle_client(
        self, client_reader: asyncio.StreamReader, client_writer: asyncio.StreamWriter
    ) -> None:
        try:
            up_reader, up_writer = await asyncio.open_connection(self._target_host, self._target_port)
        except Exception:
            client_writer.close()
            return
        t1 = asyncio.create_task(self._pipe(client_reader, up_writer))
        t2 = asyncio.create_task(self._pipe(up_reader, client_writer))
        self._tasks.update((t1, t2))
        try:
            await asyncio.gather(t1, t2, return_exceptions=True)
        finally:
            self._tasks.discard(t1)
            self._tasks.discard(t2)


def _rewrite_url_port(raw_url: str, new_port: int) -> str:
    from urllib.parse import urlsplit, urlunsplit

    p = urlsplit(raw_url)
    host = p.hostname or "127.0.0.1"
    auth = ""
    if p.username is not None:
        auth = p.username
        if p.password is not None:
            auth += f":{p.password}"
        auth += "@"
    return urlunsplit((p.scheme, f"{auth}{host}:{new_port}", p.path, p.query, ""))


def _extract_host_port(raw_url: str) -> tuple[str, int]:
    from urllib.parse import urlsplit

    p = urlsplit(raw_url)
    return (p.hostname or "127.0.0.1", int(p.port or 5432))


def _attach_sql_tracer(engine: Any, trace: list[tuple[str, float]]) -> None:
    """Record every SQL statement and its execution time in ms on the sync engine."""
    starts: dict[int, float] = {}

    @event.listens_for(engine.sync_engine, "before_cursor_execute")
    def _before(conn: Any, cursor: Any, statement: str, params: Any, ctx: Any, execmany: bool) -> None:
        starts[id(ctx)] = time.perf_counter()

    @event.listens_for(engine.sync_engine, "after_cursor_execute")
    def _after(conn: Any, cursor: Any, statement: str, params: Any, ctx: Any, execmany: bool) -> None:
        t0 = starts.pop(id(ctx), None)
        ms = round((time.perf_counter() - t0) * 1000.0, 2) if t0 is not None else 0.0
        one_line = " ".join(statement.split())
        if len(one_line) > 110:
            one_line = one_line[:107] + "..."
        trace.append((one_line, ms))


async def _seed() -> tuple[uuid.UUID, uuid.UUID, uuid.UUID, list[OfferedSlot]]:
    url, args = normalize_asyncpg_url(_ADMIN_URL)
    engine = create_async_engine(url, pool_size=2, max_overflow=0, connect_args=args)
    factory = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)
    user_id = uuid.uuid4()
    org_id = uuid.uuid4()
    agent_id = uuid.uuid4()
    base = datetime(2026, 12, 30, 5, 30, tzinfo=UTC)
    offered: list[OfferedSlot] = []
    async with factory() as s:
        async with s.begin():
            s.add(Organization(id=org_id, owner_id=user_id, name="Profile Clinic"))
            await s.flush()
            s.add(
                Agent(
                    id=agent_id,
                    organization_id=org_id,
                    name="Sarah",
                    system_prompt="Help.",
                    voice_id="aura-2-vesta-en",
                    is_active=True,
                )
            )
            await s.flush()
            for t in (
                "check_appointment_availability",
                "prepare_appointment_booking",
                "book_appointment",
                "cancel_appointment",
            ):
                s.add(AgentTool(organization_id=org_id, agent_id=agent_id, tool_name=t, enabled=True))
            for i in range(2):
                sid = uuid.uuid4()
                st = base + timedelta(hours=i)
                en = st + timedelta(minutes=30)
                s.add(
                    AppointmentSlot(
                        id=sid,
                        organization_id=org_id,
                        agent_id=agent_id,
                        provider_name="Dr. Priya Nair",
                        service_name="Dental cleaning",
                        starts_at=st,
                        ends_at=en,
                        is_active=True,
                    )
                )
                offered.append(
                    OfferedSlot(
                        option=i + 1,
                        slot_id=str(sid),
                        provider_name="Dr. Priya Nair",
                        service_name="Dental cleaning",
                        starts_at=st,
                        ends_at=en,
                        local_date="Wednesday, 30 December",
                        local_time="11:00 AM" if i == 0 else "12:00 PM",
                    )
                )
    await engine.dispose()
    return user_id, org_id, agent_id, offered


async def _profile_once(
    runtime_url: str,
    label: str,
    user_id: uuid.UUID,
    org_id: uuid.UUID,
    agent_id: uuid.UUID,
    offered: list[OfferedSlot],
) -> dict[str, Any]:
    settings = Settings(app_env="test", database_url=SecretStr(runtime_url), db_pool_size=2, db_max_overflow=0)
    db = DatabaseManager(settings)
    trace: list[tuple[str, float]] = []
    _attach_sql_tracer(db.engine, trace)

    # Warm connection pool first so we measure steady-state pooled calls (with pool_pre_ping=True).
    async with db.session_factory()() as s:
        await s.execute(text("SELECT 1"))
    t_ping0 = time.perf_counter()
    async with db.session_factory()() as s:
        await s.execute(text("SELECT 1"))
    ping_ms = round((time.perf_counter() - t_ping0) * 1000.0, 2)

    mem = SessionToolMemory(
        session_id=f"prof-{uuid.uuid4().hex[:6]}",
        user_id=str(user_id),
        organization_id=str(org_id),
        agent_id=str(agent_id),
    )
    base_metrics = SessionMetrics(session_id=mem.session_id)
    events: list[dict[str, Any]] = []

    class _CapturingMetrics:
        session_id = mem.session_id

        def log_event(self, ev: str, **kw: Any) -> None:
            events.append({"event": ev, **kw})
            base_metrics.log_event(ev, **kw)

        def __getattr__(self, name: str) -> Any:
            return getattr(base_metrics, name)

    metrics = _CapturingMetrics()

    exec_ = ToolExecutor(
        db=db,
        user_id=user_id,
        organization_id=org_id,
        agent_id=agent_id,
        enabled_tools={
            "check_appointment_availability",
            "prepare_appointment_booking",
            "book_appointment",
            "cancel_appointment",
        },
        memory=mem,
        metrics=metrics,
        tool_timeout_seconds=15.0,
    )

    results: dict[str, Any] = {"label": label, "ping_check_ms": ping_ms, "ops": {}}

    async def _measure(name: str, coro: Any) -> Any:
        trace.clear()
        events.clear()
        t0 = time.perf_counter()
        res = await coro
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        comp = next((e for e in events if e["event"].endswith("_completed")), {})
        results["ops"][name] = {
            "status": res.get("status"),
            "total_ms": total_ms,
            "tool_auth_ms": comp.get("tool_auth_ms"),
            "tool_db_ms": comp.get("tool_db_ms"),
            "sql_count": len(trace),
            "statements": [{"sql": sql, "ms": ms} for sql, ms in trace],
        }
        return res

    # 1. check_appointment_availability
    await _measure(
        "check_appointment_availability",
        exec_.execute_llm_tool(
            tool_name="check_appointment_availability",
            tool_call_id="c1",
            raw_arguments={"date_text": "2026-12-30"},
            turn_id=1,
            generation_id=1,
        ),
    )

    # 2. prepare_appointment_booking
    mem.set_presented_slots(offered, complete=True, intended=True)
    await _measure(
        "prepare_appointment_booking",
        exec_.execute_llm_tool(
            tool_name="prepare_appointment_booking",
            tool_call_id="c2",
            raw_arguments={"slot_option": 1, "customer_name": "Ashis"},
            turn_id=2,
            generation_id=2,
        ),
    )
    cfm = mem.active_confirmation()
    assert cfm is not None
    cfm.mark_summary_queued(2)
    cfm.mark_summary_tx_completed(2)
    cfm.mark_summary_playback_verified(2, session_id=mem.session_id)

    # 3. book_appointment
    booked = await _measure(
        "book_appointment",
        exec_.execute_confirmed_booking(turn_id=3, generation_id=3, expected_revision=cfm.proposal_revision),
    )
    assert booked["status"] == "booked"

    # 4. cancel_appointment preparation
    await _measure(
        "cancel_appointment_prepare",
        exec_.execute_llm_tool(
            tool_name="cancel_appointment",
            tool_call_id="c4",
            raw_arguments={"booking_reference": booked["booking_reference"]},
            turn_id=4,
            generation_id=4,
        ),
    )
    cxl = mem.active_cancellation()
    assert cxl is not None
    cxl.mark_summary_queued(4)
    cxl.mark_summary_tx_completed(4)
    cxl.mark_summary_playback_verified(4, session_id=mem.session_id)

    # 5. cancellation execution
    cancelled = await _measure(
        "cancel_appointment_execute",
        exec_.execute_confirmed_cancellation(turn_id=5, generation_id=5, expected_revision=cxl.proposal_revision),
    )
    assert cancelled["status"] == "cancelled"

    await db.dispose()
    return results


@pytest.mark.asyncio
async def test_profile_tool_sql_lifecycle_local_and_157ms_rtt() -> None:
    user_id, org_id, agent_id, offered = await _seed()

    local_report = await _profile_once(_RUNTIME_URL, "local_disposable_pg", user_id, org_id, agent_id, offered)

    # Start controlled ~157ms RTT loopback relay.
    host, port = _extract_host_port(_RUNTIME_URL)
    relay = _RTTDelayRelay(host, port, rtt_ms=157.0)
    await relay.start()
    try:
        sim_url = _rewrite_url_port(_RUNTIME_URL, relay.port)
        sim_report = await _profile_once(sim_url, "simulated_157ms_rtt", user_id, org_id, agent_id, offered)
    finally:
        await relay.stop()

    print("\n=== SQL LIFECYCLE PROFILE (JSON) ===")
    print(json.dumps({"local": local_report, "simulated_157ms": sim_report}, indent=2))
    assert local_report["ops"]["book_appointment"]["status"] == "booked"
    assert local_report["ops"]["cancel_appointment_execute"]["status"] == "cancelled"
