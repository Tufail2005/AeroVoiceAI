"""Milestone 7.3.1 — Live Booking Correctness & Conversation State Stabilization tests.

Covers every defect exposed by live session f25fd07b35774f4b8dfd4f1ea139a712:
- P0: Patient correction immediately invalidates confirmation & forces new revision.
- P0: Caller vs patient separation (no hardcoded names).
- P0: Continued speech blocks early affirmative confirmation (Pipecat event ordering).
- P0: Booking transaction decoupled from interruption + reconciliation without double booking.
- P1: RAG routing fixes + independent third-person / beneficiary / mixed-intent holdout.
- P1: History trimming preserves assistant tool_calls + tool result pairs.
- P1: retrieval_completed strips document titles/excerpts from normal app logs.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pipecat.frames.frames import (
    Frame,
    LLMContextFrame,
    OutputTransportMessageUrgentFrame,
    TranscriptionFrame,
    TTSSpeakFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection

from app.tools.confirmation import (
    OfferedSlot,
    SessionToolMemory,
    classify_confirmation_intent,
    detect_beneficiary_from_utterance,
    extract_caller_intro_name,
    is_patient_or_beneficiary_correction,
)
from app.tools.dental import prepare_appointment_booking
from app.tools.execution import ToolExecutor
from app.tools.schemas import PrepareAppointmentBookingInput
from app.voice.metrics import SessionMetrics
from app.voice.pipeline import (
    TranscriptSpeechTimeoutStopStrategy,
    _PreLLMEventProcessor,
    trim_conversation_context,
)
from app.voice.routing import route_utterance


def _make_slot(option: int = 1, time_label: str = "2:00 PM", service: str = "General consultation") -> OfferedSlot:
    starts = datetime.now(tz=UTC) + timedelta(days=1, hours=option)
    return OfferedSlot(
        option=option,
        slot_id=str(uuid.uuid4()),
        provider_name="Dr. Rao",
        service_name=service,
        starts_at=starts,
        ends_at=starts + timedelta(minutes=30),
        local_date="Tuesday, 29 December",
        local_time=time_label,
    )


def _make_memory() -> SessionToolMemory:
    return SessionToolMemory(
        session_id="sess-731",
        user_id=str(uuid.uuid4()),
        organization_id=str(uuid.uuid4()),
        agent_id=str(uuid.uuid4()),
        confirmation_ttl_seconds=120,
    )


def _verified_proposal(mem: SessionToolMemory, *, customer_name: str, gen_id: int = 10) -> Any:
    slot = _make_slot()
    mem.set_recent_slots([slot])
    mem.set_presented_slots([slot])
    pending = mem.create_pending_confirmation(
        originating_turn_id=1,
        slot=slot,
        service_name="General consultation",
        customer_name=customer_name,
    )
    pending.mark_summary_queued(gen_id)
    assert pending.mark_summary_tx_completed(gen_id)
    ok, reason = pending.mark_summary_playback_verified(gen_id, session_id=mem.session_id)
    assert ok and reason is None
    return pending


def _make_pre_llm(mem: SessionToolMemory, metrics: SessionMetrics, *, context: LLMContext | None = None) -> tuple[_PreLLMEventProcessor, list[Frame], Any]:
    ctx = context or LLMContext(messages=[{"role": "system", "content": "You are Sarah."}])
    tool_exec = MagicMock()
    tool_exec.memory = mem
    tool_exec.execute_confirmed_booking = AsyncMock(
        return_value={"status": "booked", "booking_reference": "AV-TEST12", "message": "Booked."}
    )
    proc = _PreLLMEventProcessor(
        session_id=mem.session_id,
        session_metrics=metrics,
        context=ctx,
        tool_executor=tool_exec,
        enabled_tools={"check_appointment_availability", "prepare_appointment_booking"},
        has_ready_documents=True,
    )
    pushed: list[Frame] = []

    async def _capture(frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
        pushed.append(frame)

    proc.push_frame = _capture  # type: ignore[method-assign]
    return proc, pushed, tool_exec


# ---------------------------------------------------------------------------
# 1. Caller vs Patient separation & beneficiary detection (generic)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("text", "expected_kind", "expected_name"),
    [
        ("My friend Ashish is experiencing tooth pain.", "other", "Ashish"),
        ("My father is having tooth pain.", "other", None),
        ("My mother needs a cleaning.", "other", None),
        ("My brother broke a tooth.", "other", None),
        ("My wife is feeling severe pain.", "other", None),
        ("My husband has a swollen gum.", "other", None),
        ("My son is hurting.", "other", None),
        ("My daughter needs a checkup.", "other", None),
        ("Book it for someone else.", "other", None),
        ("It is for him.", "other", None),
        ("Put it under her.", "other", None),
        ("Book it for Ashish.", "other", "Ashish"),
        ("Confirm it, but it is for Ashish, not for me.", "other", "Ashish"),
        ("Confirm it, but it for us is not for me.", "other", None),
        ("Appointment is for assist, not for me.", "other", "Assist"),
        ("Actually, it is not for me.", "other", None),
        ("Actually, it is for me.", "self", None),
        ("Book it for me.", "self", None),
    ],
)
def test_beneficiary_detection_generic(text: str, expected_kind: str, expected_name: str | None) -> None:
    kind, name = detect_beneficiary_from_utterance(text)
    assert kind == expected_kind
    if expected_name is not None:
        assert name == expected_name


def test_patient_correction_detection_and_confirmation_intent() -> None:
    correction_cases = [
        "Book it for Ashish.",
        "Confirm it for someone else.",
        "Confirm it, but it is for my friend.",
        "Actually, it is not for me.",
        "Change the patient's name.",
        "Yes, but change the name.",
        "Yeah, actually wait.",
        "Yes, I meant tomorrow.",
        "Yes, but I have one question.",
    ]
    for phrase in correction_cases:
        assert classify_confirmation_intent(phrase, is_final=True) == "change_details", phrase

    assert classify_confirmation_intent("Yes, no, sorry.", is_final=True) == "decline"
    assert classify_confirmation_intent("Yeah, don't book it.", is_final=True) == "decline"
    assert is_patient_or_beneficiary_correction("Book it for Ashish.")
    assert is_patient_or_beneficiary_correction("Change the patient's name.")
    assert is_patient_or_beneficiary_correction("Actually, it is not for me.")


def test_caller_and_patient_stay_distinct_in_prepare_booking() -> None:
    """When caller Rahul mentioned a friend Ashish, preparing with caller's name must clarify."""
    mem = _make_memory()
    mem.record_caller_name("Rahul")
    mem.beneficiary_candidate = "other"
    mem.patient_candidate = "Ashish"
    slot = _make_slot()
    mem.set_recent_slots([slot])
    mem.set_presented_slots([slot])
    mem.select_slot(slot)

    fake_row = MagicMock()
    fake_row.id = uuid.UUID(slot.slot_id)
    fake_row.provider_name = slot.provider_name
    fake_row.service_name = slot.service_name
    fake_row.starts_at = slot.starts_at
    fake_row.ends_at = slot.ends_at

    session = AsyncMock()
    res_obj = MagicMock()
    res_obj.scalar_one_or_none.return_value = fake_row
    session.execute.return_value = res_obj

    async def _run() -> dict[str, Any]:
        return await prepare_appointment_booking(
            session,
            user_id=uuid.UUID(mem.user_id),
            organization_id=uuid.UUID(mem.organization_id),
            agent_id=uuid.UUID(mem.agent_id),
            turn_id=3,
            args=PrepareAppointmentBookingInput(customer_name="Rahul"),
            memory=mem,
            set_identity=False,
        )

    out = asyncio.run(_run())
    assert out["status"] == "missing_customer_name"
    assert "Ashish" in out["message"]
    assert "or for you" in out["message"]
    assert mem.pending_booking is None
    assert mem.caller_name == "Rahul"
    assert mem.selected_slot_id == slot.slot_id


# ---------------------------------------------------------------------------
# 2. Patient correction immediately invalidates confirmation & blocks stale rev
# ---------------------------------------------------------------------------

def test_patient_correction_invalidates_pending_confirmation_before_llm() -> None:
    mem = _make_memory()
    mem.record_caller_name("Tufel Ahmed")
    pending = _verified_proposal(mem, customer_name="Tufel Ahmed", gen_id=10)
    rev1_id = pending.confirmation_id
    metrics = SessionMetrics(session_id=mem.session_id)
    ctx = LLMContext(messages=[{"role": "system", "content": "You are Sarah."}])
    ctx.add_message({"role": "user", "content": "Book it for Ashish."})
    proc, pushed, tool_exec = _make_pre_llm(mem, metrics, context=ctx)

    asyncio.run(proc.process_frame(LLMContextFrame(context=ctx), FrameDirection.DOWNSTREAM))

    # Old proposal revision=1 MUST be invalidated immediately; slot preserved; LLM receives corrected context.
    assert pending.state == "declined"
    assert pending.summary_delivered is False
    assert mem.active_confirmation() is None
    assert mem.caller_name == "Tufel Ahmed"
    assert mem.patient_name == "Ashish"
    assert mem.beneficiary == "other"
    assert mem.selected_slot_id == pending.selected_slot_id
    tool_exec.execute_confirmed_booking.assert_not_awaited()
    assert any(isinstance(f, OutputTransportMessageUrgentFrame) and f.message.get("tool_call_id") == rev1_id for f in pushed)
    assert any(isinstance(f, LLMContextFrame) for f in pushed)

    # A subsequent bare "Yeah." MUST NOT execute the invalidated proposal.
    ctx.add_message({"role": "user", "content": "Yeah."})
    asyncio.run(proc.process_frame(LLMContextFrame(context=ctx), FrameDirection.DOWNSTREAM))
    tool_exec.execute_confirmed_booking.assert_not_awaited()


def test_uncertain_patient_correction_blocks_booking_and_clarifies() -> None:
    mem = _make_memory()
    mem.record_caller_name("Tufel Ahmed")
    pending = _verified_proposal(mem, customer_name="Tufel Ahmed", gen_id=10)
    metrics = SessionMetrics(session_id=mem.session_id)
    ctx = LLMContext(messages=[{"role": "system", "content": "You are Sarah."}])
    ctx.add_message({"role": "user", "content": "Confirm it, but it for us is not for me."})
    proc, pushed, tool_exec = _make_pre_llm(mem, metrics, context=ctx)

    asyncio.run(proc.process_frame(LLMContextFrame(context=ctx), FrameDirection.DOWNSTREAM))

    assert pending.state == "declined"
    assert mem.patient_unresolved is True
    assert mem.beneficiary == "other"
    assert mem.selected_slot_id == pending.selected_slot_id
    tool_exec.execute_confirmed_booking.assert_not_awaited()
    spoken = [f.text for f in pushed if isinstance(f, TTSSpeakFrame)]
    assert spoken and "patient's name" in spoken[0].lower()


def test_stale_proposal_revision_rejected_at_execution_boundary() -> None:
    mem = _make_memory()
    p1 = _verified_proposal(mem, customer_name="Tufel Ahmed", gen_id=10)
    assert p1.proposal_revision == 1
    p2 = mem.create_pending_confirmation(
        originating_turn_id=2,
        slot=_make_slot(),
        service_name="General consultation",
        customer_name="Ashish",
    )
    p2.mark_summary_queued(12)
    p2.mark_summary_tx_completed(12)
    p2.mark_summary_playback_verified(12, session_id=mem.session_id)
    assert p2.proposal_revision == 2

    ok, reason = p2.can_confirm(expected_revision=1)
    assert not ok and reason == "stale_proposal_revision"
    ok2, reason2 = p2.can_confirm(expected_revision=2)
    assert ok2 and reason2 is None

    db = MagicMock()
    db.session_factory = MagicMock()
    metrics = SessionMetrics(session_id=mem.session_id)
    executor = ToolExecutor(
        db=db,
        user_id=uuid.UUID(mem.user_id),
        organization_id=uuid.UUID(mem.organization_id),
        agent_id=uuid.UUID(mem.agent_id),
        enabled_tools={"prepare_appointment_booking"},
        memory=mem,
        metrics=metrics,
    )
    res = asyncio.run(executor.execute_confirmed_booking(turn_id=4, generation_id=13, expected_revision=1))
    assert res["status"] == "stale_proposal_revision"
    db.session_factory.assert_not_called()


# ---------------------------------------------------------------------------
# 3. Continued speech must block early confirmation (live event sequence)
# ---------------------------------------------------------------------------

def test_continued_speech_blocks_early_affirmative_execution() -> None:
    mem = _make_memory()
    pending = _verified_proposal(mem, customer_name="Tufel Ahmed", gen_id=10)
    metrics = SessionMetrics(session_id=mem.session_id)
    ctx = LLMContext(messages=[{"role": "system", "content": "You are Sarah."}])
    proc, pushed, tool_exec = _make_pre_llm(mem, metrics, context=ctx)

    # Simulate exact live event order:
    # segment 1 transcript ("Yeah.") arrived, THEN segment 2 VAD started without final transcript yet.
    mem.last_final_transcript_at = 100.0
    mem.last_vad_start_at = 100.2
    mem.confirmation_pending_speech_segment = True

    ctx.add_message({"role": "user", "content": "Yeah."})
    asyncio.run(proc.process_frame(LLMContextFrame(context=ctx), FrameDirection.DOWNSTREAM))

    tool_exec.execute_confirmed_booking.assert_not_awaited()
    assert pending.state == "awaiting_confirmation"
    spoken = [f.text for f in pushed if isinstance(f, TTSSpeakFrame)]
    assert spoken and "didn't confirm yet" in spoken[0].lower()


def test_stop_strategy_waits_for_resumed_segment_transcript() -> None:
    async def _run() -> None:
        strategy = TranscriptSpeechTimeoutStopStrategy(user_speech_timeout=0.05)
        stopped_events: list[float] = []

        async def _report() -> None:
            stopped_events.append(time.perf_counter())

        strategy.report_user_turn_stopped = _report  # type: ignore[method-assign]

        class _FakeTM:
            def create_task(self, coro: Any, name: str) -> asyncio.Task[Any]:
                return asyncio.create_task(coro)

            async def cancel_task(self, task: asyncio.Task[Any]) -> None:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

        strategy._task_manager = _FakeTM()  # type: ignore[assignment]

        # Segment 1 starts and stops; segment 2 starts immediately before "Yeah." arrives.
        await strategy._handle_vad_user_started_speaking(VADUserStartedSpeakingFrame())
        await strategy._handle_vad_user_stopped_speaking(VADUserStoppedSpeakingFrame())
        await strategy._handle_vad_user_started_speaking(VADUserStartedSpeakingFrame())
        await strategy._handle_transcription(TranscriptionFrame(text="Yeah.", user_id="u", timestamp=""))
        # Segment 2 stops before its own final transcript arrives.
        await strategy._handle_vad_user_stopped_speaking(VADUserStoppedSpeakingFrame())
        await asyncio.sleep(0.20)
        # Must NOT have committed early after only 200ms!
        assert stopped_events == []
        # Cancel lingering timer cleanly.
        await strategy._cancel_all_tasks()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 4. Booking transaction interruption decoupling & reconciliation
# ---------------------------------------------------------------------------

def test_booking_transaction_survives_frame_interruption_and_prevents_duplicates() -> None:
    mem = _make_memory()
    pending = _verified_proposal(mem, customer_name="Ashish", gen_id=12)
    metrics = SessionMetrics(session_id=mem.session_id)
    committed = asyncio.Event()
    call_count = 0

    @asynccontextmanager
    async def _fake_session_ctx():
        s = AsyncMock()
        s.begin = lambda: _NoopAsyncCM()
        yield s

    class _NoopAsyncCM:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

    fake_db = MagicMock()
    fake_db.session_factory.return_value = _fake_session_ctx

    executor = ToolExecutor(
        db=fake_db,
        user_id=uuid.UUID(mem.user_id),
        organization_id=uuid.UUID(mem.organization_id),
        agent_id=uuid.UUID(mem.agent_id),
        enabled_tools={"prepare_appointment_booking"},
        memory=mem,
        metrics=metrics,
    )

    async def _slow_book(*args: Any, **kwargs: Any) -> dict[str, Any]:
        nonlocal call_count
        call_count += 1
        await asyncio.sleep(0.12)
        pending.state = "completed"
        pending.booking_reference = "AV-ONCE99"
        committed.set()
        return {
            "status": "booked",
            "booking_reference": "AV-ONCE99",
            "message": "Your appointment is confirmed.",
            "summary": "Reference: AV-ONCE99",
        }

    async def _run() -> None:
        with patch("app.tools.execution.book_appointment_transactional", side_effect=_slow_book):
            task = asyncio.create_task(
                executor.execute_confirmed_booking(
                    turn_id=5, generation_id=14, expected_revision=pending.proposal_revision
                )
            )
            await asyncio.sleep(0.03)
            # Simulate Pipecat interrupting the waiting frame processor mid-transaction.
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

            # A duplicate confirmation while tx_task is still running MUST be rejected.
            dup = await executor.execute_confirmed_booking(
                turn_id=6, generation_id=15, expected_revision=pending.proposal_revision
            )
            assert dup["status"] == "already_executing"

            # Graceful session cleanup waits for the owned durable booking task.
            await executor.wait_for_pending_bookings(timeout_seconds=2.0)

        assert committed.is_set()
        assert call_count == 1
        assert pending.state == "completed"
        assert pending.booking_reference == "AV-ONCE99"
        assert executor.active_booking_count == 0

    asyncio.run(_run())


def test_ambiguous_commit_reconciles_via_idempotency_without_double_booking() -> None:
    mem = _make_memory()
    pending = _verified_proposal(mem, customer_name="Ashish", gen_id=12)
    metrics = SessionMetrics(session_id=mem.session_id)

    class _NoopAsyncCM:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

    @asynccontextmanager
    async def _fake_session_ctx():
        s = AsyncMock()
        s.begin = lambda: _NoopAsyncCM()
        yield s

    fake_db = MagicMock()
    fake_db.session_factory.return_value = _fake_session_ctx
    executor = ToolExecutor(
        db=fake_db,
        user_id=uuid.UUID(mem.user_id),
        organization_id=uuid.UUID(mem.organization_id),
        agent_id=uuid.UUID(mem.agent_id),
        enabled_tools={"prepare_appointment_booking"},
        memory=mem,
        metrics=metrics,
    )

    existing_appt = MagicMock()
    existing_appt.booking_reference = "AV-RECON1"

    async def _run() -> dict[str, Any]:
        with (
            patch("app.tools.execution.book_appointment_transactional", side_effect=ConnectionResetError("lost commit response")),
            patch("app.tools.execution.lookup_booking_by_idempotency_key", return_value=existing_appt),
        ):
            return await executor.execute_confirmed_booking(
                turn_id=5, generation_id=14, expected_revision=pending.proposal_revision
            )

    res = asyncio.run(_run())
    assert res["status"] == "booked"
    assert res["reused_idempotent"] is True
    assert res["booking_reference"] == "AV-RECON1"
    assert pending.state == "completed"


def test_unknown_outcome_prevents_retry() -> None:
    mem = _make_memory()
    pending = _verified_proposal(mem, customer_name="Ashish", gen_id=12)
    metrics = SessionMetrics(session_id=mem.session_id)

    class _NoopAsyncCM:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

    @asynccontextmanager
    async def _fake_session_ctx():
        s = AsyncMock()
        s.begin = lambda: _NoopAsyncCM()
        yield s

    fake_db = MagicMock()
    fake_db.session_factory.return_value = _fake_session_ctx
    executor = ToolExecutor(
        db=fake_db,
        user_id=uuid.UUID(mem.user_id),
        organization_id=uuid.UUID(mem.organization_id),
        agent_id=uuid.UUID(mem.agent_id),
        enabled_tools={"prepare_appointment_booking"},
        memory=mem,
        metrics=metrics,
    )

    async def _run() -> tuple[dict[str, Any], dict[str, Any]]:
        with (
            patch("app.tools.execution.book_appointment_transactional", side_effect=TimeoutError("db timeout")),
            patch("app.tools.execution.lookup_booking_by_idempotency_key", return_value=None),
        ):
            first = await executor.execute_confirmed_booking(turn_id=5, generation_id=14)
            second = await executor.execute_confirmed_booking(turn_id=6, generation_id=15)
            return first, second

    first, second = asyncio.run(_run())
    assert first["status"] == "outcome_unknown"
    assert pending.state == "outcome_unknown"
    assert second["status"] == "no_pending_confirmation"


# ---------------------------------------------------------------------------
# 5. RAG routing fixes + independent holdout
# ---------------------------------------------------------------------------

DENTAL_TOOLS = {"check_appointment_availability", "prepare_appointment_booking"}


@pytest.mark.parametrize(
    ("text", "has_pending", "expected_retrieve"),
    [
        # Three observed live failures:
        ("My friend Ashish is experiencing tooth pain.", False, False),
        ("Confirm it, but it for us is not for me.", True, False),
        ("In this conversation.", False, False),
        # Independent third-person / beneficiary / noisy STT holdout:
        ("My sister Maya is feeling jaw pain.", False, False),
        ("My colleague is suffering from a toothache.", False, False),
        ("He broke his tooth yesterday.", False, False),
        ("Book it for someone else, not for me.", True, False),
        ("Actually, appointment is for my father, not for me.", True, False),
        # Genuine knowledge questions MUST preserve retrieval:
        ("My friend has tooth pain. How much is a consultation?", False, True),
        ("Does insurance cover treatment for my father?", False, True),
        ("What is your cancellation policy?", False, True),
        ("Can I book for someone else under your clinic policy?", False, True),
        ("What is the cost of an X-ray?", False, True),
    ],
)
def test_routing_m7_3_1_and_holdout(text: str, has_pending: bool, expected_retrieve: bool) -> None:
    dec = route_utterance(
        text,
        is_final=True,
        has_ready_documents=True,
        enabled_tools=DENTAL_TOOLS,
        has_pending_booking=has_pending,
    )
    assert dec.should_retrieve is expected_retrieve, (text, dec)
    assert dec.terminate_call is False


# ---------------------------------------------------------------------------
# 6. Tool history orphan prevention
# ---------------------------------------------------------------------------

def test_trim_conversation_context_preserves_tool_pairs() -> None:
    ctx = LLMContext(messages=[{"role": "system", "content": "sys"}])
    # Add 12 messages where index -10 lands directly on a tool result message.
    for i in range(4):
        ctx.add_message({"role": "user", "content": f"u{i}"})
        ctx.add_message(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": f"tc_{i}", "type": "function", "function": {"name": "f", "arguments": "{}"}}],
            }
        )
        ctx.add_message({"role": "tool", "tool_call_id": f"tc_{i}", "content": '{"status":"ok"}'})
    trim_conversation_context(ctx, max_history_messages=10)
    msgs = [m for m in ctx.get_messages() if m.get("role") != "system"]
    assert msgs[0]["role"] != "tool"
    seen_tc_ids: set[str] = set()
    for m in msgs:
        if m.get("role") == "assistant" and m.get("tool_calls"):
            for tc in m["tool_calls"]:
                seen_tc_ids.add(tc["id"])
        elif m.get("role") == "tool":
            assert m["tool_call_id"] in seen_tc_ids


# ---------------------------------------------------------------------------
# 7. retrieval_completed log privacy (no excerpts/titles in app logs)
# ---------------------------------------------------------------------------

def test_retrieval_completed_strips_excerpts_from_normal_logs(caplog: pytest.LogCaptureFixture) -> None:
    telemetry = MagicMock()
    metrics = SessionMetrics(session_id="sess-priv", diagnostic_logs=False, telemetry=telemetry)
    sources = [
        {
            "source_id": "S1",
            "document_id": "doc-1",
            "document_title": "SECRET_CLINIC_PRICE_SHEET",
            "page_start": 2,
            "page_end": 2,
            "excerpt": "CONFIDENTIAL_EXCERPT_DO_NOT_LOG",
            "chunk_type": "table",
        }
    ]
    with caplog.at_level(logging.INFO, logger="app.voice.metrics"):
        metrics.log_event("retrieval_completed", turn_id=1, generation_id=1, sources=sources)

    assert len(caplog.records) == 1
    logged_sources = getattr(caplog.records[0], "sources", None)
    assert isinstance(logged_sources, list) and len(logged_sources) == 1
    assert "document_title" not in logged_sources[0]
    assert "excerpt" not in logged_sources[0]
    assert logged_sources[0]["source_id"] == "S1"
    # Authorized telemetry forwarding STILL receives full source metadata for frontend display.
    telemetry.record_retrieval.assert_called_once()
    forwarded_sources = telemetry.record_retrieval.call_args.kwargs["sources"]
    assert forwarded_sources[0]["document_title"] == "SECRET_CLINIC_PRICE_SHEET"
    assert forwarded_sources[0]["excerpt"] == "CONFIDENTIAL_EXCERPT_DO_NOT_LOG"
