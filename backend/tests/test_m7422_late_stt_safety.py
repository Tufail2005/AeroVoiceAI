"""M7.4.2.2 — Late STT 8-second recovery safety tests.

Verifies that a recovered late transcript (arriving within 8 s of an
``empty_transcript`` abandonment) can NEVER:
1. Revive an expired booking approval.
2. Confirm an interrupted proposal.
3. Cancel an appointment after the approval expired.
4. Override a newer user correction.
5. Become an unrelated user turn when a new utterance started.
6. Execute a previously consumed action.
7. Revive an invalidated generation.
"""

from __future__ import annotations

import time
import uuid
from datetime import UTC, datetime, timedelta

from app.tools.confirmation import OfferedSlot, SessionToolMemory
from app.voice.metrics import SessionMetrics


def _make_setup() -> tuple[SessionMetrics, SessionToolMemory, OfferedSlot]:
    metrics = SessionMetrics(session_id="late-safety", vad_enabled=True)
    mem = SessionToolMemory(
        session_id="late-safety",
        user_id=str(uuid.uuid4()),
        organization_id=str(uuid.uuid4()),
        agent_id=str(uuid.uuid4()),
        confirmation_ttl_seconds=120,
    )
    starts = datetime(2026, 12, 29, 5, 30, tzinfo=UTC)
    slot = OfferedSlot(
        option=1,
        slot_id=str(uuid.uuid4()),
        provider_name="Dr. Priya Nair",
        service_name="Dental cleaning",
        starts_at=starts,
        ends_at=starts + timedelta(minutes=30),
        local_date="Tuesday, 29 December",
        local_time="11:00 AM",
    )
    return metrics, mem, slot


def _abandon_turn(m: SessionMetrics, *, reason: str = "empty_transcript") -> int:
    tid = m.start_user_turn()
    m.mark_vad_speech_started_raw(tid)
    m.mark_vad_speech_stopped_raw(tid)
    m.abandon_turn(tid, reason=reason)
    return tid


def test_1_late_transcript_cannot_revive_expired_booking_approval() -> None:
    m, mem, slot = _make_setup()
    cfm = mem.create_pending_confirmation(
        originating_turn_id=1, slot=slot, service_name=slot.service_name, customer_name="Asis"
    )
    cfm.mark_summary_queued(1)
    cfm.mark_summary_tx_completed(1)
    cfm.mark_summary_playback_verified(1, session_id=mem.session_id)
    cfm.expires_at = time.monotonic() - 1.0  # Expired before late transcript arrives.

    tid = _abandon_turn(m)
    recovered = m.mark_final_transcript()
    assert recovered == tid
    ok, reason = cfm.can_confirm()
    assert not ok and reason == "proposal_expired"
    assert mem.active_confirmation() is None


def test_2_late_transcript_cannot_confirm_interrupted_proposal() -> None:
    m, mem, slot = _make_setup()
    cfm = mem.create_pending_confirmation(
        originating_turn_id=1, slot=slot, service_name=slot.service_name, customer_name="Asis"
    )
    cfm.mark_summary_queued(10)
    # Interrupted before playback completion was verified.
    cfm.mark_summary_interrupted(10)

    _abandon_turn(m)
    m.mark_final_transcript()
    ok, reason = cfm.can_confirm()
    assert not ok and reason is not None


def test_3_late_transcript_cannot_cancel_after_approval_expired() -> None:
    m, mem, slot = _make_setup()
    cxl = mem.create_pending_cancellation(
        originating_turn_id=1,
        appointment_id=str(uuid.uuid4()),
        booking_reference="AV-EXP123",
        slot_id=slot.slot_id,
        provider_name=slot.provider_name,
        service_name=slot.service_name,
        customer_name="Asis",
        local_date=slot.local_date,
        local_time=slot.local_time,
        starts_at_iso=slot.starts_at.isoformat(),
    )
    cxl.mark_summary_queued(20)
    cxl.mark_summary_tx_completed(20)
    cxl.mark_summary_playback_verified(20, session_id=mem.session_id)
    cxl.expires_at = time.monotonic() - 0.5

    _abandon_turn(m)
    m.mark_final_transcript()
    ok, reason = cxl.can_confirm()
    assert not ok and reason == "proposal_expired"
    assert mem.active_cancellation() is None


def test_4_late_transcript_cannot_override_newer_user_correction() -> None:
    m, mem, slot = _make_setup()
    cfm = mem.create_pending_confirmation(
        originating_turn_id=1, slot=slot, service_name=slot.service_name, customer_name="Asis"
    )
    cfm.mark_summary_queued(1)
    cfm.mark_summary_tx_completed(1)
    cfm.mark_summary_playback_verified(1, session_id=mem.session_id)
    old_rev = cfm.proposal_revision

    # Newer user correction invalidates previous proposal.
    mem.invalidate_for_correction()
    _abandon_turn(m)
    m.mark_final_transcript()
    ok, reason = cfm.can_confirm(expected_revision=old_rev)
    assert not ok and reason is not None
    assert mem.active_confirmation() is None


def test_5_late_transcript_does_not_become_unrelated_new_turn_after_new_vad() -> None:
    m, _, _ = _make_setup()
    t1 = _abandon_turn(m)
    t2 = m.start_user_turn()
    m.mark_vad_speech_started_raw(t2)
    assigned = m.mark_final_transcript()
    assert assigned == t2
    assert assigned != t1


def test_6_late_transcript_cannot_execute_previously_consumed_action() -> None:
    m, mem, slot = _make_setup()
    cfm = mem.create_pending_confirmation(
        originating_turn_id=1, slot=slot, service_name=slot.service_name, customer_name="Asis"
    )
    cfm.mark_summary_queued(1)
    cfm.mark_summary_tx_completed(1)
    cfm.mark_summary_playback_verified(1, session_id=mem.session_id)
    cfm.state = "completed"  # Already consumed/executed.

    _abandon_turn(m)
    m.mark_final_transcript()
    ok, reason = cfm.can_confirm()
    assert not ok and reason is not None
    assert mem.active_confirmation() is None


def test_7_late_transcript_cannot_revive_invalidated_generation() -> None:
    m, _, _ = _make_setup()
    t1 = _abandon_turn(m)
    gen = m.start_generation(turn_id=t1)
    m.cancel_generation(gen.generation_id, interrupted=True)
    assert gen.is_terminal is True

    # Late transcript arrives after cancellation -> does not re-activate cancelled generation.
    m.mark_final_transcript()
    assert gen.is_terminal is True
    assert gen.state == "interrupted"


def test_8_recovery_window_expires_after_8_seconds() -> None:
    m, _, _ = _make_setup()
    t1 = _abandon_turn(m)
    # Simulate 9 seconds elapsed past abandonment.
    m._last_abandoned_at = time.perf_counter() - 9.0
    assigned = m.mark_final_transcript()
    assert assigned != t1
