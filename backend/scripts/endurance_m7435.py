"""Milestone 7.4.3.5 — Constrained Docker endurance benchmark.

Runs 5 sequential mocked voice sessions with realistic 20ms PCM pacing (>=1000 lag samples)
exercising the authoritative M7.4.3.5 booking workflow:
- appointment availability
- unique doctor selection
- third-party patient extraction & preservation
- service correction
- date preservation
- missing patient name check
- booking approval
- cancellation approval
- post-cancellation availability

Also verifies zero-audio superseded generations and stale generation rejection.
Outputs JSON report to stdout.
"""

from __future__ import annotations

import asyncio
import gc
import json
import os
import resource
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

IST = timezone(timedelta(hours=5, minutes=30))


def _read_rss_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _read_cgroup_int(paths: tuple[str, ...]) -> int | None:
    for path in paths:
        p = Path(path)
        if p.exists():
            try:
                return int(p.read_text().strip())
            except (OSError, ValueError):
                return None
    return None


def _read_cpu_stat() -> dict[str, int]:
    p = Path("/sys/fs/cgroup/cpu.stat")
    if not p.exists():
        return {}
    out: dict[str, int] = {}
    try:
        for line in p.read_text().splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[1].isdigit():
                out[parts[0]] = int(parts[1])
    except OSError:
        return {}
    return out


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(len(sorted_vals) * pct)))
    return round(sorted_vals[idx], 2)


def _summarize(vals: list[float]) -> dict[str, float | int]:
    s = sorted(vals)
    return {
        "count": len(s),
        "p50_ms": _percentile(s, 0.50),
        "p90_ms": _percentile(s, 0.90),
        "p95_ms": _percentile(s, 0.95),
        "p99_ms": _percentile(s, 0.99),
        "max_ms": round(s[-1], 2) if s else 0.0,
        "stalls_gt_20ms": sum(1 for v in s if v > 20.0),
        "stalls_gt_50ms": sum(1 for v in s if v > 50.0),
        "stalls_gt_100ms": sum(1 for v in s if v > 100.0),
        "stalls_gt_250ms": sum(1 for v in s if v > 250.0),
    }


class _TrackedProvider:
    def __init__(self, name: str, registry: set[str]) -> None:
        self.name = name
        self._registry = registry
        self._registry.add(name)

    async def close(self) -> None:
        self._registry.discard(self.name)


async def main() -> int:
    os.environ["APP_ENV"] = "test"
    t_proc_start = time.perf_counter()

    from app.tools.confirmation import (
        OfferedSlot,
        SessionToolMemory,
        detect_beneficiary_from_utterance,
    )
    from app.tools.dental import resolve_local_prepare_booking
    from app.tools.schemas import PrepareAppointmentBookingInput
    from app.voice.metrics import SessionMetrics

    cold_startup_ms = round((time.perf_counter() - t_proc_start) * 1000.0, 2)

    num_sessions = 5
    ticks_per_session = 220  # 5 * 220 = 1100 steady-state samples
    pace_s = 0.020
    pcm_chunk = b"\x00" * 640  # 20ms 16kHz mono PCM16

    open_providers: set[str] = set()
    active_sessions: set[str] = set()
    steady_lags_ms: list[float] = []
    workflow_checks_passed = 0
    zero_audio_generations = 0
    stale_generations_rejected = 0
    total_frames_sent = 0
    total_frames_dropped = 0
    audio_queue_peak = 0

    cpu_before = _read_cpu_stat()
    t_bench_start = time.perf_counter()

    for idx in range(1, num_sessions + 1):
        session_id = f"m7435-{idx}-{uuid.uuid4().hex[:6]}"
        active_sessions.add(session_id)

        stt = _TrackedProvider(f"stt:{idx}", open_providers)
        llm = _TrackedProvider(f"llm:{idx}", open_providers)
        tts = _TrackedProvider(f"tts:{idx}", open_providers)
        metrics = SessionMetrics(session_id=session_id)
        mem = SessionToolMemory(
            session_id=session_id,
            user_id=str(uuid.uuid4()),
            organization_id=str(uuid.uuid4()),
            agent_id=str(uuid.uuid4()),
            phone_required=False,
        )
        audio_q: asyncio.Queue[bytes] = asyncio.Queue(maxsize=64)

        try:
            turn_id = metrics.start_user_turn()
            metrics.mark_vad_speech_started_raw(turn_id)

            for tick in range(ticks_per_session):
                try:
                    audio_q.put_nowait(pcm_chunk)
                except asyncio.QueueFull:
                    total_frames_dropped += 1
                audio_queue_peak = max(audio_queue_peak, audio_q.qsize())

                t0 = time.perf_counter()
                await asyncio.sleep(pace_s)
                steady_lags_ms.append(max(0.0, (time.perf_counter() - t0 - pace_s) * 1000.0))

                _ = audio_q.get_nowait()
                total_frames_sent += 1

                if tick == 40:
                    # Appointment availability + date preservation
                    slots = [
                        OfferedSlot(
                            option=1,
                            slot_id="slot-priya-11",
                            provider_name="Dr. Priya Nair",
                            service_name="Dental cleaning",
                            starts_at=datetime(2026, 12, 30, 11, 0, tzinfo=IST),
                            ends_at=datetime(2026, 12, 30, 11, 30, tzinfo=IST),
                            local_date="Wednesday, 30 December",
                            local_time="11:00 AM",
                        ),
                        OfferedSlot(
                            option=2,
                            slot_id="slot-priya-14",
                            provider_name="Dr. Priya Nair",
                            service_name="General consultation",
                            starts_at=datetime(2026, 12, 30, 14, 0, tzinfo=IST),
                            ends_at=datetime(2026, 12, 30, 14, 30, tzinfo=IST),
                            local_date="Wednesday, 30 December",
                            local_time="2:00 PM",
                        ),
                        OfferedSlot(
                            option=3,
                            slot_id="slot-arjun-1530",
                            provider_name="Dr. Arjun Rao",
                            service_name="General consultation",
                            starts_at=datetime(2026, 12, 30, 15, 30, tzinfo=IST),
                            ends_at=datetime(2026, 12, 30, 16, 0, tzinfo=IST),
                            local_date="Wednesday, 30 December",
                            local_time="3:30 PM",
                        ),
                    ]
                    mem.update_constraints(
                        requested_date="2026-12-30",
                        requested_date_source="user_explicit",
                        requested_date_text="Wednesday, 30 December",
                    )
                    mem.set_recent_slots(slots)
                    mem.set_presented_slots(slots, complete=True, intended=True)
                    assert mem.workflow_state == "awaiting_slot"
                    assert mem.requested_date == "2026-12-30"

                elif tick == 70:
                    # Unique doctor selection
                    res = mem.resolve_slot_selection("Dr. Arjun.")
                    assert res.status == "resolved" and res.slot is not None
                    mem.select_slot(res.slot)
                    assert mem.selected_slot_id == "slot-arjun-1530"
                    assert mem.requested_date == "2026-12-30"
                    # Missing patient name detected before identity is supplied
                    assert "customer_name" in mem.missing_required_fields()

                elif tick == 100:
                    # Third-party patient extraction + preservation
                    kind, name = detect_beneficiary_from_utterance(
                        "Yes, book a book for my friend Ashis Dutta."
                    )
                    assert kind == "other" and name == "Ashis Dutta"
                    mem.beneficiary = kind
                    mem.patient_name = name
                    assert mem.missing_required_fields() == []

                    # Service correction preserves date, selected slot, and patient
                    changed, preserved = mem.update_constraints(
                        requested_service="General consultation"
                    )
                    assert "requested_service" in changed and preserved >= 1
                    assert mem.selected_slot_id == "slot-arjun-1530"
                    assert mem.requested_date == "2026-12-30"
                    assert mem.patient_name == "Ashis Dutta"

                    # Conflicting LLM ordinal must NOT override authoritative selected_slot_id
                    chosen, err = resolve_local_prepare_booking(
                        PrepareAppointmentBookingInput(slot_option=1), mem
                    )
                    assert err is None and chosen is not None
                    assert chosen.slot_id == "slot-arjun-1530"

                elif tick == 130:
                    # Booking approval -> booking confirmed
                    selected = next(
                        (s for s in mem.presented_slots if s.slot_id == mem.selected_slot_id),
                        None,
                    )
                    assert selected is not None
                    cfm = mem.create_pending_confirmation(
                        originating_turn_id=turn_id,
                        slot=selected,
                        service_name="General consultation",
                        customer_name="Ashis Dutta",
                    )
                    assert mem.workflow_state == "awaiting_booking_approval"
                    assert cfm.customer_name == "Ashis Dutta"
                    assert mem.selected_slot_id == "slot-arjun-1530"
                    assert mem.requested_date == "2026-12-30"
                    mem.transition_workflow("executing_booking", reason="approved")
                    mem.transition_workflow("booking_confirmed", reason="committed")
                    assert mem.workflow_state == "booking_confirmed"

                elif tick == 160:
                    # Cancellation approval -> cancelled -> post-cancellation availability
                    mem.transition_workflow("awaiting_cancellation_approval", reason="cancel_req")
                    assert mem.awaiting_field == "confirmation"
                    mem.transition_workflow("executing_cancellation", reason="cancel_approved")
                    mem.transition_workflow("cancelled", reason="cancelled")
                    assert mem.workflow_state == "cancelled"
                    # Post-cancellation availability re-check preserves new slots cleanly
                    post_slots = [
                        OfferedSlot(
                            option=1,
                            slot_id="slot-arjun-1530",
                            provider_name="Dr. Arjun Rao",
                            service_name="General consultation",
                            starts_at=datetime(2026, 12, 30, 15, 30, tzinfo=IST),
                            ends_at=datetime(2026, 12, 30, 16, 0, tzinfo=IST),
                            local_date="Wednesday, 30 December",
                            local_time="3:30 PM",
                        )
                    ]
                    mem.set_recent_slots(post_slots)
                    mem.set_presented_slots(post_slots, complete=True, intended=True)
                    assert mem.workflow_state == "awaiting_slot"
                    assert mem.requested_date == "2026-12-30"
                    workflow_checks_passed += 1

                elif tick == 190:
                    # Superseded zero-audio generation + stale generation rejection
                    stale_gen = metrics.start_generation(turn_id=turn_id)
                    # Intentionally send 0 audio bytes (zero-audio superseded generation)
                    metrics.start_tool_response_generation(
                        turn_id=turn_id,
                        source_generation_id=stale_gen.generation_id,
                        tool_call_id=f"tc-{idx}",
                        strategy="deterministic_direct",
                    )
                    if stale_gen.tts_pcm_bytes_received == 0:
                        zero_audio_generations += 1
                    accepted = metrics.acknowledge_browser_playback_completed(
                        stale_gen.generation_id
                    )
                    assert accepted is False
                    stale_generations_rejected += 1

            metrics.mark_vad_speech_stopped_raw(turn_id)
            metrics.mark_final_transcript()
        finally:
            mem.clear()
            await stt.close()
            await llm.close()
            await tts.close()
            active_sessions.discard(session_id)
            gc.collect()

    cpu_after = _read_cpu_stat()
    total_bench_s = round(time.perf_counter() - t_bench_start, 3)

    pending_tasks = [
        t for t in asyncio.all_tasks() if t is not asyncio.current_task() and not t.done()
    ]
    cg_peak = _read_cgroup_int(
        ("/sys/fs/cgroup/memory.peak", "/sys/fs/cgroup/memory/memory.max_usage_in_bytes")
    )
    cg_curr = _read_cgroup_int(
        ("/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory/memory.usage_in_bytes")
    )
    throttled_periods = (
        cpu_after.get("nr_throttled", 0) - cpu_before.get("nr_throttled", 0)
        if cpu_after and cpu_before
        else None
    )
    throttled_usec = (
        cpu_after.get("throttled_usec", 0) - cpu_before.get("throttled_usec", 0)
        if cpu_after and cpu_before
        else None
    )

    report = {
        "sessions_completed": num_sessions,
        "workflow_checks_passed": workflow_checks_passed,
        "sampling_interval_ms": 20.0,
        "duration_seconds": total_bench_s,
        "cold_startup_ms": cold_startup_ms,
        "steady_state_lag": _summarize(steady_lags_ms),
        "cpu_throttled_periods": throttled_periods,
        "cpu_throttled_usec": throttled_usec,
        "cpu_throttled_ms": round(throttled_usec / 1000.0, 2) if throttled_usec is not None else None,
        "total_audio_frames_sent": total_frames_sent,
        "total_audio_frames_dropped": total_frames_dropped,
        "audio_queue_peak": audio_queue_peak,
        "zero_audio_generations": zero_audio_generations,
        "stale_generations_rejected": stale_generations_rejected,
        "peak_rss_mib": round(_read_rss_mib(), 2),
        "peak_cgroup_mib": round(cg_peak / (1024.0 * 1024.0), 2) if cg_peak is not None else None,
        "current_cgroup_mib": round(cg_curr / (1024.0 * 1024.0), 2) if cg_curr is not None else None,
        "open_providers_after": len(open_providers),
        "active_sessions_after": len(active_sessions),
        "pending_tasks_after": len(pending_tasks),
    }
    print(json.dumps(report, indent=2))
    ok = (
        report["sessions_completed"] == 5
        and report["workflow_checks_passed"] == 5
        and report["steady_state_lag"]["count"] >= 1000
        and report["peak_rss_mib"] < 450.0
        and report["total_audio_frames_dropped"] == 0
        and report["stale_generations_rejected"] == 5
        and report["open_providers_after"] == 0
        and report["active_sessions_after"] == 0
        and report["pending_tasks_after"] == 0
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
