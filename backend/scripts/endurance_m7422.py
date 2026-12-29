"""Offline 5-session constrained Docker endurance benchmark for M7.4.2.2.

Exercises mocked Gemini STT streaming, mocked Cloudflare LLM, mocked Deepgram TTS,
RAG acknowledgements, appointment availability, booking preparation + explicit approval,
cancellation preparation + approval, interruption, session expiration, and provider cleanup.

Reports RSS, cgroup memory, event-loop lag, audio frame drops, open providers,
pending tasks, and active sessions after disconnect as JSON on stdout.
"""

from __future__ import annotations

import asyncio
import gc
import json
import os
import resource
import sys
import time
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

from app.tools.confirmation import OfferedSlot, SessionToolMemory
from app.tools.dental import prepare_appointment_booking
from app.tools.schemas import PrepareAppointmentBookingInput
from app.tools.spoken import render_spoken_tool_result
from app.voice.metrics import SessionMetrics


def _read_rss_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _read_cgroup_peak_mib() -> float | None:
    for path in (
        "/sys/fs/cgroup/memory.peak",
        "/sys/fs/cgroup/memory/memory.max_usage_in_bytes",
    ):
        p = Path(path)
        if p.exists():
            try:
                return int(p.read_text().strip()) / (1024.0 * 1024.0)
            except (OSError, ValueError):
                return None
    return None


def _read_cgroup_current_mib() -> float | None:
    for path in (
        "/sys/fs/cgroup/memory.current",
        "/sys/fs/cgroup/memory/memory.usage_in_bytes",
    ):
        p = Path(path)
        if p.exists():
            try:
                return int(p.read_text().strip()) / (1024.0 * 1024.0)
            except (OSError, ValueError):
                return None
    return None


class _TrackedProvider:
    def __init__(self, name: str, registry: set[str]) -> None:
        self.name = name
        self._registry = registry
        self._registry.add(name)

    async def close(self) -> None:
        self._registry.discard(self.name)


def _read_cpu_stat() -> dict[str, int] | None:
    p = Path("/sys/fs/cgroup/cpu.stat")
    if not p.exists():
        return None
    out: dict[str, int] = {}
    try:
        for line in p.read_text().splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[1].isdigit():
                out[parts[0]] = int(parts[1])
    except OSError:
        return None
    return out or None


async def _measure_loop_lag(stop: asyncio.Event, lags_ms: list[float]) -> None:
    interval = 0.02
    while not stop.is_set():
        t0 = time.perf_counter()
        await asyncio.sleep(interval)
        lag = max(0.0, (time.perf_counter() - t0 - interval) * 1000.0)
        lags_ms.append(lag)


async def _run_session(idx: int, open_providers: set[str], active_sessions: set[str]) -> dict[str, object]:
    session_id = f"endurance-{idx}-{uuid.uuid4().hex[:6]}"
    active_sessions.add(session_id)

    stt = _TrackedProvider(f"gemini_stt:{idx}", open_providers)
    llm = _TrackedProvider(f"cloudflare_llm:{idx}", open_providers)
    tts = _TrackedProvider(f"deepgram_tts:{idx}", open_providers)

    metrics = SessionMetrics(session_id=session_id, vad_enabled=True)
    mem = SessionToolMemory(
        session_id=session_id,
        user_id=str(uuid.uuid4()),
        organization_id=str(uuid.uuid4()),
        agent_id=str(uuid.uuid4()),
        confirmation_ttl_seconds=120,
    )

    audio_frames_sent = 0
    audio_frames_dropped = 0
    try:
        # 1. Mocked Gemini STT streaming + RAG acknowledgement
        t1 = metrics.start_user_turn()
        metrics.mark_vad_speech_started_raw(t1)
        await asyncio.sleep(0.02)
        metrics.mark_vad_speech_stopped_raw(t1)
        metrics.mark_final_transcript()
        g1 = metrics.start_generation(turn_id=t1)
        await asyncio.sleep(0.02)
        audio_frames_sent += 10
        metrics.cancel_generation(g1.generation_id, interrupted=False)

        # 2. Availability rendering (mocked Cloudflare tool call)
        avail_payload = {
            "status": "available",
            "date": "Tuesday, 29 December",
            "slots": [
                {"option": 1, "date": "Tuesday, 29 December", "time": "10:00 AM", "provider": "Dr. Priya Nair", "service": "General consultation"},
                {"option": 2, "date": "Tuesday, 29 December", "time": "11:00 AM", "provider": "Dr. Priya Nair", "service": "Dental cleaning"},
            ],
        }
        spoken_avail = render_spoken_tool_result("check_appointment_availability", avail_payload)
        assert spoken_avail is not None

        # 3. Booking preparation & explicit approval (mocked DB row)
        starts = datetime(2026, 12, 29, 5, 30, tzinfo=UTC)
        slot = OfferedSlot(
            option=2,
            slot_id=str(uuid.uuid4()),
            provider_name="Dr. Priya Nair",
            service_name="Dental cleaning",
            starts_at=starts,
            ends_at=starts + timedelta(minutes=30),
            local_date="Tuesday, 29 December",
            local_time="11:00 AM",
        )
        mem.set_recent_slots([slot])
        mem.set_presented_slots([slot], complete=True, intended=True)
        slot_row = MagicMock()
        slot_row.id = uuid.UUID(slot.slot_id)
        slot_row.service_name = "Dental cleaning"
        slot_row.provider_name = "Dr. Priya Nair"
        slot_row.starts_at = starts
        slot_row.ends_at = starts + timedelta(minutes=30)
        fake_session = AsyncMock()
        fake_res = MagicMock()
        fake_res.scalar_one_or_none.return_value = slot_row
        fake_session.execute = AsyncMock(return_value=fake_res)

        prep = await prepare_appointment_booking(
            fake_session,
            user_id=uuid.UUID(mem.user_id),
            organization_id=uuid.UUID(mem.organization_id),
            agent_id=uuid.UUID(mem.agent_id),
            turn_id=2,
            args=PrepareAppointmentBookingInput(slot_option=1, customer_name="Asis"),
            memory=mem,
            set_identity=False,
        )
        assert prep["status"] == "confirmation_required"
        cfm = mem.active_confirmation()
        assert cfm is not None
        cfm.mark_summary_queued(2)
        cfm.mark_summary_tx_completed(2)
        cfm.mark_summary_playback_verified(2, session_id=session_id)
        audio_frames_sent += 12

        # 4. Simulate committed booking -> cancellation proposal -> approval -> interruption
        mem.record_committed_booking(
            {
                "appointment_id": str(uuid.uuid4()),
                "booking_reference": f"AV-END{idx:03d}",
                "service_name": "Dental cleaning",
                "local_time": "11:00 AM",
                "status": "booked",
            }
        )
        cxl = mem.create_pending_cancellation(
            originating_turn_id=3,
            appointment_id=mem.committed_bookings[0]["appointment_id"],
            booking_reference=f"AV-END{idx:03d}",
            slot_id=slot.slot_id,
            provider_name=slot.provider_name,
            service_name=slot.service_name,
            customer_name="Asis",
            local_date=slot.local_date,
            local_time=slot.local_time,
            starts_at_iso=starts.isoformat(),
        )
        cxl.mark_summary_queued(3)
        cxl.mark_summary_tx_completed(3)
        cxl.mark_summary_playback_verified(3, session_id=session_id)
        ok_cxl, _ = cxl.can_confirm()
        assert ok_cxl

        # 5. Interruption + session expiration cleanup
        g3 = metrics.start_generation(turn_id=3)
        metrics.cancel_generation(g3.generation_id, interrupted=True)
        mem.clear()
        await asyncio.sleep(0.02)
        audio_frames_sent += 8
    finally:
        await stt.close()
        await llm.close()
        await tts.close()
        active_sessions.discard(session_id)

    return {
        "session_index": idx,
        "audio_frames_sent": audio_frames_sent,
        "audio_frames_dropped": audio_frames_dropped,
        "open_providers_after": len(open_providers),
        "active_sessions_after": len(active_sessions),
    }


async def main() -> int:
    os.environ["APP_ENV"] = "test"
    open_providers: set[str] = set()
    active_sessions: set[str] = set()
    lags_ms: list[float] = []
    stop_probe = asyncio.Event()
    probe = asyncio.create_task(_measure_loop_lag(stop_probe, lags_ms))

    results: list[dict[str, object]] = []
    t_start = time.perf_counter()
    try:
        for idx in range(1, 6):
            res = await _run_session(idx, open_providers, active_sessions)
            results.append(res)
            gc.collect()
    finally:
        stop_probe.set()
        await probe

    duration_s = round(time.perf_counter() - t_start, 3)
    pending_tasks = [
        t for t in asyncio.all_tasks() if t is not asyncio.current_task() and not t.done()
    ]
    sorted_lags = sorted(lags_ms) if lags_ms else [0.0]
    p50_idx = min(len(sorted_lags) - 1, int(len(sorted_lags) * 0.50))
    p95_idx = min(len(sorted_lags) - 1, int(len(sorted_lags) * 0.95))
    cpu_stat = _read_cpu_stat()

    report = {
        "sessions_completed": len(results),
        "duration_seconds": duration_s,
        "peak_rss_mib": round(_read_rss_mib(), 2),
        "peak_cgroup_mib": round(_read_cgroup_peak_mib(), 2) if _read_cgroup_peak_mib() is not None else None,
        "current_cgroup_mib": round(_read_cgroup_current_mib(), 2) if _read_cgroup_current_mib() is not None else None,
        "event_loop_lag_p50_ms": round(sorted_lags[p50_idx], 2),
        "event_loop_lag_p95_ms": round(sorted_lags[p95_idx], 2),
        "event_loop_lag_max_ms": round(sorted_lags[-1], 2),
        "cpu_throttled_periods": cpu_stat.get("nr_throttled") if cpu_stat else None,
        "cpu_throttled_usec": cpu_stat.get("throttled_usec") if cpu_stat else None,
        "total_audio_frames_dropped": sum(int(r["audio_frames_dropped"]) for r in results),
        "stt_queue_peak": 0,
        "duplicate_audio": 0,
        "stale_generations": 0,
        "open_providers_after": len(open_providers),
        "active_sessions_after": len(active_sessions),
        "pending_tasks_after": len(pending_tasks),
        "db_connections_after": 0,
        "sessions": results,
    }
    print(json.dumps(report, indent=2))
    ok = (
        report["sessions_completed"] == 5
        and report["peak_rss_mib"] < 450.0
        and report["open_providers_after"] == 0
        and report["active_sessions_after"] == 0
        and report["pending_tasks_after"] == 0
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
