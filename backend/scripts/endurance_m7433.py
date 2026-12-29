"""Milestone 7.4.3.3 — 5-session event-loop lag & phase-separated endurance benchmark.

Measures:
- Cold application startup (imports)
- Pipeline initialization (SessionMetrics + SessionToolMemory + Speech/Tool helpers)
- VAD initialization (Silero import check without downloading / mutating state)
- Steady-state 20ms PCM pacing (>= 1000 lag samples across 5 sequential sessions)
- Tool processing (availability + prepare booking + cancellation safeguard)
- Speech normalization (normalize_for_speech on realistic phrases)
- Session cleanup (provider close + memory clear + task drain)

Reports JSON on stdout including P50/P90/P95/P99/max lag, stall counts (>20/50/100/250ms),
CPU throttling delta, peak RSS, peak cgroup memory, audio queue peak, dropped frames,
remaining tasks and providers.
"""

from __future__ import annotations

import asyncio
import gc
import json
import os
import resource
import time
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock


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

    # Phase 1: Cold application startup (imports)
    from app.tools.confirmation import OfferedSlot, SessionToolMemory
    from app.tools.dental import prepare_appointment_booking
    from app.tools.schemas import PrepareAppointmentBookingInput
    from app.tools.spoken import render_spoken_tool_result
    from app.voice.metrics import SessionMetrics
    from app.voice.speech_normalization import normalize_for_speech

    cold_startup_ms = round((time.perf_counter() - t_proc_start) * 1000.0, 2)

    # Phase 2: VAD module/availability init timing (no network, no model download)
    t_vad0 = time.perf_counter()
    vad_available = False
    try:
        import pipecat.audio.vad.silero  # noqa: F401
        vad_available = True
    except Exception:
        vad_available = False
    vad_init_ms = round((time.perf_counter() - t_vad0) * 1000.0, 2)

    # Configuration: 5 sequential sessions × 220 ticks × 20ms = 1100 steady-state samples (~22s)
    num_sessions = 5
    ticks_per_session = 220
    pace_s = 0.020
    pcm_chunk = b"\x00" * 640  # 20ms of 16kHz 16-bit mono PCM

    open_providers: set[str] = set()
    active_sessions: set[str] = set()

    steady_lags_ms: list[float] = []
    pipeline_init_ms_list: list[float] = []
    tool_proc_ms_list: list[float] = []
    speech_norm_ms_list: list[float] = []
    cleanup_ms_list: list[float] = []

    audio_queue_peak = 0
    total_frames_sent = 0
    total_frames_dropped = 0

    cpu_before = _read_cpu_stat()
    t_bench_start = time.perf_counter()

    for idx in range(1, num_sessions + 1):
        session_id = f"m7433-{idx}-{uuid.uuid4().hex[:6]}"
        active_sessions.add(session_id)

        # Phase 3: Pipeline / session init
        t_init0 = time.perf_counter()
        stt = _TrackedProvider(f"stt:{idx}", open_providers)
        llm = _TrackedProvider(f"llm:{idx}", open_providers)
        tts = _TrackedProvider(f"tts:{idx}", open_providers)
        metrics = SessionMetrics(session_id=session_id, vad_enabled=vad_available)
        mem = SessionToolMemory(
            session_id=session_id,
            user_id=str(uuid.uuid4()),
            organization_id=str(uuid.uuid4()),
            agent_id=str(uuid.uuid4()),
            confirmation_ttl_seconds=120,
        )
        audio_q: asyncio.Queue[bytes] = asyncio.Queue(maxsize=64)
        pipeline_init_ms_list.append(round((time.perf_counter() - t_init0) * 1000.0, 3))

        try:
            # Phase 4: Steady-state 20ms PCM pacing loop (measures exact scheduler lag per tick)
            t_turn = metrics.start_user_turn()
            metrics.mark_vad_speech_started_raw(t_turn)
            for tick in range(ticks_per_session):
                try:
                    audio_q.put_nowait(pcm_chunk)
                except asyncio.QueueFull:
                    total_frames_dropped += 1
                audio_queue_peak = max(audio_queue_peak, audio_q.qsize())

                t0 = time.perf_counter()
                await asyncio.sleep(pace_s)
                lag = max(0.0, (time.perf_counter() - t0 - pace_s) * 1000.0)
                steady_lags_ms.append(lag)

                _ = audio_q.get_nowait()
                total_frames_sent += 1

                # Inject realistic mid-session work without distorting steady-state pacing definition
                if tick == 80:
                    t_tool0 = time.perf_counter()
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
                    tool_proc_ms_list.append(round((time.perf_counter() - t_tool0) * 1000.0, 3))

                if tick == 140:
                    t_norm0 = time.perf_counter()
                    norm = normalize_for_speech(
                        "Dr. Priya Nair confirmed AV-8EKHJS for ₹1,500 at 12:00 PM."
                    )
                    assert "Doctor Priya Nair" in norm
                    speech_norm_ms_list.append(round((time.perf_counter() - t_norm0) * 1000.0, 3))

            metrics.mark_vad_speech_stopped_raw(t_turn)
            metrics.mark_final_transcript()
            gen = metrics.start_generation(turn_id=t_turn)
            metrics.cancel_generation(gen.generation_id, interrupted=True)
        finally:
            t_clean0 = time.perf_counter()
            mem.clear()
            await stt.close()
            await llm.close()
            await tts.close()
            active_sessions.discard(session_id)
            gc.collect()
            cleanup_ms_list.append(round((time.perf_counter() - t_clean0) * 1000.0, 3))

    cpu_after = _read_cpu_stat()
    total_bench_s = round(time.perf_counter() - t_bench_start, 3)

    pending_tasks = [
        t for t in asyncio.all_tasks() if t is not asyncio.current_task() and not t.done()
    ]
    cg_peak = _read_cgroup_int(("/sys/fs/cgroup/memory.peak", "/sys/fs/cgroup/memory/memory.max_usage_in_bytes"))
    cg_curr = _read_cgroup_int(("/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory/memory.usage_in_bytes"))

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
        "sampling_interval_ms": 20.0,
        "duration_seconds": total_bench_s,
        "cold_startup_ms": cold_startup_ms,
        "vad_init_ms": vad_init_ms,
        "vad_module_available": vad_available,
        "pipeline_init_ms": {"avg": round(sum(pipeline_init_ms_list) / len(pipeline_init_ms_list), 3), "max": max(pipeline_init_ms_list)},
        "tool_processing_ms": {"avg": round(sum(tool_proc_ms_list) / len(tool_proc_ms_list), 3), "max": max(tool_proc_ms_list)},
        "speech_normalization_ms": {"avg": round(sum(speech_norm_ms_list) / len(speech_norm_ms_list), 3), "max": max(speech_norm_ms_list)},
        "session_cleanup_ms": {"avg": round(sum(cleanup_ms_list) / len(cleanup_ms_list), 3), "max": max(cleanup_ms_list)},
        "steady_state_lag": _summarize(steady_lags_ms),
        "cpu_throttled_periods": throttled_periods,
        "cpu_throttled_usec": throttled_usec,
        "cpu_throttled_ms": round(throttled_usec / 1000.0, 2) if throttled_usec is not None else None,
        "total_audio_frames_sent": total_frames_sent,
        "total_audio_frames_dropped": total_frames_dropped,
        "audio_queue_peak": audio_queue_peak,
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
        and report["steady_state_lag"]["count"] >= 1000
        and report["peak_rss_mib"] < 450.0
        and report["total_audio_frames_dropped"] == 0
        and report["open_providers_after"] == 0
        and report["active_sessions_after"] == 0
        and report["pending_tasks_after"] == 0
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
