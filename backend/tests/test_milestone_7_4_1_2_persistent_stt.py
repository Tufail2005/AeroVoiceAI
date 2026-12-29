"""Offline regression tests for Milestone 7.4.1.2 Persistent Gemini STT Validation.

Strictly offline: zero external API calls, zero live database access, zero real .env mutations.
"""

from __future__ import annotations

import asyncio
import json
import statistics
import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.eval_persistent_stt import (
    FRAME_BYTES,
    SAMPLE_RATE,
    attribute_events_to_segments,
    audit_historical_artifacts,
    build_persistent_config_matrix,
    build_scenario_segments,
    classify_historical_finalization,
    compute_latency_stats,
    generate_persistent_reports,
    percentile_linear,
    run_live_persistent_suite,
    run_offline_booking_safety_checks,
    run_offline_endpointing_sweep,
    run_persistent_session,
    select_configs,
)


def _make_fake_segments(n: int = 3, duration_ms: int = 200, gap_ms: int = 100) -> list[dict[str, Any]]:
    pcm = b"\x01\x00" * (int(SAMPLE_RATE * duration_ms / 1000))
    # Align to FRAME_BYTES
    pcm = pcm[: (len(pcm) // FRAME_BYTES) * FRAME_BYTES]
    return [
        {
            "segment_id": f"q_{i:02d}",
            "case_id": f"q_{i:02d}",
            "reference": f"hello world {i}",
            "category": "test",
            "pcm": pcm,
            "audio_duration_ms": float(duration_ms),
            "speech_start_local_ms": 20.0,
            "speech_end_local_ms": float(duration_ms - 20),
            "gap_after_ms": gap_ms if i < n else 0,
            "is_synthetic_edit": False,
        }
        for i in range(1, n + 1)
    ]


class _FakeGeminiWS:
    """In-memory mock WebSocket simulating Gemini Transcribe Live 1."""

    def __init__(
        self,
        *,
        emit_finals: bool = True,
        emit_duplicates: bool = False,
        smart_mode: bool = False,
        close_early_after_frames: int | None = None,
        emit_final_only_after_stream_end: bool = False,
        responses_delay_s: float = 0.0,
    ) -> None:
        self.sent_payloads: list[dict[str, Any]] = []
        self.audio_stream_end_count = 0
        self.audio_stream_end_positions: list[int] = []
        self.audio_frames_received = 0
        self.closed = False
        self._recv_queue: asyncio.Queue[str] = asyncio.Queue()
        self._emit_finals = emit_finals
        self._emit_duplicates = emit_duplicates
        self._smart_mode = smart_mode
        self._close_early = close_early_after_frames
        self._final_only_after_end = emit_final_only_after_stream_end
        self._delay = responses_delay_s
        self._cum = ""

    async def __aenter__(self) -> _FakeGeminiWS:
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.close()

    async def send(self, data: str | bytes) -> None:
        obj = json.loads(data) if isinstance(data, (str, bytes)) else {}
        self.sent_payloads.append(obj)
        if "setup" in obj:
            await self._recv_queue.put(json.dumps({"setupComplete": {}}))
            return
        ri = obj.get("realtimeInput") or {}
        if ri.get("audioStreamEnd"):
            self.audio_stream_end_count += 1
            self.audio_stream_end_positions.append(self.audio_frames_received)
            if self._emit_finals and self._final_only_after_end:
                await self._recv_queue.put(json.dumps({
                    "serverContent": {"inputTranscription": {"text": "Flushed after end."}}
                }))
            await self._recv_queue.put(json.dumps({"serverContent": {"turnComplete": True}}))
            return
        if "audio" in ri:
            self.audio_frames_received += 1
            if self._close_early is not None and self.audio_frames_received >= self._close_early:
                import websockets
                raise websockets.ConnectionClosedOK(None, None)
            if self._emit_finals and not self._final_only_after_end and self.audio_frames_received % 10 == 5:
                idx = (self.audio_frames_received // 10) + 1
                piece = f"Turn {idx} speech."
                if self._smart_mode:
                    self._cum = f"{self._cum} {piece}".strip()
                    tx = self._cum
                else:
                    tx = piece
                await self._recv_queue.put(json.dumps({
                    "serverContent": {"interimInputTranscription": {"text": piece.split()[0]}}
                }))
                await self._recv_queue.put(json.dumps({
                    "serverContent": {"inputTranscription": {"text": tx}}
                }))
                if self._emit_duplicates:
                    await self._recv_queue.put(json.dumps({
                        "serverContent": {"inputTranscription": {"text": tx}}
                    }))

    async def recv(self) -> str:
        if self._delay > 0:
            await asyncio.sleep(self._delay)
        return await self._recv_queue.get()

    async def close(self) -> None:
        self.closed = True


def _make_connector(ws: _FakeGeminiWS, counter: list[int]):
    def _connect(*args: Any, **kwargs: Any) -> _FakeGeminiWS:
        counter.append(1)
        return ws
    return _connect


def test_default_config_selection_excludes_deepgram() -> None:
    all_cfgs = build_persistent_config_matrix(include_deepgram=True)
    default_cfgs = select_configs(all_cfgs, None)
    assert [c["id"] for c in default_cfgs] == [
        "P1_gemini_verbatim",
        "P2_gemini_business_vocabulary",
        "P3_gemini_smart",
    ]
    dg_cfgs = select_configs(all_cfgs, ["P4_deepgram_baseline"])
    assert [c["id"] for c in dg_cfgs] == ["P4_deepgram_baseline"]


def test_latency_stats_use_standard_median_and_linear_r7() -> None:
    vals = [100.0, 200.0, 300.0, 400.0]
    st = compute_latency_stats(vals)
    assert st["p50"] == statistics.median(vals) == 250.0
    assert st["p90"] == percentile_linear(vals, 90.0) == 370.0
    assert st["p95"] == percentile_linear(vals, 95.0) == 385.0
    assert compute_latency_stats([])["p50"] is None


def test_historical_finalization_classification() -> None:
    assert classify_historical_finalization({"timeout": True}) == "timeout"
    assert classify_historical_finalization({"status": "error"}) == "stream_closed_without_final"
    assert classify_historical_finalization({"status": "ok", "finals": []}) == "stream_closed_without_final"
    assert classify_historical_finalization({"status": "ok", "finals": [{"t_ms": 100}]}) == "insufficient_event_evidence"
    assert classify_historical_finalization({
        "status": "ok", "finals": [{"t_ms": 1000}], "actual_stream_duration_ms": 2000
    }) == "natural_final_before_flush"
    assert classify_historical_finalization({
        "status": "ok", "finals": [{"t_ms": 2200}], "actual_stream_duration_ms": 2000
    }) == "final_after_flush"


@pytest.mark.asyncio
async def test_single_persistent_connection_no_mid_session_audio_stream_end() -> None:
    cfg = build_persistent_config_matrix(include_deepgram=False)[0]
    segments = _make_fake_segments(n=20, duration_ms=100, gap_ms=40)
    ws = _FakeGeminiWS(emit_finals=True)
    conns: list[int] = []
    res = await run_persistent_session(
        cfg, segments, api_key="FAKE_KEY_DO_NOT_LOG",
        final_drain_s=0.05, frame_interval_s=0.001, ws_connect=_make_connector(ws, conns),
    )
    assert len(conns) == 1
    assert res["connections_opened"] == 1
    assert res["audio_stream_end_sent_between_turns"] is False
    assert ws.audio_stream_end_count == 1  # cleanup only
    assert res["pending_tasks_after_cleanup"] == 0
    assert ws.closed is True
    assert "FAKE_KEY_DO_NOT_LOG" not in json.dumps(res)


@pytest.mark.asyncio
async def test_forced_finalization_detected_when_final_arrives_after_cleanup() -> None:
    cfg = build_persistent_config_matrix(include_deepgram=False)[0]
    segments = _make_fake_segments(n=1, duration_ms=100, gap_ms=0)
    ws = _FakeGeminiWS(emit_finals=True, emit_final_only_after_stream_end=True)
    conns: list[int] = []
    res = await run_persistent_session(
        cfg, segments, api_key="FAKE", final_drain_s=0.02,
        frame_interval_s=0.001, ws_connect=_make_connector(ws, conns),
    )
    seg = res["segments"][0]
    assert seg["natural_final_received"] is False
    assert seg["final_after_stream_end"] is True
    assert seg["forced_finalization_required"] is True
    assert seg["finalization_reason"] == "final_after_session_audio_stream_end"


@pytest.mark.asyncio
async def test_missing_finals_and_duplicate_finals(monkeypatch: pytest.MonkeyPatch) -> None:
    import scripts.eval_persistent_stt as eval_mod

    # Use a deterministic virtual clock so compressed frame pacing cannot split
    # two duplicate finals emitted on the same frame across segment boundaries.
    now = 0.0
    real_sleep = asyncio.sleep

    def _fake_perf_counter() -> float:
        return now

    async def _fake_sleep(delay: float) -> None:
        nonlocal now
        if delay > 0:
            now += delay
        await real_sleep(0)
        await real_sleep(0)

    monkeypatch.setattr(eval_mod.time, "perf_counter", _fake_perf_counter)
    monkeypatch.setattr(eval_mod.asyncio, "sleep", _fake_sleep)

    cfg = build_persistent_config_matrix(include_deepgram=False)[0]
    segments = _make_fake_segments(n=2, duration_ms=100, gap_ms=40)
    ws_miss = _FakeGeminiWS(emit_finals=False)
    res_miss = await run_persistent_session(
        cfg, segments, api_key="FAKE", final_drain_s=0.02,
        frame_interval_s=0.020, ws_connect=_make_connector(ws_miss, []),
    )
    assert all(s["stream_closed_without_final"] for s in res_miss["segments"])

    now = 0.0
    ws_dup = _FakeGeminiWS(emit_finals=True, emit_duplicates=True)
    res_dup = await run_persistent_session(
        cfg, segments, api_key="FAKE", final_drain_s=0.02,
        frame_interval_s=0.020, ws_connect=_make_connector(ws_dup, []),
    )
    assert sum(s["duplicate_final_count"] for s in res_dup["segments"]) == 1
    assert res_dup["segments"][0]["duplicate_final_count"] == 1
    assert res_dup["segments"][1]["stream_closed_without_final"] is True

    # Verify genuine duplicate and missing finals directly via controlled timestamps.
    timeline = [
        {"segment_id": "s1", "case_id": "q_01", "audio_start_abs_ms": 0.0, "speech_start_abs_ms": 20.0, "speech_end_abs_ms": 80.0, "audio_duration_ms": 100.0},
        {"segment_id": "s2", "case_id": "q_02", "audio_start_abs_ms": 140.0, "speech_start_abs_ms": 160.0, "speech_end_abs_ms": 220.0, "audio_duration_ms": 100.0},
    ]
    events = [
        {"kind": "final", "t_ms": 90.0, "text": "Turn 1 speech.", "event_type": "inputTranscription", "after_stream_end": False},
        {"kind": "final", "t_ms": 95.0, "text": "Turn 1 speech.", "event_type": "inputTranscription", "after_stream_end": False},
    ]
    attr = attribute_events_to_segments(timeline, events, mode="VERBATIM")
    assert attr["segments"][0]["duplicate_final_count"] == 1
    assert attr["segments"][0]["stream_closed_without_final"] is False
    assert attr["segments"][1]["duplicate_final_count"] == 0
    assert attr["segments"][1]["stream_closed_without_final"] is True


def test_smart_cumulative_and_late_ambiguous_attribution() -> None:
    timeline = [
        {"segment_id": "s1", "case_id": "q_01", "audio_start_abs_ms": 0.0, "speech_start_abs_ms": 100.0, "speech_end_abs_ms": 1000.0, "audio_duration_ms": 1200.0},
        {"segment_id": "s2", "case_id": "q_02", "audio_start_abs_ms": 1500.0, "speech_start_abs_ms": 1600.0, "speech_end_abs_ms": 2500.0, "audio_duration_ms": 1200.0},
    ]
    events = [
        {"kind": "final", "t_ms": 1100.0, "text": "Hello Sarah.", "event_type": "inputTranscription", "after_stream_end": False},
        {"kind": "final", "t_ms": 1700.0, "text": "Hello Sarah. My name is Tufail.", "event_type": "inputTranscription", "after_stream_end": False},
    ]
    out = attribute_events_to_segments(timeline, events, mode="SMART")
    assert out["ambiguous_events"] == 1
    assert out["segments"][0]["ambiguous_attribution"] is True
    assert out["segments"][1]["transcript"] == "My name is Tufail."


@pytest.mark.asyncio
async def test_usage_cap_enforced_and_resume_skips_completed(tmp_path: Path) -> None:
    cfg = build_persistent_config_matrix(include_deepgram=False)[0]
    cases = [{"id": "q_01", "reference": "Hello", "category": "test"}]
    wav_path = tmp_path / "01_q_01.wav"
    import wave
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(b"\x01\x00" * SAMPLE_RATE)  # 1s
    recs = [{"id": "q_01", "wav_path": str(wav_path), "wav_sha256": "abc123", "audio_duration_s": 1.0}]

    # Exceeding audio budget raises ValueError before opening socket
    with pytest.raises(ValueError, match="max-audio-seconds"):
        await run_live_persistent_suite(
            cases, [cfg], recs, max_audio_seconds=0.5, final_drain_s=1.0,
            results_dir=tmp_path / "res", reports_dir=tmp_path / "rep",
            api_key_override="FAKE",
        )

    ws = _FakeGeminiWS(emit_finals=True)
    conns: list[int] = []
    out1 = await run_live_persistent_suite(
        cases, [cfg], recs, max_audio_seconds=10.0, final_drain_s=0.05,
        results_dir=tmp_path / "res", reports_dir=tmp_path / "rep",
        frame_interval_s=0.001, ws_connect=_make_connector(ws, conns),
        api_key_override="FAKE",
    )
    assert out1["executed_sessions"] == 1
    assert len(conns) == 1

    # Resume skips completed session with zero new connections
    out2 = await run_live_persistent_suite(
        cases, [cfg], recs, max_audio_seconds=10.0, final_drain_s=0.05, resume=True,
        results_dir=tmp_path / "res", reports_dir=tmp_path / "rep",
        frame_interval_s=0.001, ws_connect=_make_connector(ws, conns),
        api_key_override="FAKE",
    )
    assert out2["executed_sessions"] == 0
    assert out2["skipped_sessions"] == 1
    assert len(conns) == 1


def test_offline_booking_safety_and_report_generation(tmp_path: Path) -> None:
    checks = run_offline_booking_safety_checks()
    assert checks and all(c["passed"] for c in checks)

    paths = generate_persistent_reports(
        [{"id": "q_01", "reference": "Hello", "category": "test"}],
        results_dir=tmp_path / "res",
        reports_dir=tmp_path / "rep",
        dg_results_dir=tmp_path / "dg",
        gemini_results_dir=tmp_path / "gm",
    )
    assert len(paths) == 9
    for p in paths.values():
        assert p.exists()
