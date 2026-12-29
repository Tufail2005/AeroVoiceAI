"""Tests for lightweight monotonic latency metrics."""

import time

from app.voice.metrics import SessionMetrics


def test_latency_metric_calculation() -> None:
    metrics = SessionMetrics(session_id="sess-metrics")
    init_ms = metrics.mark_session_ready()
    assert init_ms >= 0.0

    turn_id = metrics.mark_final_transcript()
    assert turn_id == 1
    time.sleep(0.005)
    metrics.mark_turn_committed()
    metrics.mark_llm_request_started()
    time.sleep(0.005)
    metrics.mark_llm_first_token()
    metrics.mark_tts_first_text()
    time.sleep(0.005)
    metrics.mark_tts_first_audio()
    metrics.mark_first_audio_sent()

    summary = metrics.complete_turn()
    assert summary is not None
    assert summary["session_id"] == "sess-metrics"
    assert summary["turn_id"] == 1
    assert isinstance(summary["llm_ttft_ms"], float) and summary["llm_ttft_ms"] >= 0
    assert isinstance(summary["tts_ttfb_ms"], float) and summary["tts_ttfb_ms"] >= 0
    assert (
        isinstance(summary["final_transcript_to_first_audio_ms"], float)
        and summary["final_transcript_to_first_audio_ms"] >= 0
    )
    assert (
        isinstance(summary["turn_commit_to_first_audio_ms"], float)
        and summary["turn_commit_to_first_audio_ms"] >= 0
    )
    assert summary["stt_latency_status"] == "unavailable_no_vad"
    assert summary["end_to_end_status"] == "unavailable_no_speech_end_signal"
    assert summary["vad_stop_to_first_audio_sent_ms"] is None

    metrics.mark_cleanup_started()
    cleanup_ms = metrics.mark_cleanup_completed()
    assert cleanup_ms is not None and cleanup_ms >= 0
    # Idempotent completion returns the same duration.
    assert metrics.mark_cleanup_completed() == cleanup_ms


def test_pipecat_tts_ttfb_and_pipeline_built_metrics() -> None:
    metrics = SessionMetrics(session_id="sess-ttfb")
    build_ms = metrics.mark_pipeline_built()
    ready_ms = metrics.mark_session_ready()
    assert build_ms >= 0.0
    assert ready_ms >= build_ms

    rec = metrics.start_generation(turn_id=1)
    rec.tts_first_text_at = 1.0
    metrics.record_tts_ttfb_ms(142.345)
    # First value wins for a given turn.
    metrics.record_tts_ttfb_ms(999.0)
    summary = metrics.complete_turn()
    assert summary is not None
    assert summary["tts_ttfb_ms"] == 142.34 or summary["tts_ttfb_ms"] == 142.35


def test_vad_enabled_reports_vad_stop_latency_and_accurate_statuses() -> None:
    metrics = SessionMetrics(session_id="sess-vad", vad_enabled=True)

    # Turn 1: final transcript arrives BEFORE VAD stop (common with Deepgram endpointing).
    t1 = metrics.mark_final_transcript()
    time.sleep(0.005)
    metrics.mark_vad_speech_stopped(t1)
    metrics.mark_turn_committed(t1)
    rec1 = metrics.start_generation(turn_id=t1)
    time.sleep(0.005)
    metrics.mark_tts_first_audio(rec1.generation_id, num_bytes=480)
    metrics.record_audio_send_succeeded(rec1.generation_id, 480)

    s1 = metrics.complete_generation(rec1.generation_id)
    assert s1 is not None
    assert isinstance(s1["vad_stop_to_first_audio_sent_ms"], float)
    assert s1["vad_stop_to_first_audio_sent_ms"] >= 0.0
    assert s1["stt_latency_status"] == "unavailable_final_transcript_before_vad_stop"
    assert s1["end_to_end_status"] == "server_tx_from_vad_stop_only"

    # Turn 2: no VAD stop timestamp — must NOT inherit turn 1's VAD stop.
    t2 = metrics.start_user_turn()
    metrics.mark_final_transcript(t2)
    metrics.mark_turn_committed(t2)
    rec2 = metrics.start_generation(turn_id=t2)
    assert rec2.vad_speech_stopped_at is None
    metrics.mark_tts_first_audio(rec2.generation_id, num_bytes=480)
    metrics.record_audio_send_succeeded(rec2.generation_id, 480)

    s2 = metrics.complete_generation(rec2.generation_id)
    assert s2 is not None
    assert s2["vad_stop_to_first_audio_sent_ms"] is None
    assert s2["stt_latency_status"] == "unavailable_no_vad_stop_signal"
    assert s2["end_to_end_status"] == "unavailable_no_vad_stop_signal"


def test_vad_enabled_final_transcript_after_vad_stop_and_missing_audio() -> None:
    metrics = SessionMetrics(session_id="sess-vad-order", vad_enabled=True)
    t1 = metrics.start_user_turn()
    metrics.mark_vad_speech_stopped(t1)
    time.sleep(0.005)
    metrics.mark_final_transcript(t1)
    metrics.mark_turn_committed(t1)
    rec1 = metrics.start_generation(turn_id=t1)

    s1 = metrics.complete_generation(rec1.generation_id)
    assert s1 is not None
    assert s1["vad_stop_to_first_audio_sent_ms"] is None
    assert s1["stt_latency_status"] == "measured_from_vad_stop"
    assert s1["end_to_end_status"] == "unavailable_no_audio_sent"


def test_vad_enabled_ignores_missing_final_transcript_and_preserves_disabled() -> None:
    metrics = SessionMetrics(session_id="sess-vad-no-final", vad_enabled=True)
    t1 = metrics.start_user_turn()
    metrics.mark_vad_speech_stopped(t1)
    metrics.mark_turn_committed(t1)
    rec1 = metrics.start_generation(turn_id=t1)
    metrics.mark_tts_first_audio(rec1.generation_id, num_bytes=480)
    metrics.record_audio_send_succeeded(rec1.generation_id, 480)

    s1 = metrics.complete_generation(rec1.generation_id)
    assert s1 is not None
    assert s1["stt_latency_status"] == "unavailable_no_final_transcript"
    assert s1["end_to_end_status"] == "server_tx_from_vad_stop_only"
    assert isinstance(s1["vad_stop_to_first_audio_sent_ms"], float)
    assert s1["vad_stop_to_first_audio_sent_ms"] >= 0.0

    # Audio sent before VAD stop must never yield negative latency.
    metrics_neg = SessionMetrics(session_id="sess-vad-neg", vad_enabled=True)
    t2 = metrics_neg.start_user_turn()
    rec2 = metrics_neg.start_generation(turn_id=t2)
    metrics_neg.mark_tts_first_audio(rec2.generation_id, num_bytes=480)
    metrics_neg.record_audio_send_succeeded(rec2.generation_id, 480)
    time.sleep(0.005)
    rec2.vad_speech_stopped_at = time.perf_counter()

    s2 = metrics_neg.complete_generation(rec2.generation_id)
    assert s2 is not None
    assert s2["vad_stop_to_first_audio_sent_ms"] is None
    assert s2["end_to_end_status"] == "unavailable_audio_sent_before_vad_stop"
