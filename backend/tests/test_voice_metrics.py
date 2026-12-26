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

    metrics.record_tts_ttfb_ms(142.345)
    # First value wins for a given turn.
    metrics.record_tts_ttfb_ms(999.0)
    summary = metrics.complete_turn()
    assert summary is not None
    assert summary["tts_ttfb_ms"] == 142.34 or summary["tts_ttfb_ms"] == 142.35
