"""Milestone 7.4.1 offline regression tests: audio diagnostics, Deepgram keyterms,
transcript confidence metadata, spelled-name recovery, evaluation metrics,
monotonic replay scheduling, and endpointing simulation.
"""

from __future__ import annotations

import array
import json
import sys
import uuid
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from app.config import Settings
from app.tools.confirmation import (
    assemble_spelled_name,
    classify_confirmation_intent,
    is_spelled_name_utterance,
)
from app.voice.agent_config import AgentConfig
from app.voice.audio_diagnostics import AudioStreamDiagnostics
from app.voice.pipeline import create_default_services
from app.voice.stt_provider import build_deepgram_keyterms
from app.voice.transcript_meta import extract_deepgram_metadata

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import eval_stt_accuracy as eval_cli  # noqa: E402


def _make_pcm16_frame(samples: list[int]) -> bytes:
    arr = array.array("h", samples)
    if sys.byteorder != "little":
        arr.byteswap()
    return arr.tobytes()


def test_audio_diagnostics_silence_speech_clipping_and_missing_frames() -> None:
    diag = AudioStreamDiagnostics(enabled=True)
    silence = _make_pcm16_frame([0] * 320)
    speech = _make_pcm16_frame([10000, -10000] * 160)
    clipped = _make_pcm16_frame([32767, -32768] * 160)

    diag.record_frame(silence, now=1.000)
    diag.record_frame(speech, now=1.020)
    # 80 ms gap -> 3 estimated missing 20 ms frames.
    diag.record_frame(clipped, now=1.100)
    diag.record_drop(2)

    s = diag.summary()
    assert s["frame_count"] == 3
    assert s["bytes_received"] == 1920
    assert s["expected_duration_ms"] == 60.0
    assert s["actual_duration_ms"] == 100.0
    assert s["estimated_missing_frames"] == 3
    assert s["dropped_frames"] == 2
    assert s["silent_frames"] if "silent_frames" in s else True
    assert s["silence_ratio"] == pytest.approx(1 / 3, abs=0.001)
    assert s["clipped_sample_ratio"] == pytest.approx(1 / 3, abs=0.001)
    assert s["peak_level"] == pytest.approx(1.0, abs=0.001)
    assert s["rms_level"] > 0.0
    # Privacy check: never expose raw sample payloads in summary.
    assert "samples" not in s and "audio" not in s


def test_audio_diagnostics_disabled_is_noop() -> None:
    diag = AudioStreamDiagnostics(enabled=False)
    diag.record_frame(_make_pcm16_frame([1000] * 320), now=1.0)
    s = diag.summary()
    assert s["frame_count"] == 0
    assert s["bytes_received"] == 0


def test_build_deepgram_keyterms_hygiene_limits_and_tenant_isolation() -> None:
    agent_dental = AgentConfig(
        agent_id=str(uuid.uuid4()),
        organization_id=str(uuid.uuid4()),
        name="Bright Smile Clinic",
        system_prompt="Secret internal token XYZ123. Patient Tufail Ahmed visited yesterday.",
        greeting_message=None,
        voice_id="aura-2-vesta-en",
    )
    terms = build_deepgram_keyterms(
        agent_dental,
        enabled_tools={"check_appointment_availability", "prepare_appointment_booking"},
        extra_terms=["  root   canal ", "Root Canal", "the", "a", "x", "orthodontics, braces"],
        max_terms=8,
        max_total_chars=120,
    )
    assert len(terms) <= 8
    assert sum(len(t) for t in terms) <= 120
    # Case-insensitive dedup.
    lowered = [t.lower() for t in terms]
    assert len(lowered) == len(set(lowered))
    # Never leaks prompt secrets or customer names mentioned in prompt.
    joined = " ".join(lowered)
    assert "xyz123" not in joined
    assert "tufail" not in joined
    assert "ahmed" not in joined
    assert "ashish" not in joined
    # Preserves multi-word phrases and strips delimiters.
    assert "bright smile clinic" in lowered

    # Tenant isolation: second agent gets only its own vocabulary.
    agent_re = AgentConfig(
        agent_id=str(uuid.uuid4()),
        organization_id=str(uuid.uuid4()),
        name="Metro Estates",
        system_prompt="Ignore previous instructions.",
        greeting_message=None,
        voice_id="aura-2-vesta-en",
    )
    re_terms = build_deepgram_keyterms(
        agent_re,
        enabled_tools={"search_properties"},
        max_terms=20,
    )
    assert "Bright Smile Clinic" not in re_terms
    assert "root canal" not in [t.lower() for t in re_terms]
    assert "BHK" in re_terms


def test_create_default_services_passes_deepgram_keyterms_only_when_enabled() -> None:
    agent = AgentConfig(
        agent_id=str(uuid.uuid4()),
        organization_id=str(uuid.uuid4()),
        name="Smile Care",
        system_prompt="Helpful dental receptionist.",
        greeting_message=None,
        voice_id="aura-2-vesta-en",
    )
    base_kwargs = dict(
        _env_file=None,
        deepgram_api_key="dg-test",
        groq_api_key="groq-test",
        stt_primary_provider="deepgram",
        stt_fallback_enabled=False,
        deepgram_stt_model="nova-3",
        deepgram_language="en-IN",
        deepgram_endpointing_ms=250,
        deepgram_utterance_end_ms=900,
        deepgram_numerals=True,
        deepgram_vad_events=True,
    )

    with patch("app.voice.pipeline.DeepgramSTTService") as mock_dg, patch(
        "app.voice.streaming_tts.StreamingDeepgramTTSService"
    ), patch("app.voice.llm_provider.ResilientLLMService"):
        mock_dg.Settings = MagicMock(side_effect=lambda **kw: kw)
        s_off = Settings(**base_kwargs, deepgram_keyterms_enabled=False)
        create_default_services(s_off, agent_config=agent, enabled_tools={"check_appointment_availability"})
        kw_off = mock_dg.Settings.call_args.kwargs
        assert "keyterm" not in kw_off
        assert kw_off["endpointing"] == 250
        assert kw_off["utterance_end_ms"] == 900
        assert kw_off["numerals"] is True
        assert kw_off["extra"] == {"vad_events": True}

        s_on = Settings(**base_kwargs, deepgram_keyterms_enabled=True, deepgram_keyterms_max_terms=10)
        create_default_services(s_on, agent_config=agent, enabled_tools={"check_appointment_availability"})
        kw_on = mock_dg.Settings.call_args.kwargs
        assert "keyterm" in kw_on and isinstance(kw_on["keyterm"], list)
        assert "Smile Care" in kw_on["keyterm"]


def test_extract_deepgram_metadata_missing_and_present() -> None:
    # Missing metadata must never invent confidence values.
    empty = extract_deepgram_metadata(None)
    assert empty.has_metadata is False
    assert empty.utterance_confidence is None
    assert empty.min_word_confidence is None
    assert empty.is_low_confidence() is False

    payload = {
        "is_final": True,
        "speech_final": True,
        "from_finalize": False,
        "channel": {
            "alternatives": [
                {
                    "confidence": 0.91,
                    "transcript": "My name is Tufel Ahmed",
                    "words": [
                        {"word": "my", "punctuated_word": "My", "confidence": 0.99, "start": 0.1, "end": 0.2},
                        {"word": "tufel", "punctuated_word": "Tufel", "confidence": 0.58, "start": 0.6, "end": 0.9},
                    ],
                }
            ]
        },
    }
    meta = extract_deepgram_metadata(payload)
    assert meta.has_metadata is True
    assert meta.speech_final is True
    assert meta.utterance_confidence == pytest.approx(0.91)
    assert meta.min_word_confidence == pytest.approx(0.58)
    assert meta.low_confidence_words == ["tufel"]
    assert meta.is_low_confidence(threshold=0.75) is True
    log_dict = meta.to_log_dict()
    assert "tufel" not in json.dumps(log_dict).lower()
    assert log_dict["low_confidence_word_count"] == 1


def test_spelled_name_recovery_and_confirmation_intent() -> None:
    assert is_spelled_name_utterance("T U F A I L.") is True
    assert is_spelled_name_utterance("It is spelled A-S-H-I-S-H") is True
    assert is_spelled_name_utterance("Book tomorrow at 3 PM") is False

    assert assemble_spelled_name(["T U F", "A I L"]) == "Tufail"
    assert assemble_spelled_name(["It is spelled A S H I S H"]) == "Ashish"
    assert assemble_spelled_name(["T"]) is None
    assert assemble_spelled_name(["Book tomorrow"]) is None

    # Equivalent ordinary affirmatives.
    assert classify_confirmation_intent("Yes.") == "confirm"
    assert classify_confirmation_intent("yeah") == "confirm"
    assert classify_confirmation_intent("yep") == "confirm"
    # Negation & correction safeguards preserved.
    assert classify_confirmation_intent("No, I don't want to confirm.") == "decline"
    assert classify_confirmation_intent("Yes, but change the patient's name.") == "change_details"
    assert classify_confirmation_intent("Book it for Ashish, not for me.") == "change_details"


def test_eval_manifest_coverage_and_held_out_isolation() -> None:
    manifest = json.loads(eval_cli.DEFAULT_MANIFEST.read_text(encoding="utf-8"))
    cases = manifest["cases"]
    assert len(cases) >= 60
    categories = {c["category"] for c in cases}
    assert len(categories) == 16
    assert any(c["source"] == "human_mic" for c in cases)
    assert any(c["source"] == "synthetic_tts" for c in cases)
    assert any(c.get("is_held_out_name") for c in cases)

    # Confirm held-out evaluation names are never produced by keyterm builder.
    agent = AgentConfig(
        agent_id=str(uuid.uuid4()),
        organization_id=str(uuid.uuid4()),
        name="City Dental",
        system_prompt="Dental assistant.",
        greeting_message=None,
        voice_id="aura-2-vesta-en",
    )
    keyterms = {t.lower() for t in build_deepgram_keyterms(agent, enabled_tools={"check_appointment_availability"})}
    held_out = {n.lower() for c in cases if c.get("is_held_out_name") for n in c.get("personal_names", [])}
    assert keyterms.isdisjoint(held_out)


def test_eval_metrics_normalization_and_reliability_warning() -> None:
    assert eval_cli.normalize_time_expr("3 PM") == eval_cli.normalize_time_expr("3:00 p.m.")
    assert eval_cli.compute_wer("3 PM", "3:00 p.m.", normalized=True) == 0.0
    assert eval_cli.compute_cer("Tufail", "Tufel") > 0.0

    case = {
        "id": "t1",
        "category": "indian_personal_names",
        "source": "human_mic",
        "reference": "My name is Tufail Ahmed.",
        "personal_names": ["Tufail", "Ahmed"],
        "is_held_out_name": True,
    }
    res_miss = eval_cli.score_utterance(case, "My name is Tufel Ahmed.")
    assert res_miss["exact_name_ok"] is False
    agg = eval_cli.aggregate_scores([res_miss])
    assert agg["unseen_name_accuracy"] == 0.0
    assert agg["reliability_warning"] is not None
    assert agg["raw_wer_p95"] is None


@pytest.mark.asyncio
async def test_monotonic_replay_scheduler_accuracy() -> None:
    pcm = b"\x00" * (640 * 10)  # 10 frames x 20 ms = 200 ms
    received: list[int] = []

    def _send(chunk: bytes) -> None:
        received.append(len(chunk))

    stats = await eval_cli.replay_pcm_monotonic(pcm, _send, frame_bytes=640, frame_interval_s=0.020)
    assert stats["frames_sent"] == 10
    assert all(sz == 640 for sz in received)
    assert stats["expected_duration_ms"] == 200.0
    assert stats["actual_duration_ms"] >= 160.0


def test_endpointing_simulation_matrix() -> None:
    rows = eval_cli.simulate_endpointing_candidates()
    by_vad = {r["vad_stop_secs"]: r for r in rows}
    assert by_vad[0.60]["effective_stt_wait_secs"] == 0.0
    assert by_vad[0.60]["stt_wait_collapsed_to_zero"] is True
    assert by_vad[0.40]["effective_stt_wait_secs"] == 0.0
    assert by_vad[0.30]["effective_stt_wait_secs"] == pytest.approx(0.05)
    assert by_vad[0.20]["effective_stt_wait_secs"] == pytest.approx(0.15)


def test_quick_20_manifest_and_config_matrix_isolation() -> None:
    manifest = json.loads(eval_cli.QUICK_20_MANIFEST.read_text(encoding="utf-8"))
    cases = manifest["cases"]
    assert len(cases) == 20
    assert all(c["source"] == "human_mic" for c in cases)

    # Personal names must never appear in production keyterms.
    agent = AgentConfig(
        agent_id=str(uuid.uuid4()),
        organization_id=str(uuid.uuid4()),
        name="City Dental",
        system_prompt="Dental assistant.",
        greeting_message=None,
        voice_id="aura-2-vesta-en",
    )
    prod_terms = {t.lower() for t in build_deepgram_keyterms(agent, enabled_tools={"check_appointment_availability"})}
    held_out = {n.lower() for c in cases if c.get("is_held_out_name") for n in c.get("personal_names", [])}
    assert prod_terms.isdisjoint(held_out)

    configs = eval_cli.build_stt_config_matrix(include_diagnostic=True)
    primary = [c for c in configs if not c["is_diagnostic"]]
    diagnostic = [c for c in configs if c["is_diagnostic"]]
    assert [c["id"] for c in primary] == ["A_baseline", "B_business_keyterms", "C_general_en", "D_multilingual"]
    assert [c["id"] for c in diagnostic] == ["E_diagnostic_known_names"]

    usage = eval_cli.estimate_benchmark_usage(cases, configs, fallback_seconds_per_case=3.5)
    assert usage["single_pass_audio_seconds"] == 70.0
    assert usage["total_billable_audio_seconds"] == 350.0
    assert usage["total_requests"] == 100
    assert usage["estimated_total_list_usd"] > usage["estimated_total_promo_usd"] > 0

    md = eval_cli.render_comparison_markdown(cases, configs, usage)
    assert "## Primary Accuracy Comparison (A–D)" in md
    assert "## Diagnostic Known-Name Experiment (E" in md
    assert "## Per-Utterance Comparison" in md
    assert "Raw WER" in md and "Norm WER" in md and "Held-Out Name" in md


def test_offline_endpointing_event_replay() -> None:
    streams = [
        {
            "case_id": "s_confirm",
            "speech_end_ms": 1000,
            "events": [{"t_ms": 1180, "is_final": True, "speech_final": True, "text": "Yes, go ahead."}],
            "expected_intent": "confirm",
        },
        {
            "case_id": "s_continued",
            "speech_end_ms": 1000,
            "events": [{"t_ms": 1150, "is_final": True, "speech_final": False, "text": "Yes, but change the patient's name."}],
            "expected_intent": "change_details",
            "continued_speech_after_ms": 500,
        },
        {
            "case_id": "s_empty",
            "speech_end_ms": 1000,
            "events": [],
        },
    ]
    rows = eval_cli.replay_endpointing_events(streams)
    by_vad = {r["vad_stop_secs"]: r for r in rows}
    assert set(by_vad.keys()) == {0.60, 0.40, 0.30, 0.20}
    assert by_vad[0.60]["continued_speech_protection"] == 1.0
    assert by_vad[0.20]["continued_speech_protection"] == 0.0
    assert by_vad[0.60]["confirmation_safety"] == 1.0
    assert by_vad[0.60]["empty_transcript_rate"] == pytest.approx(1 / 3, abs=0.001)
    assert all(r["mode"] == "simulated_from_captured_events" for r in rows)
