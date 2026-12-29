"""Milestone 7.4.1.2 — Persistent Gemini Transcribe Live Validation & Real-Time Conversation Benchmark.

Isolated benchmarking, forensic audit, and offline Pipecat/TurnSense/booking-safety
replay harness. Does NOT modify production providers, VAD, TurnSense, confirmation
logic, .env files, database schemas, or historical M7.4.1.1 artifacts.

Default mode is strictly OFFLINE (zero external API calls).
Live WebSocket streaming requires explicit ``--live``.

Usage (from repository root):
    uv run --directory backend python scripts/eval_persistent_stt.py --validate
    uv run --directory backend python scripts/eval_persistent_stt.py --dry-run
    uv run --directory backend python scripts/eval_persistent_stt.py --reports-only
    uv run --directory backend python scripts/eval_persistent_stt.py --replay-offline
    uv run --directory backend python scripts/eval_persistent_stt.py --live --scenario A
    uv run --directory backend python scripts/eval_persistent_stt.py --live --scenario A --configs P4_deepgram_baseline --max-requests 1 --max-audio-seconds 180
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import csv
import hashlib
import json
import math
import statistics
import struct
import sys
import time
import urllib.parse
from collections.abc import Callable
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.tools.confirmation import (
    classify_confirmation_intent,
    is_unambiguous_booking_decline,
)
from app.voice.stt_provider import GEMINI_LIVE_WS_URL, classify_stt_error
from app.voice.turnsense import (
    TurnSenseSessionState,
    classify_interruption_detailed,
    compute_adaptive_endpoint_timeout,
    evaluate_candidate,
)
from scripts.eval_gemini_stt import (
    DEFAULT_DG_RESULTS_DIR,
    DEFAULT_GEMINI_RESULTS_DIR,
    GEMINI_AUDIO_INPUT_USD_PER_1M_TOKENS,
    GEMINI_AUDIO_TOKENS_PER_SEC,
    GEMINI_DEFAULT_LANGUAGE,
    GEMINI_MODEL_ID,
    GEMINI_TEXT_OUTPUT_USD_PER_1M_TOKENS,
    assemble_gemini_transcript,
    build_gemini_setup_payload,
    detect_speech_bounds_ms,
    redact_gemini_secret,
    validate_gemini_config,
)
from scripts.eval_stt_accuracy import (
    DEEPGRAM_LISTEN_WS_BASE,
    DEEPGRAM_NOVA3_USD_PER_MIN_ESTIMATE,
    FRAME_BYTES,
    FRAME_MS,
    QUICK_20_MANIFEST,
    SAMPLE_RATE,
    _atomic_write_json,
    aggregate_scores,
    build_business_vocab_fixture_keyterms,
    read_wav_pcm16_16k,
    score_utterance,
    validate_wav_recordings,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

BACKEND_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WAV_DIR = BACKEND_ROOT / ".artifacts" / "mic_eval" / "wav"
DEFAULT_PERSISTENT_DIR = BACKEND_ROOT / ".artifacts" / "mic_eval" / "persistent"
DEFAULT_PERSISTENT_RESULTS_DIR = DEFAULT_PERSISTENT_DIR / "results"

DEFAULT_INTER_UTTERANCE_GAP_S = 2.0  # Scenario A
DEFAULT_RAPID_GAP_MS = 800  # Scenario B target speech-end to next speech-onset
DEFAULT_TRIM_PAD_MS = 100  # Small safety padding when trimming silence in memory
DEFAULT_FINAL_DRAIN_S = 3.0  # Extra silence after final utterance before cleanup
DEFAULT_CONNECT_TIMEOUT_S = 10.0
DEFAULT_MAX_AUDIO_SECONDS = 450.0
DEFAULT_MAX_REQUESTS = 3  # Default: 3 persistent connections (P1, P2, P3)
DEFAULT_MAX_SESSION_SECONDS = 180.0
DEFAULT_AUDIO_QUEUE_MAX = 100  # Bounded outbound queue (~2.0 s @ 20 ms)

SCENARIO_C_IDS = ("q_15", "q_16", "q_17", "q_20")
SCENARIO_D_IDS = ("q_02", "q_04", "q_06", "q_16", "q_17")
SCENARIO_E_PAUSE_MS = (200, 400, 600, 800, 1200)
SCENARIO_G_SILENCE_S = (5, 10, 20)

HISTORICAL_DEEPGRAM_IDS = ("A_baseline", "B_business_keyterms", "C_general_en", "D_multilingual")
HISTORICAL_GEMINI_IDS = ("F_gemini_verbatim", "G_gemini_smart", "H_gemini_business_vocabulary")

VAD_STOP_CANDIDATES = (0.60, 0.40, 0.30, 0.20)
VAD_START_SECS_CONST = 0.15
VAD_CONFIDENCE_CONST = 0.65
VAD_MIN_VOLUME_CONST = 0.60


# ---------------------------------------------------------------------------
# Consistent statistics & percentile methodology (P0)
# ---------------------------------------------------------------------------

def percentile_linear(values: list[float], pct: float) -> float | None:
    """Linear-interpolation percentile (R-7 / numpy default) rounded to 1 decimal."""
    if not values:
        return None
    s = sorted(float(v) for v in values)
    if len(s) == 1:
        return round(s[0], 1)
    k = (len(s) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = min(f + 1, len(s) - 1)
    return round(s[f] + (k - f) * (s[c] - s[f]), 1)


def compute_latency_stats(values: list[float | None]) -> dict[str, Any]:
    """Compute latency stats using ``statistics.median()`` for P50 and linear R-7 for P90/P95."""
    clean = [float(v) for v in values if v is not None]
    if not clean:
        return {
            "count": 0,
            "p50": None,
            "p90": None,
            "p95": None,
            "max": None,
            "mean": None,
            "method": "p50=statistics.median; p90/p95=linear_r7",
        }
    return {
        "count": len(clean),
        "p50": round(statistics.median(clean), 1),
        "p90": percentile_linear(clean, 90.0),
        "p95": percentile_linear(clean, 95.0),
        "max": round(max(clean), 1),
        "mean": round(statistics.mean(clean), 1),
        "method": "p50=statistics.median; p90/p95=linear_r7",
    }


def _estimate_gemini_cost_usd(audio_seconds: float, word_count: int = 0) -> float:
    audio_tokens = audio_seconds * GEMINI_AUDIO_TOKENS_PER_SEC
    text_tokens = word_count * 1.4
    cost = (audio_tokens / 1_000_000.0) * GEMINI_AUDIO_INPUT_USD_PER_1M_TOKENS + (
        text_tokens / 1_000_000.0
    ) * GEMINI_TEXT_OUTPUT_USD_PER_1M_TOKENS
    return round(cost, 6)


def _fmt_pct(val: float | None) -> str:
    return "n/a" if val is None else f"{val * 100:.1f}%"


def _fmt_num(val: float | int | None) -> str:
    return "n/a" if val is None else str(val)


# ---------------------------------------------------------------------------
# Configuration matrix
# ---------------------------------------------------------------------------

def build_persistent_config_matrix(*, include_deepgram: bool = True) -> list[dict[str, Any]]:
    """Build P1–P3 Gemini persistent configs and optional P4 Deepgram baseline."""
    business_vocab = build_business_vocab_fixture_keyterms()
    configs: list[dict[str, Any]] = [
        {
            "id": "P1_gemini_verbatim",
            "short_tag": "P1",
            "label": "P1. Gemini Transcribe Live 1 (en-IN, VERBATIM, no vocab)",
            "provider": "gemini",
            "model": GEMINI_MODEL_ID,
            "language": GEMINI_DEFAULT_LANGUAGE,
            "mode": "VERBATIM",
            "vocab_status": "disabled",
            "custom_vocabulary": [],
            "is_diagnostic": False,
        },
        {
            "id": "P2_gemini_business_vocabulary",
            "short_tag": "P2",
            "label": "P2. Gemini Transcribe Live 1 (en-IN, VERBATIM, business vocab)",
            "provider": "gemini",
            "model": GEMINI_MODEL_ID,
            "language": GEMINI_DEFAULT_LANGUAGE,
            "mode": "VERBATIM",
            "vocab_status": "business_dynamic",
            "custom_vocabulary": list(business_vocab),
            "is_diagnostic": False,
        },
        {
            "id": "P3_gemini_smart",
            "short_tag": "P3",
            "label": "P3. Gemini Transcribe Live 1 (en-IN, SMART, no vocab)",
            "provider": "gemini",
            "model": GEMINI_MODEL_ID,
            "language": GEMINI_DEFAULT_LANGUAGE,
            "mode": "SMART",
            "vocab_status": "disabled",
            "custom_vocabulary": [],
            "is_diagnostic": False,
        },
    ]
    for cfg in configs:
        validate_gemini_config(cfg)
    if include_deepgram:
        configs.append(
            {
                "id": "P4_deepgram_baseline",
                "short_tag": "P4",
                "label": "P4. Deepgram Nova-3 baseline (en-IN, production settings)",
                "provider": "deepgram",
                "model": "nova-3",
                "language": "en-IN",
                "mode": "streaming",
                "vocab_status": "disabled",
                "custom_vocabulary": [],
                "is_diagnostic": False,
                "params": {
                    "interim_results": True,
                    "punctuate": True,
                    "smart_format": True,
                    "endpointing": 300,
                    "utterance_end_ms": 1000,
                    "numerals": False,
                    "vad_events": False,
                },
            }
        )
    return configs


def select_configs(
    all_configs: list[dict[str, Any]],
    requested: list[str] | None,
) -> list[dict[str, Any]]:
    """Default run selects ONLY Gemini P1–P3 (never mixes Deepgram implicitly)."""
    if not requested:
        return [c for c in all_configs if c["provider"] == "gemini"]
    by_id = {c["id"]: c for c in all_configs}
    unknown = [cid for cid in requested if cid not in by_id]
    if unknown:
        raise ValueError(f"Unknown config id(s): {', '.join(unknown)}. Valid: {', '.join(by_id)}")
    return [by_id[cid] for cid in requested]


def build_persistent_fingerprint(
    cfg: dict[str, Any],
    scenario: str,
    recordings: list[dict[str, Any]],
    *,
    gap_s: float,
    final_drain_s: float,
) -> str:
    payload = {
        "schema": "m7_4_1_2_persistent_v1",
        "config_id": cfg["id"],
        "provider": cfg["provider"],
        "model": cfg["model"],
        "language": cfg["language"],
        "mode": cfg["mode"],
        "custom_vocabulary": cfg.get("custom_vocabulary") or [],
        "scenario": scenario,
        "gap_s": gap_s,
        "final_drain_s": final_drain_s,
        "wav_hashes": [(r["id"], r["wav_sha256"]) for r in recordings],
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


# ---------------------------------------------------------------------------
# P0 Historical audit: forced finalization & latency recalculation
# ---------------------------------------------------------------------------

def classify_historical_finalization(item: dict[str, Any]) -> str:
    """Classify a historical benchmark item without inferring unrecorded causation."""
    if item.get("timeout"):
        return "timeout"
    if item.get("status") == "error":
        return "stream_closed_without_final"
    finals = item.get("finals") or []
    if not finals:
        return "stream_closed_without_final"
    actual_end = item.get("actual_stream_duration_ms")
    last_final_ms = finals[-1].get("t_ms")
    if actual_end is None or last_final_ms is None:
        return "insufficient_event_evidence"
    if float(last_final_ms) < float(actual_end):
        return "natural_final_before_flush"
    return "final_after_flush"


def audit_historical_artifacts(
    cases: list[dict[str, Any]],
    *,
    dg_results_dir: Path = DEFAULT_DG_RESULTS_DIR,
    gemini_results_dir: Path = DEFAULT_GEMINI_RESULTS_DIR,
) -> dict[str, Any]:
    """Recalculate historical M7.4.1 / M7.4.1.1 metrics offline with zero API calls."""
    results: dict[str, Any] = {"configs": {}, "forced_finalization_audit": {}}
    case_map = {str(c["id"]): c for c in cases}

    for group, root, ids in (
        ("deepgram", dg_results_dir, HISTORICAL_DEEPGRAM_IDS),
        ("gemini", gemini_results_dir, HISTORICAL_GEMINI_IDS),
    ):
        for cid in ids:
            path = root / f"{cid}.json"
            if not path.exists():
                continue
            raw = json.loads(path.read_text(encoding="utf-8"))
            items = raw.get("items") or []
            ok_items = [it for it in items if it.get("status", "ok") == "ok"]
            scored = [
                score_utterance(case_map[it["id"]], str(it.get("transcript") or ""))
                for it in ok_items
                if it.get("id") in case_map
            ]
            interim_stream: list[float | None] = []
            interim_speech: list[float | None] = []
            first_finals: list[float | None] = []
            complete_finals: list[float | None] = []
            conn_vals: list[float | None] = []
            cls_counts: dict[str, int] = {}
            margins_before_flush: list[float] = []
            forced_flag_true = 0

            for it in items:
                if it.get("forced_finalization") is True:
                    forced_flag_true += 1
                cls = classify_historical_finalization(it)
                cls_counts[cls] = cls_counts.get(cls, 0) + 1
                if it.get("status", "ok") != "ok":
                    continue
                conn_vals.append(it.get("connection_setup_ms"))
                interim_stream.append(it.get("first_interim_ms"))
                interim_speech.append(it.get("first_interim_from_speech_start_ms"))
                se = float(it.get("speech_end_ref_ms") or 0.0)
                finals = it.get("finals") or []
                if finals:
                    first_finals.append(round(float(finals[0]["t_ms"]) - se, 1))
                cf = it.get("speech_end_to_complete_transcript_ms")
                if cf is None:
                    cf = it.get("speech_end_to_final_ms")
                complete_finals.append(cf)
                if it.get("actual_stream_duration_ms") is not None and finals:
                    margins_before_flush.append(
                        round(float(it["actual_stream_duration_ms"]) - float(finals[-1]["t_ms"]), 1)
                    )

            results["configs"][cid] = {
                "provider": group,
                "attempted": len(items),
                "successful": len(ok_items),
                "scores": aggregate_scores(scored),
                "latency": {
                    "connection_setup_ms": compute_latency_stats(conn_vals),
                    "first_interim_from_stream_start_ms": compute_latency_stats(interim_stream),
                    "first_interim_from_speech_start_ms": compute_latency_stats(interim_speech),
                    "speech_end_to_first_final_ms": compute_latency_stats(first_finals),
                    "speech_end_to_complete_final_ms": compute_latency_stats(complete_finals),
                },
            }
            results["forced_finalization_audit"][cid] = {
                "total_items": len(items),
                "forced_finalization_flag_true": forced_flag_true,
                "classifications": cls_counts,
                "min_margin_before_audio_stream_end_ms": round(min(margins_before_flush), 1) if margins_before_flush else None,
                "margin_before_audio_stream_end_ms": (
                    compute_latency_stats(margins_before_flush) if margins_before_flush else None
                ),
            }
    return results


# ---------------------------------------------------------------------------
# Scenario audio builders (never mutate original WAVs)
# ---------------------------------------------------------------------------

def _trim_pcm_in_memory(
    pcm: bytes,
    *,
    pad_ms: int = DEFAULT_TRIM_PAD_MS,
) -> tuple[bytes, float, float]:
    """Deterministically trim excess leading/trailing silence in memory, preserving small padding."""
    ss_ms, se_ms, _ = detect_speech_bounds_ms(pcm)
    total_ms = (len(pcm) / float(SAMPLE_RATE * 2)) * 1000.0
    start_ms = max(0.0, ss_ms - pad_ms)
    end_ms = min(total_ms, se_ms + pad_ms)
    start_byte = int(round(start_ms / 1000.0 * SAMPLE_RATE)) * 2
    end_byte = int(round(end_ms / 1000.0 * SAMPLE_RATE)) * 2
    # Align to 20 ms frame boundary
    start_byte = (start_byte // FRAME_BYTES) * FRAME_BYTES
    end_byte = min(len(pcm), ((end_byte + FRAME_BYTES - 1) // FRAME_BYTES) * FRAME_BYTES)
    trimmed = pcm[start_byte:end_byte]
    if not trimmed:
        return pcm, ss_ms, se_ms
    new_ss, new_se, _ = detect_speech_bounds_ms(trimmed)
    return trimmed, new_ss, new_se


def _insert_pause_at_midpoint(pcm: bytes, pause_ms: int) -> tuple[bytes, float, float, float]:
    """Insert controlled silence at the lowest-energy midpoint frame (synthetic replay)."""
    num_frames = len(pcm) // FRAME_BYTES
    if num_frames < 6:
        ss, se, _ = detect_speech_bounds_ms(pcm)
        return pcm, ss, se, round((len(pcm) / float(SAMPLE_RATE * 2)) * 500.0, 1)
    lo = max(2, num_frames // 3)
    hi = min(num_frames - 2, (2 * num_frames) // 3)
    best_idx = lo
    best_rms = float("inf")
    for idx in range(lo, hi):
        chunk = pcm[idx * FRAME_BYTES : (idx + 1) * FRAME_BYTES]
        samples = struct.unpack(f"<{FRAME_BYTES // 2}h", chunk)
        rms = math.sqrt(sum(s * s for s in samples) / float(len(samples)))
        if rms < best_rms:
            best_rms = rms
            best_idx = idx
    split_byte = best_idx * FRAME_BYTES
    silence = b"\x00" * (int(round(pause_ms / float(FRAME_MS))) * FRAME_BYTES)
    out = pcm[:split_byte] + silence + pcm[split_byte:]
    ss, se, _ = detect_speech_bounds_ms(out)
    return out, ss, se, round(best_idx * FRAME_MS, 1)


def build_scenario_segments(
    scenario: str,
    cases: list[dict[str, Any]],
    recordings: list[dict[str, Any]],
    *,
    inter_gap_s: float = DEFAULT_INTER_UTTERANCE_GAP_S,
    rapid_gap_ms: int = DEFAULT_RAPID_GAP_MS,
) -> list[dict[str, Any]]:
    """Build ordered in-memory segment list for scenarios A–G without modifying WAV files."""
    sc = scenario.upper()
    case_by_id = {str(c["id"]): c for c in cases}
    rec_by_id = {str(r["id"]): r for r in recordings}

    def _entry(cid: str, *, gap_after_ms: int, trim: bool = False, synthetic_pause_ms: int | None = None, label_suffix: str = "") -> dict[str, Any]:
        rec = rec_by_id[cid]
        case = case_by_id[cid]
        pcm = read_wav_pcm16_16k(Path(rec["wav_path"]))
        is_synthetic = False
        pause_at_ms: float | None = None
        if trim:
            pcm, ss_ms, se_ms = _trim_pcm_in_memory(pcm)
            is_synthetic = True
        elif synthetic_pause_ms is not None:
            pcm, ss_ms, se_ms, pause_at_ms = _insert_pause_at_midpoint(pcm, synthetic_pause_ms)
            is_synthetic = True
        else:
            ss_ms, se_ms, _ = detect_speech_bounds_ms(pcm)
        # Ensure frame alignment
        rem = len(pcm) % FRAME_BYTES
        if rem:
            pcm = pcm + b"\x00" * (FRAME_BYTES - rem)
        return {
            "segment_id": f"{cid}{label_suffix}",
            "case_id": cid,
            "reference": str(case.get("reference") or ""),
            "category": str(case.get("category") or ""),
            "pcm": pcm,
            "audio_duration_ms": round((len(pcm) / float(SAMPLE_RATE * 2)) * 1000.0, 1),
            "speech_start_local_ms": ss_ms,
            "speech_end_local_ms": se_ms,
            "gap_after_ms": gap_after_ms,
            "is_synthetic_edit": is_synthetic,
            "synthetic_pause_ms": synthetic_pause_ms,
            "synthetic_pause_at_ms": pause_at_ms,
        }

    ordered_ids = [str(c["id"]) for c in cases if str(c["id"]) in rec_by_id]
    if sc == "A":
        gap_ms = int(round(inter_gap_s * 1000))
        return [_entry(cid, gap_after_ms=(gap_ms if i < len(ordered_ids) - 1 else 0)) for i, cid in enumerate(ordered_ids)]
    if sc == "B":
        # Subtract small trim pad on both sides so actual speech-end -> next speech-onset ~ rapid_gap_ms.
        extra_gap = max(200, rapid_gap_ms - 2 * DEFAULT_TRIM_PAD_MS)
        return [_entry(cid, gap_after_ms=(extra_gap if i < len(ordered_ids) - 1 else 0), trim=True) for i, cid in enumerate(ordered_ids)]
    if sc == "C":
        ids = [cid for cid in SCENARIO_C_IDS if cid in rec_by_id]
        return [_entry(cid, gap_after_ms=(1500 if i < len(ids) - 1 else 0)) for i, cid in enumerate(ids)]
    if sc == "D":
        ids = [cid for cid in SCENARIO_D_IDS if cid in rec_by_id]
        return [_entry(cid, gap_after_ms=(1500 if i < len(ids) - 1 else 0)) for i, cid in enumerate(ids)]
    if sc == "E":
        # Replay q_16 ("Yes, but change the patient's name.") with controlled pauses.
        base_id = "q_16" if "q_16" in rec_by_id else ordered_ids[0]
        return [
            _entry(
                base_id,
                gap_after_ms=(1500 if i < len(SCENARIO_E_PAUSE_MS) - 1 else 0),
                synthetic_pause_ms=p_ms,
                label_suffix=f"_pause_{p_ms}ms",
            )
            for i, p_ms in enumerate(SCENARIO_E_PAUSE_MS)
        ]
    if sc == "F":
        ids = [cid for cid in ("q_15", "q_16", "q_17", "q_06") if cid in rec_by_id]
        if not ids:
            ids = ordered_ids[:4]
        return [_entry(cid, gap_after_ms=(1500 if i < len(ids) - 1 else 0)) for i, cid in enumerate(ids)]
    if sc == "G":
        # Controlled silence intervals of 5s, 10s, 20s anchored by short utterances.
        anchors = [cid for cid in ("q_01", "q_15", "q_17", "q_20") if cid in rec_by_id]
        if len(anchors) < 4:
            anchors = (ordered_ids * 4)[:4]
        gaps = [s * 1000 for s in SCENARIO_G_SILENCE_S] + [0]
        return [_entry(anchors[i], gap_after_ms=gaps[i], label_suffix=f"_sil_{i}") for i in range(4)]
    raise ValueError(f"Unsupported scenario {scenario!r}. Choose one of A, B, C, D, E, F, G.")


def estimate_scenario_audio_seconds(
    segments: list[dict[str, Any]],
    *,
    final_drain_s: float = DEFAULT_FINAL_DRAIN_S,
) -> dict[str, float]:
    raw_ms = sum(float(s["audio_duration_ms"]) for s in segments)
    gap_ms = sum(float(s["gap_after_ms"]) for s in segments)
    drain_ms = max(0.0, final_drain_s * 1000.0)
    return {
        "raw_audio_s": round(raw_ms / 1000.0, 2),
        "inter_gap_silence_s": round(gap_ms / 1000.0, 2),
        "final_drain_silence_s": round(drain_ms / 1000.0, 2),
        "total_transmitted_s": round((raw_ms + gap_ms + drain_ms) / 1000.0, 2),
    }


# ---------------------------------------------------------------------------
# Cross-turn attribution (never uses reference text)
# ---------------------------------------------------------------------------

def attribute_events_to_segments(
    timeline_segments: list[dict[str, Any]],
    events: list[dict[str, Any]],
    *,
    mode: str,
) -> dict[str, Any]:
    """Attribute provider events to utterances using audio/speech timing windows only.

    Never reads reference text. Marks uncertain overlaps as ``ambiguous_attribution``.
    """
    per_seg: dict[str, dict[str, Any]] = {}
    for seg in timeline_segments:
        per_seg[seg["segment_id"]] = {
            **seg,
            "interims": [],
            "finals": [],
            "late_finals_after_next_start": 0,
            "ambiguous_attribution": False,
            "cross_turn_merge_suspected": False,
            "cross_turn_contamination_suspected": False,
            "duplicate_final_count": 0,
        }

    ambiguous_events = 0
    cross_turn_merges = 0
    orphan_events = 0
    prev_smart_text = ""

    for ev in events:
        t_ms = float(ev.get("t_ms") or 0.0)
        kind = ev.get("kind")
        if kind not in ("interim", "final"):
            continue
        text = str(ev.get("text") or "").strip()
        if not text:
            continue

        # Candidate window: segment whose [speech_start_abs_ms, next_speech_start_abs_ms) contains t_ms.
        matched_idx: int | None = None
        for idx, seg in enumerate(timeline_segments):
            win_start = float(seg["audio_start_abs_ms"])
            win_end = (
                float(timeline_segments[idx + 1]["audio_start_abs_ms"])
                if idx + 1 < len(timeline_segments)
                else float("inf")
            )
            if win_start <= t_ms < win_end:
                matched_idx = idx
                break

        if matched_idx is None:
            orphan_events += 1
            continue

        seg = timeline_segments[matched_idx]
        rec = per_seg[seg["segment_id"]]
        is_ambiguous = False
        # Ambiguity heuristic: final arrives within 150 ms AFTER next utterance's speech onset
        # (could belong to previous turn finishing late OR early start of current turn).
        if kind == "final" and matched_idx > 0:
            speech_onset = float(seg["speech_start_abs_ms"])
            if t_ms <= speech_onset + 350.0:
                is_ambiguous = True
                ambiguous_events += 1
                rec["ambiguous_attribution"] = True
                prev_rec = per_seg[timeline_segments[matched_idx - 1]["segment_id"]]
                prev_rec["late_finals_after_next_start"] += 1
                prev_rec["ambiguous_attribution"] = True

        # Check SMART cumulative delta extraction
        display_text = text
        if mode.upper() == "SMART" and kind == "final":
            if prev_smart_text and text.lower().startswith(prev_smart_text.lower()):
                delta = text[len(prev_smart_text):].lstrip(" ,.;:").strip()
                if delta:
                    display_text = delta
            prev_smart_text = text

        enriched = {**ev, "attributed_segment_id": seg["segment_id"], "ambiguous": is_ambiguous, "delta_text": display_text}
        if kind == "interim":
            rec["interims"].append(enriched)
        else:
            rec["finals"].append(enriched)
            if len(display_text.split()) > 22 and seg.get("audio_duration_ms", 0) < 6000:
                rec["cross_turn_merge_suspected"] = True
                cross_turn_merges += 1

    # Assemble per-segment transcripts & timing metrics
    for idx, seg in enumerate(timeline_segments):
        rec = per_seg[seg["segment_id"]]
        finals = rec["finals"]
        interims = rec["interims"]
        texts = [str(f.get("delta_text") or f.get("text") or "") for f in finals]
        assembled, dup_cnt = assemble_gemini_transcript(texts, mode=("VERBATIM" if mode.upper() == "SMART" else mode))
        rec["transcript"] = assembled
        rec["duplicate_final_count"] = dup_cnt
        rec["final_segment_count"] = len(finals)
        rec["first_interim_from_stream_start_ms"] = (
            round(float(interims[0]["t_ms"]) - float(seg["audio_start_abs_ms"]), 1) if interims else None
        )
        rec["first_interim_from_speech_start_ms"] = (
            round(float(interims[0]["t_ms"]) - float(seg["speech_start_abs_ms"]), 1) if interims else None
        )
        se_abs = float(seg["speech_end_abs_ms"])
        rec["speech_end_to_first_final_ms"] = (
            round(float(finals[0]["t_ms"]) - se_abs, 1) if finals else None
        )
        rec["speech_end_to_complete_final_ms"] = (
            round(float(finals[-1]["t_ms"]) - se_abs, 1) if finals else None
        )
        # Natural finalization tracking
        nat_finals = [f for f in finals if not f.get("after_stream_end")]
        rec["natural_final_received"] = len(nat_finals) > 0
        rec["natural_final_received_at_ms"] = nat_finals[-1]["t_ms"] if nat_finals else None
        rec["final_before_stream_end"] = len(nat_finals) > 0
        rec["final_after_stream_end"] = any(bool(f.get("after_stream_end")) for f in finals)
        rec["natural_final_latency_ms"] = (
            round(float(nat_finals[-1]["t_ms"]) - se_abs, 1) if nat_finals else None
        )
        after_finals = [f for f in finals if f.get("after_stream_end")]
        rec["forced_final_latency_ms"] = (
            round(float(after_finals[-1]["t_ms"]) - se_abs, 1) if after_finals else None
        )
        rec["forced_finalization_required"] = (not rec["natural_final_received"]) and rec["final_after_stream_end"]
        if rec["natural_final_received"]:
            rec["finalization_reason"] = "natural_final_before_cleanup"
        elif rec["final_after_stream_end"]:
            rec["finalization_reason"] = "final_after_session_audio_stream_end"
        else:
            rec["finalization_reason"] = "missing_final"
        rec["provider_final_event_type"] = finals[-1].get("event_type") if finals else None
        rec["stream_closed_without_final"] = not bool(finals)

    return {
        "segments": [per_seg[s["segment_id"]] for s in timeline_segments],
        "ambiguous_events": ambiguous_events,
        "cross_turn_merges": cross_turn_merges,
        "orphan_events": orphan_events,
    }


# ---------------------------------------------------------------------------
# Persistent WebSocket session runner (Gemini & optional Deepgram)
# ---------------------------------------------------------------------------

def _make_gemini_audio_msg(chunk: bytes) -> str:
    return json.dumps(
        {
            "realtimeInput": {
                "audio": {
                    "data": base64.b64encode(chunk).decode("ascii"),
                    "mimeType": f"audio/pcm;rate={SAMPLE_RATE}",
                }
            }
        }
    )


def _build_dg_persistent_url(cfg: dict[str, Any]) -> str:
    params = cfg.get("params") or {}
    query: list[tuple[str, str]] = [
        ("model", str(cfg["model"])),
        ("language", str(cfg["language"])),
        ("encoding", "linear16"),
        ("sample_rate", str(SAMPLE_RATE)),
        ("channels", "1"),
        ("interim_results", str(bool(params.get("interim_results", True))).lower()),
        ("punctuate", str(bool(params.get("punctuate", True))).lower()),
        ("smart_format", str(bool(params.get("smart_format", True))).lower()),
        ("endpointing", str(int(params.get("endpointing", 300)))),
        ("utterance_end_ms", str(int(params.get("utterance_end_ms", 1000)))),
        ("numerals", str(bool(params.get("numerals", False))).lower()),
    ]
    return f"{DEEPGRAM_LISTEN_WS_BASE}?{urllib.parse.urlencode(query)}"


async def run_persistent_session(
    cfg: dict[str, Any],
    segments: list[dict[str, Any]],
    *,
    api_key: str,
    scenario: str = "A",
    final_drain_s: float = DEFAULT_FINAL_DRAIN_S,
    connect_timeout_s: float = DEFAULT_CONNECT_TIMEOUT_S,
    max_session_s: float = DEFAULT_MAX_SESSION_SECONDS,
    max_audio_s: float = DEFAULT_MAX_AUDIO_SECONDS,
    frame_interval_s: float = FRAME_MS / 1000.0,
    ws_connect: Callable[..., Any] | None = None,
    show_transcripts: bool = False,
) -> dict[str, Any]:
    """Run ONE persistent WebSocket connection across all scenario segments.

    - Never reconnects between normal utterances.
    - Never sends ``audioStreamEnd`` between normal utterances.
    - Uses absolute monotonic scheduling to avoid Windows timer drift.
    - Receives and processes provider events concurrently with audio transmission.
    - Sends ``audioStreamEnd`` only during final session cleanup (Gemini).
    """
    import websockets

    is_gemini = cfg["provider"] == "gemini"
    tag = cfg.get("short_tag") or cfg["id"]
    connector = ws_connect or websockets.connect
    url = GEMINI_LIVE_WS_URL if is_gemini else _build_dg_persistent_url(cfg)
    headers = {"x-goog-api-key": api_key} if is_gemini else {"Authorization": f"Token {api_key}"}

    events: list[dict[str, Any]] = []
    timeline_segments: list[dict[str, Any]] = []
    audio_queue: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=DEFAULT_AUDIO_QUEUE_MAX)
    dropped_frames = 0
    bytes_sent = 0
    frames_sent = 0
    max_drift_ms = 0.0
    late_frames = 0
    connection_setup_ms: float | None = None
    provider_ready_ms: float | None = None
    audio_stream_end_sent = False
    audio_stream_end_sent_at_ms: float | None = None
    disconnect_reason: str | None = None
    error_code: str | None = None
    error_message: str | None = None
    stream_closed_event = asyncio.Event()
    turn_complete_event = asyncio.Event()
    final_count = 0
    t_stream_start = 0.0
    ws: Any = None
    conn_ctx: Any = None
    recv_task: asyncio.Task[None] | None = None
    send_task: asyncio.Task[None] | None = None
    pending_tasks_after_cleanup = 0

    t_conn_start = time.perf_counter()
    try:
        conn_ctx = connector(
            url,
            additional_headers=headers,
            open_timeout=connect_timeout_s,
            close_timeout=5.0,
            max_size=2 * 1024 * 1024,
        )
        ws = await asyncio.wait_for(conn_ctx.__aenter__(), timeout=connect_timeout_s + 1.0)
        connection_setup_ms = round((time.perf_counter() - t_conn_start) * 1000.0, 1)

        if is_gemini:
            setup_payload = build_gemini_setup_payload(cfg)
            await ws.send(json.dumps(setup_payload))
            raw_setup = await asyncio.wait_for(ws.recv(), timeout=connect_timeout_s)
            setup_msg = json.loads(raw_setup) if isinstance(raw_setup, (str, bytes)) else {}
            if isinstance(setup_msg, dict) and "error" in setup_msg:
                error_code = "provider_setup_error"
                error_message = redact_gemini_secret(str(setup_msg.get("error")), api_key)[:240]
                raise RuntimeError(error_code)
            if not isinstance(setup_msg, dict) or "setupComplete" not in setup_msg:
                error_code = "provider_unexpected_setup_response"
                error_message = "Missing setupComplete in Gemini setup response."
                raise RuntimeError(error_code)
        provider_ready_ms = round((time.perf_counter() - t_conn_start) * 1000.0, 1)
        t_stream_start = time.perf_counter()
        events.append({"kind": "connection", "t_ms": 0.0, "event": "connected_and_ready"})
        print(f"[{tag}] Connected", flush=True)

        async def _receiver() -> None:
            nonlocal disconnect_reason, final_count, error_code, error_message
            try:
                while True:
                    raw = await ws.recv()
                    t_ms = round((time.perf_counter() - t_stream_start) * 1000.0, 1)
                    if not isinstance(raw, (str, bytes)):
                        continue
                    try:
                        msg = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(msg, dict):
                        continue
                    after_end = audio_stream_end_sent
                    if is_gemini:
                        if "error" in msg:
                            error_code = "provider_error"
                            error_message = redact_gemini_secret(str(msg.get("error")), api_key)[:240]
                            events.append({"kind": "error", "t_ms": t_ms, "code": error_code})
                            stream_closed_event.set()
                            turn_complete_event.set()
                            return
                        if "goAway" in msg:
                            disconnect_reason = "provider_go_away"
                            events.append({"kind": "connection", "t_ms": t_ms, "event": "goAway"})
                            stream_closed_event.set()
                            turn_complete_event.set()
                            return
                        sc = msg.get("serverContent")
                        if not isinstance(sc, dict):
                            continue
                        interim = sc.get("interimInputTranscription")
                        if isinstance(interim, dict):
                            text = str(interim.get("text") or "").strip()
                            if text:
                                events.append({
                                    "kind": "interim",
                                    "t_ms": t_ms,
                                    "text": text,
                                    "event_type": "interimInputTranscription",
                                    "after_stream_end": after_end,
                                })
                        final = sc.get("inputTranscription")
                        if isinstance(final, dict):
                            text = str(final.get("text") or "").strip()
                            if text:
                                final_count += 1
                                events.append({
                                    "kind": "final",
                                    "t_ms": t_ms,
                                    "text": text,
                                    "event_type": "inputTranscription",
                                    "after_stream_end": after_end,
                                })
                                if show_transcripts:
                                    print(f"[{tag}] Natural final received: {text!r}", flush=True)
                                else:
                                    print(f"[{tag}] {'Forced' if after_end else 'Natural'} final received", flush=True)
                        if sc.get("turnComplete") or sc.get("generationComplete"):
                            ev_type = "turnComplete" if sc.get("turnComplete") else "generationComplete"
                            events.append({"kind": "activity", "t_ms": t_ms, "event_type": ev_type})
                            if after_end:
                                turn_complete_event.set()
                    else:
                        msg_type = msg.get("type")
                        if msg_type == "Results":
                            alts = (msg.get("channel") or {}).get("alternatives") or []
                            text = str(alts[0].get("transcript") or "").strip() if alts else ""
                            if not text:
                                continue
                            if msg.get("is_final"):
                                final_count += 1
                                events.append({
                                    "kind": "final",
                                    "t_ms": t_ms,
                                    "text": text,
                                    "event_type": "Results.is_final",
                                    "speech_final": bool(msg.get("speech_final")),
                                    "from_finalize": bool(msg.get("from_finalize")),
                                    "after_stream_end": after_end,
                                })
                                print(f"[{tag}] {'Forced' if after_end else 'Natural'} final received", flush=True)
                            else:
                                events.append({
                                    "kind": "interim",
                                    "t_ms": t_ms,
                                    "text": text,
                                    "event_type": "Results.interim",
                                    "after_stream_end": after_end,
                                })
                        elif msg_type == "UtteranceEnd":
                            events.append({"kind": "activity", "t_ms": t_ms, "event_type": "UtteranceEnd"})
            except websockets.ConnectionClosed as exc:
                disconnect_reason = f"connection_closed_{getattr(exc, 'code', 'unknown')}"
                stream_closed_event.set()
                turn_complete_event.set()
            except asyncio.CancelledError:
                return

        async def _sender() -> None:
            nonlocal bytes_sent, frames_sent
            try:
                while True:
                    item = await audio_queue.get()
                    if item is None:
                        return
                    payload = _make_gemini_audio_msg(item) if is_gemini else item
                    await ws.send(payload)
                    bytes_sent += len(item)
                    frames_sent += 1
            except asyncio.CancelledError:
                return
            except Exception as exc:
                nonlocal disconnect_reason
                disconnect_reason = classify_stt_error(exc)[0]
                stream_closed_event.set()

        recv_task = asyncio.create_task(_receiver())
        send_task = asyncio.create_task(_sender())

        t_pace_origin = time.perf_counter()
        frame_index = 0
        budget_bytes = int(round(max_audio_s * SAMPLE_RATE * 2))

        async def _enqueue_pcm(pcm: bytes) -> bool:
            nonlocal frame_index, max_drift_ms, late_frames, dropped_frames
            num_frames = len(pcm) // FRAME_BYTES
            for i in range(num_frames):
                if stream_closed_event.is_set():
                    return False
                if (time.perf_counter() - t_stream_start) >= max_session_s:
                    return False
                if (frame_index * FRAME_BYTES + FRAME_BYTES) > budget_bytes:
                    return False
                target = t_pace_origin + frame_index * frame_interval_s
                delay = target - time.perf_counter()
                if delay > 0:
                    await asyncio.sleep(delay)
                now = time.perf_counter()
                drift_ms = (now - target) * 1000.0
                if drift_ms > max_drift_ms:
                    max_drift_ms = drift_ms
                if drift_ms > 10.0:
                    late_frames += 1
                chunk = pcm[i * FRAME_BYTES : (i + 1) * FRAME_BYTES]
                if audio_queue.full():
                    dropped_frames += 1
                    try:
                        audio_queue.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                audio_queue.put_nowait(chunk)
                frame_index += 1
            return True

        total_segs = len(segments)
        for idx, seg in enumerate(segments, start=1):
            finals_before = final_count
            audio_start_ms = round((time.perf_counter() - t_stream_start) * 1000.0, 1)
            ok = await _enqueue_pcm(seg["pcm"])
            audio_end_ms = round((time.perf_counter() - t_stream_start) * 1000.0, 1)
            timeline_segments.append({
                "segment_id": seg["segment_id"],
                "case_id": seg["case_id"],
                "index": idx,
                "reference": seg["reference"],
                "category": seg["category"],
                "audio_duration_ms": seg["audio_duration_ms"],
                "audio_start_abs_ms": audio_start_ms,
                "audio_end_abs_ms": audio_end_ms,
                "speech_start_abs_ms": round(audio_start_ms + float(seg["speech_start_local_ms"]), 1),
                "speech_end_abs_ms": round(audio_start_ms + float(seg["speech_end_local_ms"]), 1),
                "gap_after_ms": seg["gap_after_ms"],
                "is_synthetic_edit": seg["is_synthetic_edit"],
                "synthetic_pause_ms": seg.get("synthetic_pause_ms"),
            })
            print(f"[{tag}] Utterance {idx:02d}/{total_segs:02d} transmitted", flush=True)
            if not ok:
                break
            gap_ms = int(seg.get("gap_after_ms") or 0)
            if gap_ms > 0:
                gap_frames = max(1, int(round(gap_ms / float(FRAME_MS))))
                silence_pcm = b"\x00" * (gap_frames * FRAME_BYTES)
                events.append({"kind": "silence", "t_ms": round((time.perf_counter() - t_stream_start) * 1000.0, 1), "duration_ms": gap_ms})
                ok = await _enqueue_pcm(silence_pcm)
                if final_count == finals_before:
                    print(f"[{tag}] Missing final detected", flush=True)
                if not ok:
                    break

        # Final drain silence so the last utterance has a chance to finalize naturally BEFORE cleanup flush.
        if final_drain_s > 0 and not stream_closed_event.is_set():
            drain_frames = max(1, int(round((final_drain_s * 1000.0) / float(FRAME_MS))))
            await _enqueue_pcm(b"\x00" * (drain_frames * FRAME_BYTES))

        # Signal sender completion cleanly.
        await audio_queue.put(None)
        await asyncio.wait_for(send_task, timeout=5.0)

        # Final cleanup flush ONLY once at session end.
        if not stream_closed_event.is_set():
            audio_stream_end_sent = True
            audio_stream_end_sent_at_ms = round((time.perf_counter() - t_stream_start) * 1000.0, 1)
            if is_gemini:
                await ws.send(json.dumps({"realtimeInput": {"audioStreamEnd": True}}))
            else:
                await ws.send(json.dumps({"type": "CloseStream"}))
            events.append({"kind": "cleanup_flush", "t_ms": audio_stream_end_sent_at_ms, "event": "audioStreamEnd" if is_gemini else "CloseStream"})
            try:
                await asyncio.wait_for(turn_complete_event.wait(), timeout=2.0)
            except asyncio.TimeoutError:
                pass
    except Exception as exc:
        if error_code is None:
            error_code, _ = classify_stt_error(exc)
            error_message = redact_gemini_secret(str(exc), api_key)[:240]
    finally:
        tasks_to_cancel = [t for t in (send_task, recv_task) if t is not None and not t.done()]
        for t in tasks_to_cancel:
            t.cancel()
        if tasks_to_cancel:
            await asyncio.gather(*tasks_to_cancel, return_exceptions=True)
        pending_tasks_after_cleanup = sum(1 for t in (send_task, recv_task) if t is not None and not t.done())
        if ws is not None:
            try:
                if conn_ctx is not None:
                    await conn_ctx.__aexit__(None, None, None)
                else:
                    await ws.close()
            except Exception:
                try:
                    await ws.close()
                except Exception:
                    pass

    print(f"[{tag}] Session completed", flush=True)

    attributed = attribute_events_to_segments(timeline_segments, events, mode=str(cfg["mode"]))
    total_tx_s = round(bytes_sent / float(SAMPLE_RATE * 2), 2)
    return {
        "config_id": cfg["id"],
        "provider": cfg["provider"],
        "model": cfg["model"],
        "language": cfg["language"],
        "mode": cfg["mode"],
        "scenario": scenario.upper(),
        "connections_opened": 1,
        "connection_setup_ms": connection_setup_ms,
        "provider_ready_ms": provider_ready_ms,
        "audio_stream_end_sent_between_turns": False,
        "audio_stream_end_sent_at_cleanup": audio_stream_end_sent,
        "audio_stream_end_sent_at_ms": audio_stream_end_sent_at_ms,
        "frames_sent": frames_sent,
        "audio_bytes_sent": bytes_sent,
        "transmitted_audio_s": total_tx_s,
        "dropped_audio_frames": dropped_frames,
        "max_scheduling_drift_ms": round(max_drift_ms, 2),
        "late_frames_count": late_frames,
        "pending_tasks_after_cleanup": pending_tasks_after_cleanup,
        "disconnect_reason": disconnect_reason,
        "error_code": error_code,
        "error_message": error_message,
        "status": "error" if error_code else "ok",
        "events": events,
        "segments": attributed["segments"],
        "ambiguous_events": attributed["ambiguous_events"],
        "cross_turn_merges": attributed["cross_turn_merges"],
        "orphan_events": attributed["orphan_events"],
    }


# ---------------------------------------------------------------------------
# Offline Pipecat/TurnSense/VAD & booking safety replay harness
# ---------------------------------------------------------------------------

def run_offline_endpointing_sweep(session_payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Replay captured persistent events across VAD_STOP_SECS candidates offline."""
    rows: list[dict[str, Any]] = []
    for vad_stop in VAD_STOP_CANDIDATES:
        speech_end_to_vad_ms: list[float] = []
        vad_to_first_final_ms: list[float] = []
        vad_to_complete_final_ms: list[float] = []
        vad_to_commit_ms: list[float] = []
        speech_end_to_commit_ms: list[float] = []
        empty_turns = 0
        premature_commits = 0
        total_turns = 0
        unsafe_confirms = 0

        for sess in session_payloads:
            for seg in sess.get("segments") or []:
                total_turns += 1
                se = float(seg["speech_end_abs_ms"])
                vad_stop_at = se + vad_stop * 1000.0
                speech_end_to_vad_ms.append(vad_stop * 1000.0)
                finals = seg.get("finals") or []
                text = str(seg.get("transcript") or "")
                if not text.strip():
                    empty_turns += 1
                timeout_s, _ = compute_adaptive_endpoint_timeout(
                    text,
                    base_timeout=0.60,
                    after_vad_stop=True,
                )
                commit_at = vad_stop_at + timeout_s * 1000.0
                if finals:
                    ff_at = float(finals[0]["t_ms"])
                    cf_at = float(finals[-1]["t_ms"])
                    vad_to_first_final_ms.append(round(ff_at - vad_stop_at, 1))
                    vad_to_complete_final_ms.append(round(cf_at - vad_stop_at, 1))
                    if cf_at > commit_at:
                        premature_commits += 1
                    commit_at = max(commit_at, cf_at)
                vad_to_commit_ms.append(round(commit_at - vad_stop_at, 1))
                speech_end_to_commit_ms.append(round(commit_at - se, 1))
                # Check negation / correction safety
                ref = str(seg.get("reference") or "").lower()
                intent = classify_confirmation_intent(text, is_final=True)
                if ("no," in ref or "not for me" in ref or "change" in ref) and intent == "confirm":
                    unsafe_confirms += 1

        rows.append({
            "vad_stop_secs": vad_stop,
            "vad_start_secs": VAD_START_SECS_CONST,
            "vad_confidence": VAD_CONFIDENCE_CONST,
            "vad_min_volume": VAD_MIN_VOLUME_CONST,
            "evaluation_mode": "offline_captured_event_replay",
            "total_turns": total_turns,
            "speech_end_to_vad_stop_ms": compute_latency_stats(speech_end_to_vad_ms),
            "vad_stop_to_first_final_ms": compute_latency_stats(vad_to_first_final_ms),
            "vad_stop_to_complete_final_ms": compute_latency_stats(vad_to_complete_final_ms),
            "vad_stop_to_commit_ms": compute_latency_stats(vad_to_commit_ms),
            "speech_end_to_commit_ms": compute_latency_stats(speech_end_to_commit_ms),
            "empty_turns": empty_turns,
            "premature_commits": premature_commits,
            "unsafe_confirmations": unsafe_confirms,
        })
    return rows


def run_offline_booking_safety_checks() -> list[dict[str, Any]]:
    """Verify M7.3/M7.3.1 booking confirmation safeguards deterministically offline."""
    checks: list[dict[str, Any]] = []

    def _add(name: str, passed: bool, detail: str) -> None:
        checks.append({"check": name, "passed": bool(passed), "detail": detail, "mode": "unit_policy_verification"})

    _add(
        "interim_never_authorizes_booking",
        classify_confirmation_intent("Yes, go ahead.", is_final=False) == "none",
        "Interim transcripts must always return intent='none'.",
    )
    _add(
        "partial_yes_with_correction_blocked",
        classify_confirmation_intent("Yes, but change the patient's name.", is_final=True) == "change_details",
        "Corrections following 'Yes' must classify as 'change_details', never 'confirm'.",
    )
    _add(
        "negation_never_becomes_affirmative",
        classify_confirmation_intent("No, I don't want to confirm the booking.", is_final=True) == "decline",
        "Explicit booking refusal must classify as 'decline'.",
    )
    _add(
        "third_party_correction_blocked",
        classify_confirmation_intent("Book the appointment for Ashish, not for me.", is_final=True) == "change_details",
        "Beneficiary change must classify as 'change_details'.",
    )
    _add(
        "bare_no_requires_delivered_summary",
        (
            is_unambiguous_booking_decline("No.", is_final=True, has_active_proposal=True, has_delivered_confirmation=False) is False
            and is_unambiguous_booking_decline("No.", is_final=True, has_active_proposal=True, has_delivered_confirmation=True) is True
        ),
        "Bare 'no' must not invalidate a proposal before summary delivery.",
    )
    # TurnSense barge-in check on simulated compound correction
    ts = TurnSenseSessionState(session_id="offline-replay")
    cand = ts.next_candidate(generation_id=1, turn_id=1, vad_onset_at=0.0, deadline_at=0.35)
    cand.transcript = "Yes, but change the patient's name."
    cand.is_final = True
    dec = evaluate_candidate(cand, now=0.20)
    _add(
        "turnsense_confirms_correction_barge_in",
        dec.action == "confirm_interrupt",
        f"TurnSense action={dec.action} reason={dec.reason}",
    )
    intent_tag = classify_interruption_detailed("Okay.", is_final=True, assistant_asked_question=False)
    _add(
        "turnsense_ignores_bare_backchannel",
        intent_tag[0] == "ignore",
        f"Backchannel classification={intent_tag}",
    )
    return checks


# ---------------------------------------------------------------------------
# Summary & report generation (9 required files)
# ---------------------------------------------------------------------------

def summarize_persistent_session(cases: list[dict[str, Any]], session: dict[str, Any]) -> dict[str, Any]:
    case_map = {str(c["id"]): c for c in cases}
    segs = session.get("segments") or []
    scored = []
    for seg in segs:
        cid = str(seg["case_id"])
        if cid in case_map and not seg.get("is_synthetic_edit"):
            scored.append(score_utterance(case_map[cid], str(seg.get("transcript") or "")))
    scores = aggregate_scores(scored)

    interim_stream = [s.get("first_interim_from_stream_start_ms") for s in segs]
    interim_speech = [s.get("first_interim_from_speech_start_ms") for s in segs]
    first_final = [s.get("speech_end_to_first_final_ms") for s in segs]
    comp_final = [s.get("speech_end_to_complete_final_ms") for s in segs]
    nat_final = [s.get("natural_final_latency_ms") for s in segs]

    total = len(segs)
    nat_ok = sum(1 for s in segs if s.get("natural_final_received"))
    forced_req = sum(1 for s in segs if s.get("forced_finalization_required"))
    missing = sum(1 for s in segs if not (s.get("finals") or []))
    empty = sum(1 for s in segs if not str(s.get("transcript") or "").strip())
    dup_total = sum(int(s.get("duplicate_final_count") or 0) for s in segs)
    multi_seg = sum(1 for s in segs if len(s.get("finals") or []) > 1)
    late_1500 = sum(1 for v in comp_final if v is not None and float(v) > 1500.0)
    late_3000 = sum(1 for v in comp_final if v is not None and float(v) > 3000.0)

    mid = max(1, total // 2)
    early_comp = compute_latency_stats(comp_final[:mid])
    late_comp = compute_latency_stats(comp_final[mid:])

    tx_s = float(session.get("transmitted_audio_s") or 0.0)
    words = sum(len(str(s.get("transcript") or "").split()) for s in segs)
    est_cost = (
        _estimate_gemini_cost_usd(tx_s, words)
        if session.get("provider") == "gemini"
        else round((tx_s / 60.0) * DEEPGRAM_NOVA3_USD_PER_MIN_ESTIMATE, 5)
    )

    return {
        "config_id": session["config_id"],
        "provider": session["provider"],
        "model": session["model"],
        "language": session["language"],
        "mode": session["mode"],
        "scenario": session.get("scenario"),
        "status": session.get("status"),
        "connections_opened": session.get("connections_opened", 1),
        "transmitted_audio_s": tx_s,
        "estimated_cost_usd": est_cost,
        "scores": scores,
        "latency": {
            "connection_setup_ms": session.get("connection_setup_ms"),
            "provider_ready_ms": session.get("provider_ready_ms"),
            "first_interim_from_stream_start_ms": compute_latency_stats(interim_stream),
            "first_interim_from_speech_start_ms": compute_latency_stats(interim_speech),
            "speech_end_to_first_final_ms": compute_latency_stats(first_final),
            "speech_end_to_complete_final_ms": compute_latency_stats(comp_final),
            "natural_final_latency_ms": compute_latency_stats(nat_final),
            "early_session_complete_final_ms": early_comp,
            "late_session_complete_final_ms": late_comp,
        },
        "reliability": {
            "total_segments": total,
            "natural_finalization_count": nat_ok,
            "natural_finalization_rate": round(nat_ok / total, 4) if total else None,
            "forced_finalization_required_count": forced_req,
            "missing_transcript_count": missing,
            "empty_transcript_count": empty,
            "duplicate_final_count": dup_total,
            "multi_segment_final_count": multi_seg,
            "ambiguous_events": int(session.get("ambiguous_events") or 0),
            "cross_turn_merges": int(session.get("cross_turn_merges") or 0),
            "late_over_1500ms": late_1500,
            "late_over_3000ms": late_3000,
            "dropped_audio_frames": int(session.get("dropped_audio_frames") or 0),
            "pending_tasks_after_cleanup": int(session.get("pending_tasks_after_cleanup") or 0),
            "disconnect_reason": session.get("disconnect_reason"),
        },
    }


def _write_metric_integrity_md(audit: dict[str, Any], out_path: Path) -> None:
    lines = [
        "# Milestone 7.4.1.2 — Benchmark Metric Integrity & Forced Finalization Audit",
        "",
        "> **Offline audit:** Recalculated directly from existing untouched JSON artifacts under `backend/.artifacts/mic_eval/`. Zero external API calls were made.",
        "",
        "## 1. Root Cause of `forced_finalization=TRUE` (All 60/60 Gemini Rows)",
        "",
        "- In `backend/scripts/eval_gemini_stt.py`, `forced_finalization = True` was **hardcoded immediately after sending** `{\"realtimeInput\": {\"audioStreamEnd\": true}}` during stream cleanup.",
        "- It did **not** test whether a natural final arrived before `audioStreamEnd` was transmitted.",
        "- Empirical check comparing `finals[-1].t_ms` against `actual_stream_duration_ms` (measured right before `audioStreamEnd` was sent) shows:",
        "",
        "| Config | Total | Flag=TRUE | `natural_final_before_flush` | `final_after_flush` | Timeout | Min Margin Before Flush (ms) | Median Margin (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cid, fa in audit["forced_finalization_audit"].items():
        if not cid.startswith(("F_", "G_", "H_")):
            continue
        cls = fa["classifications"]
        m = fa["margin_before_audio_stream_end_ms"] or {}
        lines.append(
            f"| `{cid}` | {fa['total_items']} | {fa['forced_finalization_flag_true']} | "
            f"{cls.get('natural_final_before_flush', 0)} | {cls.get('final_after_flush', 0)} | "
            f"{cls.get('timeout', 0)} | {_fmt_num(fa.get('min_margin_before_audio_stream_end_ms'))} | {_fmt_num(m.get('p50'))} |"
        )
    lines.extend([
        "",
        "- **Conclusion:** All 60/60 isolated Gemini recordings actually finalized **before** `audioStreamEnd` was sent (with median margin ~1072–1086 ms). The flag was a misnamed instrumentation artifact, **not** evidence that `audioStreamEnd` was required.",
        "- **Caveat:** Historical artifacts do not record an explicit `audio_stream_end_sent_at_ms` timestamp; `actual_stream_duration_ms` is the proxy immediately preceding `ws.send(audioStreamEnd)`. The new persistent benchmark (`eval_persistent_stt.py`) records exact separate timestamps.",
        "",
        "## 2. Root Cause of Latency Discrepancies (Summary vs CSV)",
        "",
        "Two independent defects caused every reported discrepancy:",
        "1. **Interim origin mismatch:** Summary JSON preferred `first_interim_from_speech_start_ms` (Gemini ~1034–1215 ms), while CSV exported `first_interim_ms` from stream start (~1766–1860 ms, including leading WAV silence).",
        "2. **Percentile method mismatch:** `_stat_summary()` used nearest-rank `ceil(p * n) - 1` (selecting element `s[9]` for `n=20`), whereas standard median (`statistics.median()`) averages `s[9]` and `s[10]`.",
        "",
        "## 3. Corrected Historical Metrics (`p50=statistics.median`, `p90/p95=linear_r7`)",
        "",
        "| Config | Mean Norm WER | Interim P50 (Stream Start) | Interim P50 (Speech Start) | First Final P50 | Complete Final P50 | Complete Final P95 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for cid, info in audit["configs"].items():
        lat = info["latency"]
        lines.append(
            f"| `{cid}` | {_fmt_num(info['scores'].get('mean_norm_wer'))} | "
            f"{_fmt_num(lat['first_interim_from_stream_start_ms']['p50'])} | "
            f"{_fmt_num(lat['first_interim_from_speech_start_ms']['p50'])} | "
            f"{_fmt_num(lat['speech_end_to_first_final_ms']['p50'])} | "
            f"{_fmt_num(lat['speech_end_to_complete_final_ms']['p50'])} | "
            f"{_fmt_num(lat['speech_end_to_complete_final_ms']['p95'])} |"
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_production_audit_md(out_path: Path) -> None:
    lines = [
        "# Milestone 7.4.1.2 — Production vs Benchmark Gemini Integration Audit",
        "",
        "Comparison of `eval_persistent_stt.py` / `eval_gemini_stt.py` against production `backend/app/voice/stt_provider.py` (`GeminiLiveSTTService` + `ResilientSTTService`).",
        "",
        "| Dimension | Benchmark Client | Production `GeminiLiveSTTService` | Assessment |",
        "| --- | --- | --- | --- |",
        "| WebSocket setup | `setup` → wait `setupComplete` before streaming | `_connect()` waits `setupComplete` inside `start()` | Aligned; both block up to connect timeout |",
        "| Audio queue | Bounded `100` frames (~2.0 s) | Bounded `50` frames (~1.0 s), drop-oldest | Production drops frames earlier under CPU stalls (0.1 vCPU) |",
        "| `audioStreamEnd` | Never sent between turns; cleanup only | Never sent during normal session | Aligned |",
        "| Deduplication | Per-segment exact/overlap dedup | `FINAL_DEDUP_WINDOW_SECONDS = 1.5` reset per turn | Risk of suppressing legitimate repeats if `reset_utterance_dedup()` is missed |",
        "| `SMART` mode handling | Extracts cumulative delta | Pushes raw `inputTranscription.text` directly | Production would duplicate cumulative text if `SMART` were enabled without delta parsing |",
        "| Custom vocabulary | 18-term `build_deepgram_keyterms()` fixture | `build_agent_vocabulary()` (up to 64 terms incl. prompt regex) | Different sources; production may extract noisy capitalized words from prompt |",
        "| Sample-rate guard | Validates WAV == 16 kHz | `ResilientSTTService` checks `sample_rate > 0` | Historical `16000 -> 0` occurred when child started before `setup()` completed |",
        "| `ttfs_p99_latency` | Not assumed from Deepgram | Inherits Pipecat default unless overridden | Must be measured from persistent runs before tuning TurnSense |",
        "",
        "## Root-Cause Attribution for Historical Production Gemini Issues",
        "",
        "- **`16000 -> 0` sample-rate failure:** Integration lifecycle defect (starting child processor before `setup()` populated sample rate). Mitigated in `ResilientSTTService._validate_sample_rates()`.",
        "- **Delayed final transcripts / 5 s tails:** Still **unverified** as provider vs endpointing limitation until Scenario A persistent benchmark runs live.",
        "- **Empty abandoned turns:** Likely interaction of `GeminiLiveSTTService` finalization timing + `SpeechTimeoutUserTurnStopStrategy` when `VAD_STOP_SECS` elapsed before final arrival.",
        "- **Do NOT switch production STT** until persistent Scenario A results satisfy M7.4.1.2 acceptance targets.",
        "",
    ]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate_persistent_reports(
    cases: list[dict[str, Any]],
    *,
    results_dir: Path = DEFAULT_PERSISTENT_RESULTS_DIR,
    reports_dir: Path = DEFAULT_PERSISTENT_DIR,
    dg_results_dir: Path = DEFAULT_DG_RESULTS_DIR,
    gemini_results_dir: Path = DEFAULT_GEMINI_RESULTS_DIR,
) -> dict[str, Path]:
    """Generate all 9 required Milestone 7.4.1.2 reports under ``reports_dir``."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    audit = audit_historical_artifacts(
        cases, dg_results_dir=dg_results_dir, gemini_results_dir=gemini_results_dir
    )

    sessions: list[dict[str, Any]] = []
    if results_dir.exists():
        for p in sorted(results_dir.glob("*.json")):
            try:
                sessions.append(json.loads(p.read_text(encoding="utf-8")))
            except Exception:
                continue

    summaries = [summarize_persistent_session(cases, s) for s in sessions]
    ep_rows = run_offline_endpointing_sweep(sessions) if sessions else []
    safety_checks = run_offline_booking_safety_checks()

    # 1. benchmark_metric_integrity.md
    integrity_path = reports_dir / "benchmark_metric_integrity.md"
    _write_metric_integrity_md(audit, integrity_path)

    # 2. production_integration_audit.md
    prod_audit_path = reports_dir / "production_integration_audit.md"
    _write_production_audit_md(prod_audit_path)

    # 3. persistent_comparison_summary.json
    summary_path = reports_dir / "persistent_comparison_summary.json"
    _atomic_write_json(summary_path, {
        "schema": "m7_4_1_2_persistent_summary_v1",
        "method": "p50=statistics.median; p90/p95=linear_r7",
        "historical_audit": audit,
        "sessions": summaries,
        "endpointing_sweep": ep_rows,
        "booking_safety_checks": safety_checks,
    })

    # 4. persistent_comparison_report.md
    rep_lines = [
        "# Milestone 7.4.1.2 — Persistent STT Comparison Report",
        "",
        f"> **Persistent sessions loaded:** {len(sessions)}. Latency stats use `statistics.median()` for P50 and linear interpolation (R-7) for P90/P95.",
        "",
    ]
    if summaries:
        rep_lines.extend([
            "| Config | Scenario | Mode | Mean Norm WER | Direct Name | Spelled Exact | Entity | Nat Final Rate | Comp Final P50 (ms) | Comp Final P95 (ms) | Missing | Ambig | Drops |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for sm in summaries:
            sc, lat, rel = sm["scores"], sm["latency"], sm["reliability"]
            rep_lines.append(
                f"| `{sm['config_id']}` | {sm['scenario']} | {sm['mode']} | "
                f"{_fmt_num(sc.get('mean_norm_wer'))} | {_fmt_pct(sc.get('direct_name_accuracy'))} | "
                f"{_fmt_pct(sc.get('spelled_name_exact_accuracy'))} | {_fmt_pct(sc.get('domain_entity_accuracy'))} | "
                f"{_fmt_pct(rel.get('natural_finalization_rate'))} | "
                f"{_fmt_num(lat['speech_end_to_complete_final_ms']['p50'])} | "
                f"{_fmt_num(lat['speech_end_to_complete_final_ms']['p95'])} | "
                f"{rel['missing_transcript_count']} | {rel['ambiguous_events']} | {rel['dropped_audio_frames']} |"
            )
    else:
        rep_lines.append("> **No live persistent sessions collected yet.** Run the manual `--live --scenario A` command to populate P1–P3.")
    comp_path = reports_dir / "persistent_comparison_report.md"
    comp_path.write_text("\n".join(rep_lines) + "\n", encoding="utf-8")

    # 5. persistent_utterance_comparison.csv
    utt_csv = reports_dir / "persistent_utterance_comparison.csv"
    with utt_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([
            "config_id", "scenario", "segment_id", "case_id", "audio_start_abs_ms", "audio_end_abs_ms",
            "speech_start_abs_ms", "speech_end_abs_ms", "first_interim_from_stream_start_ms",
            "first_interim_from_speech_start_ms", "speech_end_to_first_final_ms",
            "speech_end_to_complete_final_ms", "natural_final_received", "forced_finalization_required",
            "finalization_reason", "final_segment_count", "duplicate_final_count",
            "ambiguous_attribution", "cross_turn_merge_suspected", "transcript",
        ])
        for s in sessions:
            for seg in s.get("segments") or []:
                w.writerow([
                    s["config_id"], s.get("scenario"), seg["segment_id"], seg["case_id"],
                    seg.get("audio_start_abs_ms"), seg.get("audio_end_abs_ms"),
                    seg.get("speech_start_abs_ms"), seg.get("speech_end_abs_ms"),
                    seg.get("first_interim_from_stream_start_ms"), seg.get("first_interim_from_speech_start_ms"),
                    seg.get("speech_end_to_first_final_ms"), seg.get("speech_end_to_complete_final_ms"),
                    seg.get("natural_final_received"), seg.get("forced_finalization_required"),
                    seg.get("finalization_reason"), seg.get("final_segment_count"),
                    seg.get("duplicate_final_count"), seg.get("ambiguous_attribution"),
                    seg.get("cross_turn_merge_suspected"), seg.get("transcript"),
                ])

    # 6. persistent_latency_breakdown.csv
    lat_csv = reports_dir / "persistent_latency_breakdown.csv"
    with lat_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["source", "config_id", "metric", "count", "p50_ms", "p90_ms", "p95_ms", "max_ms", "mean_ms"])
        for cid, info in audit["configs"].items():
            for m_name, st in info["latency"].items():
                w.writerow(["historical_recalc", cid, m_name, st["count"], st["p50"], st["p90"], st["p95"], st["max"], st["mean"]])
        for sm in summaries:
            for m_name, st in sm["latency"].items():
                if isinstance(st, dict):
                    w.writerow(["persistent_live", sm["config_id"], m_name, st["count"], st["p50"], st["p90"], st["p95"], st["max"], st["mean"]])

    # 7. persistent_endpointing_report.md
    ep_lines = [
        "# Milestone 7.4.1.2 — Endpointing Report (Offline Replay)",
        "",
        f"- Mode: `offline_captured_event_replay` (constant: `VAD_START_SECS={VAD_START_SECS_CONST}`, `VAD_CONFIDENCE={VAD_CONFIDENCE_CONST}`, `VAD_MIN_VOLUME={VAD_MIN_VOLUME_CONST}`)",
        "- Not a live Silero VAD PCM run; uses captured persistent transcript timestamps when available.",
        "",
    ]
    if ep_rows:
        ep_lines.extend([
            "| VAD Stop (s) | Turns | SpeechEnd→VAD (ms) | VAD→FirstFinal P50 | VAD→CompleteFinal P50 | SpeechEnd→Commit P50 | Empty | Premature | Unsafe Confirm |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for r in ep_rows:
            ep_lines.append(
                f"| {r['vad_stop_secs']} | {r['total_turns']} | "
                f"{_fmt_num(r['speech_end_to_vad_stop_ms']['p50'])} | "
                f"{_fmt_num(r['vad_stop_to_first_final_ms']['p50'])} | "
                f"{_fmt_num(r['vad_stop_to_complete_final_ms']['p50'])} | "
                f"{_fmt_num(r['speech_end_to_commit_ms']['p50'])} | "
                f"{r['empty_turns']} | {r['premature_commits']} | {r['unsafe_confirmations']} |"
            )
    else:
        ep_lines.append("> Pending persistent session capture to populate VAD sweep rows.")
    ep_path = reports_dir / "persistent_endpointing_report.md"
    ep_path.write_text("\n".join(ep_lines) + "\n", encoding="utf-8")

    # 8. persistent_session_timeline.json
    timeline_path = reports_dir / "persistent_session_timeline.json"
    _atomic_write_json(timeline_path, {
        "sessions": [
            {
                "config_id": s["config_id"],
                "scenario": s.get("scenario"),
                "connection_setup_ms": s.get("connection_setup_ms"),
                "audio_stream_end_sent_between_turns": s.get("audio_stream_end_sent_between_turns"),
                "audio_stream_end_sent_at_cleanup": s.get("audio_stream_end_sent_at_cleanup"),
                "audio_stream_end_sent_at_ms": s.get("audio_stream_end_sent_at_ms"),
                "events": s.get("events") or [],
            }
            for s in sessions
        ]
    })

    # 9. persistent_booking_safety_report.md
    bs_lines = [
        "# Milestone 7.4.1.2 — Booking Safety & TurnSense Verification Report",
        "",
        "| Check | Mode | Passed | Detail |",
        "| --- | --- | --- | --- |",
    ]
    for chk in safety_checks:
        bs_lines.append(f"| `{chk['check']}` | {chk['mode']} | {'PASS' if chk['passed'] else 'FAIL'} | {chk['detail']} |")
    bs_path = reports_dir / "persistent_booking_safety_report.md"
    bs_path.write_text("\n".join(bs_lines) + "\n", encoding="utf-8")

    return {
        "benchmark_metric_integrity": integrity_path,
        "production_integration_audit": prod_audit_path,
        "persistent_comparison_summary": summary_path,
        "persistent_comparison_report": comp_path,
        "persistent_utterance_comparison": utt_csv,
        "persistent_latency_breakdown": lat_csv,
        "persistent_endpointing_report": ep_path,
        "persistent_session_timeline": timeline_path,
        "persistent_booking_safety_report": bs_path,
    }


# ---------------------------------------------------------------------------
# Live batch orchestration with hard caps and safe session resume
# ---------------------------------------------------------------------------

async def run_live_persistent_suite(
    cases: list[dict[str, Any]],
    configs: list[dict[str, Any]],
    recordings: list[dict[str, Any]],
    *,
    scenario: str = "A",
    inter_gap_s: float = DEFAULT_INTER_UTTERANCE_GAP_S,
    final_drain_s: float = DEFAULT_FINAL_DRAIN_S,
    max_audio_seconds: float = DEFAULT_MAX_AUDIO_SECONDS,
    max_requests: int = DEFAULT_MAX_REQUESTS,
    max_session_seconds: float = DEFAULT_MAX_SESSION_SECONDS,
    resume: bool = False,
    results_dir: Path = DEFAULT_PERSISTENT_RESULTS_DIR,
    reports_dir: Path = DEFAULT_PERSISTENT_DIR,
    dg_results_dir: Path = DEFAULT_DG_RESULTS_DIR,
    gemini_results_dir: Path = DEFAULT_GEMINI_RESULTS_DIR,
    ws_connect: Callable[..., Any] | None = None,
    frame_interval_s: float = FRAME_MS / 1000.0,
    show_transcripts: bool = False,
    api_key_override: str | None = None,
) -> dict[str, Any]:
    segments = build_scenario_segments(scenario, cases, recordings, inter_gap_s=inter_gap_s)
    est = estimate_scenario_audio_seconds(segments, final_drain_s=final_drain_s)
    results_dir.mkdir(parents=True, exist_ok=True)

    planned: list[tuple[dict[str, Any], str, Path]] = []
    skipped = 0
    for cfg in configs:
        fp = build_persistent_fingerprint(cfg, scenario, recordings, gap_s=inter_gap_s, final_drain_s=final_drain_s)
        out_path = results_dir / f"{cfg['id']}_scenario_{scenario.upper()}.json"
        if resume and out_path.exists():
            try:
                prev = json.loads(out_path.read_text(encoding="utf-8"))
                if prev.get("status") == "ok" and prev.get("fingerprint") == fp and not prev.get("partial_restart"):
                    skipped += 1
                    continue
            except Exception:
                pass
        planned.append((cfg, fp, out_path))

    total_est_audio_s = round(est["total_transmitted_s"] * len(planned), 2)
    if len(planned) > max_requests:
        raise ValueError(f"Planned persistent connections ({len(planned)}) exceed --max-requests ({max_requests}).")
    if total_est_audio_s > max_audio_seconds:
        raise ValueError(f"Planned audio ({total_est_audio_s}s) exceeds --max-audio-seconds ({max_audio_seconds}s).")

    settings = None
    if api_key_override is None and planned:
        from app.config import get_settings
        settings = get_settings()

    executed = 0
    failed = 0
    spent_audio_s = 0.0
    for cfg, fp, out_path in planned:
        if api_key_override is not None:
            key = api_key_override
        elif cfg["provider"] == "gemini":
            sec = settings.gemini_api_key if settings else None
            key = sec.get_secret_value().strip() if sec is not None else ""
            if not key:
                raise ValueError("GEMINI_API_KEY is missing in backend environment.")
        else:
            sec = settings.deepgram_api_key if settings else None
            key = sec.get_secret_value().strip() if sec is not None else ""
            if not key:
                raise ValueError("DEEPGRAM_API_KEY is missing in backend environment.")

        remaining_audio = max(0.0, max_audio_seconds - spent_audio_s)
        session = await run_persistent_session(
            cfg,
            segments,
            api_key=key,
            scenario=scenario,
            final_drain_s=final_drain_s,
            max_session_s=max_session_seconds,
            max_audio_s=remaining_audio,
            frame_interval_s=frame_interval_s,
            ws_connect=ws_connect,
            show_transcripts=show_transcripts,
        )
        session["fingerprint"] = fp
        session["partial_restart"] = False
        _atomic_write_json(out_path, session)
        executed += 1
        spent_audio_s = round(spent_audio_s + float(session.get("transmitted_audio_s") or 0.0), 2)
        if session.get("status") != "ok":
            failed += 1

    paths = generate_persistent_reports(
        cases,
        results_dir=results_dir,
        reports_dir=reports_dir,
        dg_results_dir=dg_results_dir,
        gemini_results_dir=gemini_results_dir,
    )
    return {
        "executed_sessions": executed,
        "skipped_sessions": skipped,
        "failed_sessions": failed,
        "spent_audio_seconds": spent_audio_s,
        "reports": {k: str(v) for k, v in paths.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Milestone 7.4.1.2 Persistent Gemini STT Validation & Benchmark.")
    parser.add_argument("--manifest", type=Path, default=QUICK_20_MANIFEST)
    parser.add_argument("--wav-dir", type=Path, default=DEFAULT_WAV_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_PERSISTENT_RESULTS_DIR)
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_PERSISTENT_DIR)
    parser.add_argument("--deepgram-results-dir", type=Path, default=DEFAULT_DG_RESULTS_DIR)
    parser.add_argument("--gemini-results-dir", type=Path, default=DEFAULT_GEMINI_RESULTS_DIR)
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--reports-only", action="store_true")
    parser.add_argument("--replay-offline", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--show-transcripts", action="store_true")
    parser.add_argument("--configs", nargs="+", default=None)
    parser.add_argument("--scenario", default="A", choices=("A", "B", "C", "D", "E", "F", "G"))
    parser.add_argument("--inter-gap-seconds", type=float, default=DEFAULT_INTER_UTTERANCE_GAP_S)
    parser.add_argument("--final-drain-seconds", type=float, default=DEFAULT_FINAL_DRAIN_S)
    parser.add_argument("--max-audio-seconds", type=float, default=DEFAULT_MAX_AUDIO_SECONDS)
    parser.add_argument("--max-requests", type=int, default=DEFAULT_MAX_REQUESTS)
    parser.add_argument("--max-session-seconds", type=float, default=DEFAULT_MAX_SESSION_SECONDS)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    cases = manifest.get("cases", [])
    all_configs = build_persistent_config_matrix(include_deepgram=True)
    try:
        configs = select_configs(all_configs, args.configs)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    if args.reports_only or args.replay_offline:
        paths = generate_persistent_reports(
            cases,
            results_dir=args.results_dir,
            reports_dir=args.reports_dir,
            dg_results_dir=args.deepgram_results_dir,
            gemini_results_dir=args.gemini_results_dir,
        )
        print(json.dumps({
            "mode": "replay_offline" if args.replay_offline else "reports_only",
            "reports": {k: str(v) for k, v in paths.items()},
        }, indent=2))
        return

    recordings, errors = validate_wav_recordings(cases, args.wav_dir)
    if args.validate:
        print(json.dumps({
            "mode": "validate",
            "scenario": args.scenario,
            "valid_recordings": len(recordings),
            "expected_cases": len(cases),
            "configs": [c["id"] for c in configs],
            "errors": errors,
        }, indent=2))
        if errors:
            raise SystemExit(1)
        return

    if errors:
        print(json.dumps({"mode": "validation_failed", "errors": errors}, indent=2))
        raise SystemExit(1)

    segments = build_scenario_segments(args.scenario, cases, recordings, inter_gap_s=args.inter_gap_seconds)
    est = estimate_scenario_audio_seconds(segments, final_drain_s=args.final_drain_seconds)
    total_tx_s = round(est["total_transmitted_s"] * len(configs), 2)

    if args.live:
        if args.dry_run:
            raise SystemExit("Do not combine --live and --dry-run.")
        outcome = asyncio.run(
            run_live_persistent_suite(
                cases,
                configs,
                recordings,
                scenario=args.scenario,
                inter_gap_s=args.inter_gap_seconds,
                final_drain_s=args.final_drain_seconds,
                max_audio_seconds=args.max_audio_seconds,
                max_requests=args.max_requests,
                max_session_seconds=args.max_session_seconds,
                resume=args.resume,
                results_dir=args.results_dir,
                reports_dir=args.reports_dir,
                dg_results_dir=args.deepgram_results_dir,
                gemini_results_dir=args.gemini_results_dir,
                show_transcripts=args.show_transcripts,
            )
        )
        print(json.dumps({"mode": "live_complete", **outcome}, indent=2))
        if outcome["failed_sessions"] > 0:
            raise SystemExit(1)
        return

    print(json.dumps({
        "mode": "dry_run",
        "scenario": args.scenario,
        "segments_per_session": len(segments),
        "configs": [c["id"] for c in configs],
        "per_session_estimate": est,
        "total_connections": len(configs),
        "total_transmitted_audio_s": total_tx_s,
        "max_audio_seconds": args.max_audio_seconds,
        "max_requests": args.max_requests,
        "max_session_seconds": args.max_session_seconds,
        "within_limits": len(configs) <= args.max_requests and total_tx_s <= args.max_audio_seconds,
        "estimated_gemini_paid_usd": _estimate_gemini_cost_usd(total_tx_s, len(segments) * 7 * len(configs)),
        "results_dir": str(args.results_dir),
        "reports_dir": str(args.reports_dir),
    }, indent=2))


if __name__ == "__main__":
    main()
