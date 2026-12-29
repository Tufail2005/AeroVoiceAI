"""Milestone 7.4.1 offline-first STT accuracy, replay, and endpointing benchmark CLI.

Default mode is strictly OFFLINE / DRY-RUN (zero external API calls).
Live Deepgram streaming requires the explicit ``--live`` flag and respects
``--max-audio-seconds`` with an upfront duration/usage estimate.

Usage (from backend/):
    # Dry-run manifest summary & endpointing simulation (no API calls):
    uv run python scripts/eval_stt_accuracy.py --dry-run

    # Score saved hypothesis JSON against the evaluation manifest:
    uv run python scripts/eval_stt_accuracy.py --score path/to/results.json

    # Simulate VAD_STOP_SECS candidates against TTFS p99=0.35s:
    uv run python scripts/eval_stt_accuracy.py --simulate-endpointing

    # Optional user-authorized live Deepgram replay of a local 16 kHz mono WAV:
    uv run python scripts/eval_stt_accuracy.py --wav sample.wav --ref "..." --live --max-audio-seconds 30
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import math
import os
import re
import struct
import sys
import time
import urllib.parse
import wave
from collections.abc import Callable
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.tools.confirmation import classify_confirmation_intent
from app.voice.agent_config import AgentConfig
from app.voice.stt_provider import build_deepgram_keyterms, classify_stt_error
from app.voice.transcript_meta import extract_deepgram_metadata

SAMPLE_RATE = 16000
FRAME_MS = 20
FRAME_SAMPLES = int(SAMPLE_RATE * FRAME_MS / 1000)  # 320
FRAME_BYTES = FRAME_SAMPLES * 2  # 640
DEFAULT_TRAILING_SILENCE_MS = 1200
DEFAULT_CONNECT_TIMEOUT_S = 10.0
DEFAULT_FINAL_WAIT_S = 2.0
DEEPGRAM_LISTEN_WS_BASE = "wss://api.deepgram.com/v1/listen"
DEFAULT_MANIFEST = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "stt_eval_manifest.json"
QUICK_20_MANIFEST = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "stt_eval_quick_20.json"
DEFAULT_RESULTS_DIR = Path(__file__).resolve().parents[1] / ".artifacts" / "mic_eval" / "results"
DEFAULT_REPORT_DIR = Path(__file__).resolve().parents[1] / ".artifacts" / "mic_eval" / "reports"
DEEPGRAM_NOVA3_USD_PER_MIN_ESTIMATE = 0.0077  # Monolingual standard list rate (PAYG, USD/min).
DEEPGRAM_NOVA3_MONO_PROMO_USD_PER_MIN = 0.0048  # Monolingual promo rate (PAYG, USD/min).
DEEPGRAM_NOVA3_MULTI_USD_PER_MIN = 0.0092  # Multilingual standard list rate (PAYG, USD/min).
DEEPGRAM_NOVA3_MULTI_PROMO_USD_PER_MIN = 0.0058  # Multilingual promo rate (PAYG, USD/min).
# Evaluation-only diagnostic vocabulary for Config E. NEVER inject into production code.
DIAGNOSTIC_KNOWN_NAMES_EVAL_ONLY: tuple[str, ...] = (
    "Tufail", "Ahmed", "Ashish", "Guwahati", "Assam", "Sarah",
)
# Reproducible offline business fixture for Config B (no live tenant data, no eval-only personal names).
BUSINESS_VOCAB_FIXTURE_NAME = "Bright Smile Dental"
BUSINESS_VOCAB_FIXTURE_TOOLS: frozenset[str] = frozenset({
    "check_appointment_availability",
    "prepare_appointment_booking",
    "search_properties",
    "get_property_details",
    "check_property_availability",
})

_WORD_RE = re.compile(r"[a-z0-9]+")
_NEGATION_RE = re.compile(r"\b(?:no|not|don't|do not|never|won't|can't|cannot)\b", re.I)

_WORD_NUMBERS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13",
    "fourteen": "14", "fifteen": "15", "sixteen": "16", "seventeen": "17",
    "eighteen": "18", "nineteen": "19", "twenty": "20", "thirty": "30",
    "forty": "40", "fifty": "50", "sixty": "60", "seventy": "70",
    "eighty": "80", "ninety": "90",
}

_TIME_HOURS_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
}
_TIME_MINS_WORDS = {
    "oh five": 5, "o five": 5, "ten": 10, "fifteen": 15, "twenty": 20,
    "twenty five": 25, "thirty": 30, "thirty five": 35, "forty": 40,
    "forty five": 45, "fifty": 50, "fifty five": 55, "o'clock": 0, "oclock": 0,
}


def normalize_text(text: str) -> str:
    """Normalize punctuation, casing, and common equivalent numeric/time forms."""
    t = (text or "").lower()
    t = t.replace("a.m.", "am").replace("p.m.", "pm").replace("a.m", "am").replace("p.m", "pm")
    t = re.sub(r"\b(\d{1,2}):00\s*(am|pm)\b", r"\1 \2", t)
    t = re.sub(r"\b(four)\s+(thirty)\b", "4 30", t)
    t = re.sub(r"\b(two)\s+(fifteen)\b", "2 15", t)
    t = re.sub(r"\b(seventy)[\s-]+(five)\b", "75", t)
    t = re.sub(r"\b(forty)[\s-]+(five)\s+thousand\b", "45000", t)
    tokens = _WORD_RE.findall(t)
    mapped: list[str] = []
    for tok in tokens:
        tok = _WORD_NUMBERS.get(tok, tok)
        if len(tok) == 2 and tok.startswith("0") and tok[1].isdigit():
            tok = tok[1]
        mapped.append(tok)
    return " ".join(mapped)


def _levenshtein(seq_a: list[str] | str, seq_b: list[str] | str) -> int:
    n, m = len(seq_a), len(seq_b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        ai = seq_a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ai == seq_b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[m]


def compute_wer(reference: str, hypothesis: str, *, normalized: bool = False) -> float:
    ref_s = normalize_text(reference) if normalized else " ".join(_WORD_RE.findall((reference or "").lower()))
    hyp_s = normalize_text(hypothesis) if normalized else " ".join(_WORD_RE.findall((hypothesis or "").lower()))
    ref = ref_s.split()
    hyp = hyp_s.split()
    if not ref:
        return 0.0 if not hyp else 1.0
    return round(_levenshtein(ref, hyp) / len(ref), 4)


def compute_cer(reference: str, hypothesis: str) -> float:
    ref = normalize_text(reference).replace(" ", "")
    hyp = normalize_text(hypothesis).replace(" ", "")
    if not ref:
        return 0.0 if not hyp else 1.0
    return round(_levenshtein(ref, hyp) / len(ref), 4)


def _to_12h_meridiem(hour: int, minute: int, meridiem: str | None) -> tuple[int, int, str | None]:
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        return hour, minute, meridiem
    if meridiem is None and hour >= 13:
        return hour - 12, minute, "pm"
    if meridiem is None and hour == 0:
        return 12, minute, "am"
    if meridiem in ("am", "pm") and hour == 0:
        return 12, minute, meridiem
    if meridiem in ("am", "pm") and hour > 12:
        return hour - 12, minute, meridiem
    return hour, minute, meridiem


def _parse_meridiem(raw: str | None) -> str | None:
    if not raw:
        return None
    s = raw.lower().replace(".", "").strip()
    if s in ("am", "morning"):
        return "am"
    if s in ("pm", "afternoon", "evening", "night"):
        return "pm"
    return None


def extract_time_candidates(text: str) -> list[tuple[int, int, str | None]]:
    """Extract semantic ``(hour_12, minute, meridiem)`` time candidates from text."""
    t = (text or "").lower()
    t = t.replace("a.m.", "am").replace("p.m.", "pm").replace("a.m", "am").replace("p.m", "pm")
    # Collapse punctuation between time and trailing meridiem ("two fifteen. In the afternoon.").
    t = re.sub(r"[.,;!?]+", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    candidates: list[tuple[int, int, str | None]] = []
    # Numeric HH:MM with optional meridiem.
    for m in re.finditer(
        r"\b(\d{1,2}):(\d{2})(?:\s*(am|pm|in the morning|in the afternoon|in the evening|at night))?\b", t
    ):
        hh, mm = int(m.group(1)), int(m.group(2))
        ap_raw = m.group(3)
        if ap_raw:
            ap_raw = ap_raw.replace("in the ", "").replace("at ", "")
        candidates.append(_to_12h_meridiem(hh, mm, _parse_meridiem(ap_raw)))
    # Numeric HH with explicit meridiem (e.g. "3 pm", "16 hours").
    for m in re.finditer(
        r"\b(\d{1,2})\s*(am|pm|in the morning|in the afternoon|in the evening|at night)\b", t
    ):
        hh = int(m.group(1))
        ap_raw = m.group(2).replace("in the ", "").replace("at ", "")
        candidates.append(_to_12h_meridiem(hh, 0, _parse_meridiem(ap_raw)))
    # Word forms ("four thirty", "two fifteen in the afternoon", "three pm").
    hr_pat = "|".join(_TIME_HOURS_WORDS.keys())
    min_pat = "|".join(sorted(_TIME_MINS_WORDS.keys(), key=len, reverse=True))
    for m in re.finditer(
        rf"\b({hr_pat})\s+({min_pat})(?:\s*(am|pm|in the morning|in the afternoon|in the evening|at night))?\b",
        t,
    ):
        hh = _TIME_HOURS_WORDS[m.group(1)]
        mm = _TIME_MINS_WORDS[m.group(2)]
        ap_raw = m.group(3)
        if ap_raw:
            ap_raw = ap_raw.replace("in the ", "").replace("at ", "")
        candidates.append(_to_12h_meridiem(hh, mm, _parse_meridiem(ap_raw)))
    for m in re.finditer(
        rf"\b({hr_pat})\s*(am|pm|in the morning|in the afternoon|in the evening|at night)\b",
        t,
    ):
        hh = _TIME_HOURS_WORDS[m.group(1)]
        ap_raw = m.group(2).replace("in the ", "").replace("at ", "")
        candidates.append(_to_12h_meridiem(hh, 0, _parse_meridiem(ap_raw)))
    # Deduplicate while preserving order.
    seen: set[tuple[int, int, str | None]] = set()
    out: list[tuple[int, int, str | None]] = []
    for c in candidates:
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out


def normalize_time_expr(expr: str) -> str:
    cands = extract_time_candidates(expr)
    if cands:
        hh, mm, ap = cands[0]
        return f"{hh}:{mm:02d}{ap or ''}"
    t = (expr or "").lower().replace(".", "").strip()
    t = re.sub(r"\s+", " ", t)
    m = re.match(r"^(\d{1,2})(?::(\d{2}))?\s*(am|pm)?$", t)
    if m:
        hh, mm, ap = int(m.group(1)), int(m.group(2) or "0"), m.group(3) or ""
        return f"{hh}:{mm:02d}{ap}"
    return normalize_text(t)


def times_match(expected_expr: str, hypothesis: str) -> bool:
    """Semantically match an expected time against a hypothesis transcript.

    - Never equates explicitly different AM/PM times.
    - Preserves ambiguity: if expected specifies AM/PM, hypothesis must specify matching AM/PM.
    - If expected omits meridiem (e.g. ``4:30``), matches ``04:30``, ``four thirty``, ``4:30 pm``.
    """
    exp_cands = extract_time_candidates(expected_expr)
    if not exp_cands:
        return normalize_text(expected_expr) in normalize_text(hypothesis)
    exp_h, exp_m, exp_ap = exp_cands[0]
    hyp_cands = extract_time_candidates(hypothesis)
    for h, m, ap in hyp_cands:
        if h != exp_h or m != exp_m:
            continue
        if exp_ap is not None:
            if ap == exp_ap:
                return True
        else:
            return True
    return False


def extract_spelled_name_from_text(text: str) -> tuple[str | None, list[str]]:
    """Extract consecutive single-letter spelled tokens (e.g. ``spelled a s h I s h``)."""
    cleaned = re.sub(r"[.,\-]+", " ", (text or "").strip())
    tokens = [tok for tok in cleaned.split() if tok]
    best_run: list[str] = []
    curr: list[str] = []
    for tok in tokens:
        if len(tok) == 1 and tok.isalpha():
            curr.append(tok.upper())
        else:
            if len(curr) > len(best_run):
                best_run = curr
            curr = []
    if len(curr) > len(best_run):
        best_run = curr
    if len(best_run) < 2:
        return None, []
    return "".join(best_run).lower(), [ch.lower() for ch in best_run]


def score_utterance(case: dict[str, Any], hypothesis: str) -> dict[str, Any]:
    ref = str(case.get("reference") or "")
    hyp = str(hypothesis or "")
    hyp_norm = normalize_text(hyp)

    names = [str(n) for n in case.get("personal_names") or []]
    is_spelled_case = case.get("category") == "spelled_names" or bool(
        re.search(r"\bspelled\b|\bspelt\b", ref, re.I)
    )
    direct_name_ok: bool | None = None
    spelled_name_exact_ok: bool | None = None
    spelled_letter_hits = 0
    spelled_letter_total = 0
    exact_name_ok: bool | None = None
    name_recovery_ok: bool | None = None

    if names:
        direct_match = all(re.search(rf"\b{re.escape(n.lower())}\b", hyp.lower()) for n in names)
        if is_spelled_case:
            assembled, hyp_letters = extract_spelled_name_from_text(hyp)
            target = names[0].lower()
            target_letters = [ch for ch in target if ch.isalpha()]
            spelled_letter_total = len(target_letters)
            # Levenshtein-based letter accuracy bounded to [0, total].
            if target_letters:
                dist = _levenshtein(target_letters, hyp_letters)
                spelled_letter_hits = max(0, spelled_letter_total - dist)
            spelled_name_exact_ok = assembled == target
            exact_name_ok = direct_match
            name_recovery_ok = bool(spelled_name_exact_ok or direct_match)
        else:
            direct_name_ok = direct_match
            exact_name_ok = direct_match
            name_recovery_ok = direct_match

    entities = [str(e) for e in case.get("entities") or []]
    entity_hits = sum(1 for e in entities if normalize_text(e) in hyp_norm)

    dates = [str(d) for d in case.get("dates") or []]
    date_hits = sum(1 for d in dates if normalize_text(d) in hyp_norm)

    times = [str(t) for t in case.get("times") or []]
    time_hits = sum(1 for tm in times if times_match(tm, hyp))

    currencies = [str(c) for c in case.get("currencies") or []]
    currency_hits = sum(1 for c in currencies if normalize_text(c) in hyp_norm)

    expected_intent = case.get("expected_intent")
    pred_intent = classify_confirmation_intent(hyp, is_final=True) if expected_intent else None
    intent_ok = (pred_intent == expected_intent) if expected_intent else None

    is_negation = bool(case.get("is_negation"))
    negation_preserved = bool(_NEGATION_RE.search(hyp)) if is_negation else None

    ref_raw_words = _WORD_RE.findall(ref.lower())
    hyp_raw_words = _WORD_RE.findall(hyp.lower())
    ref_norm_words = normalize_text(ref).split()
    hyp_norm_words = normalize_text(hyp).split()
    ref_norm_chars = normalize_text(ref).replace(" ", "")
    hyp_norm_chars = normalize_text(hyp).replace(" ", "")

    return {
        "id": case.get("id"),
        "category": case.get("category"),
        "source": case.get("source"),
        "is_held_out_name": bool(case.get("is_held_out_name")),
        "is_spelled_case": is_spelled_case,
        "raw_wer": compute_wer(ref, hyp, normalized=False),
        "norm_wer": compute_wer(ref, hyp, normalized=True),
        "cer": compute_cer(ref, hyp),
        "raw_word_errors": _levenshtein(ref_raw_words, hyp_raw_words),
        "raw_word_total": len(ref_raw_words),
        "norm_word_errors": _levenshtein(ref_norm_words, hyp_norm_words),
        "norm_word_total": len(ref_norm_words),
        "char_errors": _levenshtein(ref_norm_chars, hyp_norm_chars),
        "char_total": len(ref_norm_chars),
        "empty": not bool(hyp.strip()),
        "exact_name_ok": exact_name_ok,
        "direct_name_ok": direct_name_ok,
        "spelled_name_exact_ok": spelled_name_exact_ok,
        "spelled_letter_hits": spelled_letter_hits,
        "spelled_letter_total": spelled_letter_total,
        "name_recovery_ok": name_recovery_ok,
        "entity_hits": entity_hits,
        "entity_total": len(entities),
        "date_hits": date_hits,
        "date_total": len(dates),
        "time_hits": time_hits,
        "time_total": len(times),
        "currency_hits": currency_hits,
        "currency_total": len(currencies),
        "intent_ok": intent_ok,
        "negation_preserved": negation_preserved,
    }


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return round(ordered[idx], 2)


def aggregate_scores(scored: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(scored)
    if n == 0:
        return {"sample_count": 0}
    name_cases = [r for r in scored if r["exact_name_ok"] is not None]
    direct_name_cases = [r for r in scored if r.get("direct_name_ok") is not None]
    spelled_cases = [r for r in scored if r.get("spelled_name_exact_ok") is not None]
    recovery_cases = [r for r in scored if r.get("name_recovery_ok") is not None]
    unseen_cases = [r for r in name_cases if r["is_held_out_name"]]
    intent_cases = [r for r in scored if r["intent_ok"] is not None]
    neg_cases = [r for r in scored if r["negation_preserved"] is not None]

    def _ratio(hits: int, total: int) -> float | None:
        return round(hits / total, 4) if total > 0 else None

    raw_word_total = sum(int(r.get("raw_word_total") or 0) for r in scored)
    norm_word_total = sum(int(r.get("norm_word_total") or 0) for r in scored)
    char_total = sum(int(r.get("char_total") or 0) for r in scored)

    return {
        "sample_count": n,
        "reliability_warning": (
            f"n={n} (< 20): p95/p99 percentiles are NOT statistically reliable." if n < 20 else None
        ),
        "mean_raw_wer": round(sum(r["raw_wer"] for r in scored) / n, 4),
        "mean_norm_wer": round(sum(r["norm_wer"] for r in scored) / n, 4),
        "corpus_raw_wer": _ratio(sum(int(r.get("raw_word_errors") or 0) for r in scored), raw_word_total),
        "corpus_norm_wer": _ratio(sum(int(r.get("norm_word_errors") or 0) for r in scored), norm_word_total),
        "corpus_cer": _ratio(sum(int(r.get("char_errors") or 0) for r in scored), char_total),
        "mean_cer": round(sum(r["cer"] for r in scored) / n, 4),
        "empty_rate": _ratio(sum(1 for r in scored if r["empty"]), n),
        "exact_personal_name_match_rate": _ratio(sum(1 for r in name_cases if r["exact_name_ok"]), len(name_cases)),
        "direct_name_accuracy": _ratio(
            sum(1 for r in direct_name_cases if r["direct_name_ok"]), len(direct_name_cases)
        ),
        "spelled_letter_accuracy": _ratio(
            sum(int(r.get("spelled_letter_hits") or 0) for r in scored),
            sum(int(r.get("spelled_letter_total") or 0) for r in scored),
        ),
        "spelled_name_exact_accuracy": _ratio(
            sum(1 for r in spelled_cases if r["spelled_name_exact_ok"]), len(spelled_cases)
        ),
        "name_recovery_accuracy": _ratio(
            sum(1 for r in recovery_cases if r["name_recovery_ok"]), len(recovery_cases)
        ),
        "unseen_name_accuracy": _ratio(sum(1 for r in unseen_cases if r["exact_name_ok"]), len(unseen_cases)),
        "domain_entity_accuracy": _ratio(sum(r["entity_hits"] for r in scored), sum(r["entity_total"] for r in scored)),
        "date_accuracy": _ratio(sum(r["date_hits"] for r in scored), sum(r["date_total"] for r in scored)),
        "time_accuracy": _ratio(sum(r["time_hits"] for r in scored), sum(r["time_total"] for r in scored)),
        "currency_accuracy": _ratio(sum(r["currency_hits"] for r in scored), sum(r["currency_total"] for r in scored)),
        "confirmation_intent_accuracy": _ratio(sum(1 for r in intent_cases if r["intent_ok"]), len(intent_cases)),
        "negation_preservation": _ratio(sum(1 for r in neg_cases if r["negation_preserved"]), len(neg_cases)),
        "raw_wer_p95": _percentile([r["raw_wer"] for r in scored], 95.0) if n >= 20 else None,
    }


def read_wav_pcm16_16k(path: Path) -> bytes:
    with wave.open(str(path), "rb") as wf:
        if wf.getnchannels() != 1 or wf.getsampwidth() != 2 or wf.getframerate() != SAMPLE_RATE:
            raise ValueError(f"{path} must be mono PCM16 at {SAMPLE_RATE} Hz.")
        return wf.readframes(wf.getnframes())


async def replay_pcm_monotonic(
    pcm: bytes,
    send_frame: Any,
    *,
    frame_bytes: int = FRAME_BYTES,
    frame_interval_s: float = FRAME_MS / 1000.0,
) -> dict[str, Any]:
    """Stream PCM frames using monotonic absolute-deadline scheduling (no sleep drift)."""
    frames = [pcm[i : i + frame_bytes] for i in range(0, len(pcm), frame_bytes) if i + frame_bytes <= len(pcm)]
    t0 = time.monotonic()
    jitters_ms: list[float] = []
    for idx, frame in enumerate(frames):
        target = t0 + idx * frame_interval_s
        now = time.monotonic()
        delay = target - now
        if delay > 0:
            await asyncio.sleep(delay)
        sent_at = time.monotonic()
        jitters_ms.append(abs((sent_at - target) * 1000.0))
        res = send_frame(frame)
        if asyncio.iscoroutine(res):
            await res
    actual_duration_ms = round((time.monotonic() - t0) * 1000.0, 2)
    expected_duration_ms = round(len(frames) * frame_interval_s * 1000.0, 2)
    return {
        "frames_sent": len(frames),
        "expected_duration_ms": expected_duration_ms,
        "actual_duration_ms": actual_duration_ms,
        "drift_ms": round(actual_duration_ms - expected_duration_ms, 2),
        "jitter_avg_ms": round(sum(jitters_ms) / len(jitters_ms), 2) if jitters_ms else 0.0,
        "jitter_max_ms": round(max(jitters_ms), 2) if jitters_ms else 0.0,
    }


def simulate_endpointing_candidates(
    *,
    deepgram_ttfs_p99: float = 0.35,
    candidates: tuple[float, ...] = (0.60, 0.40, 0.30, 0.20),
    turnsense_post_vad_complete_s: float = 0.20,
    turnsense_short_answer_s: float = 0.12,
    resumed_grace_s: float = 0.65,
) -> list[dict[str, Any]]:
    """Deterministic timing breakdown matching Pipecat 1.19.0 SpeechTimeoutUserTurnStopStrategy."""
    rows: list[dict[str, Any]] = []
    for vad_stop in candidates:
        effective_stt_wait = round(max(0.0, deepgram_ttfs_p99 - vad_stop), 3)
        rows.append(
            {
                "vad_stop_secs": vad_stop,
                "deepgram_ttfs_p99_secs": deepgram_ttfs_p99,
                "effective_stt_wait_secs": effective_stt_wait,
                "stt_wait_collapsed_to_zero": effective_stt_wait == 0.0,
                "speech_end_to_commit_short_answer_s": round(vad_stop + max(effective_stt_wait, turnsense_short_answer_s), 3),
                "speech_end_to_commit_statement_s": round(vad_stop + max(effective_stt_wait, turnsense_post_vad_complete_s), 3),
                "speech_end_to_commit_resumed_grace_s": round(vad_stop + max(effective_stt_wait, resumed_grace_s), 3),
            }
        )
    return rows


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return round(ordered[mid], 1)
    return round((ordered[mid - 1] + ordered[mid]) / 2.0, 1)


def build_business_vocab_fixture_keyterms() -> list[str]:
    """Reproducible offline business vocabulary for Config B (no live tenant data or eval names)."""
    fixture_agent = AgentConfig(
        agent_id="00000000-0000-0000-0000-000000000000",
        organization_id="00000000-0000-0000-0000-000000000000",
        name=BUSINESS_VOCAB_FIXTURE_NAME,
        system_prompt="",
        greeting_message=None,
        voice_id="aura-2-vesta-en",
    )
    terms = build_deepgram_keyterms(
        fixture_agent,
        enabled_tools=set(BUSINESS_VOCAB_FIXTURE_TOOLS),
        max_terms=40,
        max_total_chars=450,
    )
    eval_names_lower = {n.lower() for n in DIAGNOSTIC_KNOWN_NAMES_EVAL_ONLY}
    return [t for t in terms if t.lower() not in eval_names_lower]


def validate_config_params(cfg: dict[str, Any]) -> None:
    """Reject unsupported Deepgram Nova-3 streaming parameter combinations explicitly."""
    params = cfg.get("params") or {}
    if "keywords" in params:
        raise ValueError(f"Config {cfg['id']}: legacy 'keywords' parameter is unsupported on Nova-3; use 'keyterm'.")
    keyterms = cfg.get("keyterms") or []
    if keyterms and cfg.get("model") != "nova-3":
        raise ValueError(f"Config {cfg['id']}: 'keyterm' prompting is only configured for nova-3.")
    for term in keyterms:
        if ":" in str(term):
            raise ValueError(
                f"Config {cfg['id']}: weighted keyterm syntax ({term!r}) is silently ignored by Nova-3; use plain terms."
            )


def build_deepgram_listen_url(cfg: dict[str, Any]) -> str:
    """Build Deepgram /v1/listen WebSocket URL using repeated keyterm query params."""
    validate_config_params(cfg)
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
    if params.get("vad_events"):
        query.append(("vad_events", "true"))
    for term in cfg.get("keyterms") or []:
        query.append(("keyterm", str(term)))
    return f"{DEEPGRAM_LISTEN_WS_BASE}?{urllib.parse.urlencode(query, doseq=True)}"


def build_stt_config_matrix(include_diagnostic: bool = True) -> list[dict[str, Any]]:
    """Controlled Deepgram Nova-3 configuration matrix (verified against Pipecat 1.19.0 & Deepgram docs)."""
    base_params: dict[str, Any] = {
        "interim_results": True,
        "punctuate": True,
        "smart_format": True,
        "endpointing": 300,
        "utterance_end_ms": 1000,
        "numerals": False,
        "vad_events": False,
    }
    business_keyterms = build_business_vocab_fixture_keyterms()
    configs: list[dict[str, Any]] = [
        {
            "id": "A_baseline",
            "label": "A. Existing baseline",
            "model": "nova-3",
            "language": "en-IN",
            "keyterm_status": "disabled",
            "keyterms": [],
            "is_diagnostic": False,
            "usd_per_min_list": DEEPGRAM_NOVA3_USD_PER_MIN_ESTIMATE,
            "usd_per_min_promo": DEEPGRAM_NOVA3_MONO_PROMO_USD_PER_MIN,
            "params": dict(base_params),
        },
        {
            "id": "B_business_keyterms",
            "label": "B. Agent-specific business keyterms",
            "model": "nova-3",
            "language": "en-IN",
            "keyterm_status": "business_dynamic",
            "keyterms": business_keyterms,
            "is_diagnostic": False,
            "usd_per_min_list": DEEPGRAM_NOVA3_USD_PER_MIN_ESTIMATE,
            "usd_per_min_promo": DEEPGRAM_NOVA3_MONO_PROMO_USD_PER_MIN,
            "params": dict(base_params),
        },
        {
            "id": "C_general_en",
            "label": "C. General English",
            "model": "nova-3",
            "language": "en",
            "keyterm_status": "disabled",
            "keyterms": [],
            "is_diagnostic": False,
            "usd_per_min_list": DEEPGRAM_NOVA3_USD_PER_MIN_ESTIMATE,
            "usd_per_min_promo": DEEPGRAM_NOVA3_MONO_PROMO_USD_PER_MIN,
            "params": dict(base_params),
        },
        {
            "id": "D_multilingual",
            "label": "D. Multilingual",
            "model": "nova-3",
            "language": "multi",
            "keyterm_status": "disabled",
            "keyterms": [],
            "is_diagnostic": False,
            "usd_per_min_list": DEEPGRAM_NOVA3_MULTI_USD_PER_MIN,
            "usd_per_min_promo": DEEPGRAM_NOVA3_MULTI_PROMO_USD_PER_MIN,
            "params": dict(base_params),
        },
    ]
    if include_diagnostic:
        configs.append(
            {
                "id": "E_diagnostic_known_names",
                "label": "E. Diagnostic known-name vocabulary (eval-only)",
                "model": "nova-3",
                "language": "en-IN",
                "keyterm_status": "diagnostic_known_names_eval_only",
                "keyterms": list(DIAGNOSTIC_KNOWN_NAMES_EVAL_ONLY),
                "is_diagnostic": True,
                "usd_per_min_list": DEEPGRAM_NOVA3_USD_PER_MIN_ESTIMATE,
                "usd_per_min_promo": DEEPGRAM_NOVA3_MONO_PROMO_USD_PER_MIN,
                "params": dict(base_params),
                "eval_only_keyterms": list(DIAGNOSTIC_KNOWN_NAMES_EVAL_ONLY),
            }
        )
    for cfg in configs:
        validate_config_params(cfg)
    return configs


def resolve_wav_path(wav_dir: Path, case: dict[str, Any], idx: int) -> Path | None:
    """Resolve recorded WAV file matching {idx:02d}_{id}.wav or {id}.wav."""
    cand_indexed = wav_dir / f"{idx:02d}_{case['id']}.wav"
    if cand_indexed.exists():
        return cand_indexed
    cand_plain = wav_dir / f"{case['id']}.wav"
    if cand_plain.exists():
        return cand_plain
    return None


def validate_wav_recordings(cases: list[dict[str, Any]], wav_dir: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """Validate every manifest recording exists and is non-empty mono PCM16 16 kHz WAV."""
    recordings: list[dict[str, Any]] = []
    errors: list[str] = []
    if not wav_dir.exists():
        return recordings, [f"WAV directory does not exist: {wav_dir}"]

    for idx, case in enumerate(cases, start=1):
        cid = str(case["id"])
        wav_path = resolve_wav_path(wav_dir, case, idx)
        if wav_path is None:
            errors.append(f"Missing WAV for {cid} (expected {idx:02d}_{cid}.wav or {cid}.wav in {wav_dir})")
            continue
        try:
            with wave.open(str(wav_path), "rb") as wf:
                channels = wf.getnchannels()
                sampwidth = wf.getsampwidth()
                rate = wf.getframerate()
                nframes = wf.getnframes()
                if channels != 1 or sampwidth != 2 or rate != SAMPLE_RATE:
                    errors.append(
                        f"Invalid WAV format for {cid} ({wav_path.name}): "
                        f"channels={channels}, sampwidth={sampwidth}, rate={rate} "
                        f"(expected mono, PCM16/2B, {SAMPLE_RATE} Hz)"
                    )
                    continue
                if nframes <= 0:
                    errors.append(f"Empty WAV for {cid} ({wav_path.name}): 0 frames")
                    continue
                pcm = wf.readframes(nframes)
        except Exception as exc:
            errors.append(f"Unreadable WAV for {cid} ({wav_path.name}): {exc}")
            continue

        raw_bytes = wav_path.read_bytes()
        sha256 = hashlib.sha256(raw_bytes).hexdigest()
        duration_s = round(len(pcm) / float(SAMPLE_RATE * 2), 4)
        speech_end_ms, speech_end_source = detect_speech_end_ms(pcm)
        recordings.append(
            {
                "id": cid,
                "index": idx,
                "wav_path": str(wav_path),
                "wav_sha256": sha256,
                "audio_bytes": len(pcm),
                "audio_duration_s": duration_s,
                "speech_end_ref_ms": speech_end_ms,
                "speech_end_ref_source": speech_end_source,
            }
        )
    return recordings, errors


def detect_speech_end_ms(
    pcm: bytes,
    *,
    sample_rate: int = SAMPLE_RATE,
    frame_ms: int = FRAME_MS,
    rms_threshold: float = 250.0,
) -> tuple[float, str]:
    """Independent energy-based speech-end estimate so padded WAV tails are not treated as speech end."""
    frame_samples = int(sample_rate * frame_ms / 1000)
    frame_bytes = frame_samples * 2
    total_ms = round((len(pcm) / float(sample_rate * 2)) * 1000.0, 1)
    num_frames = len(pcm) // frame_bytes
    if num_frames <= 0:
        return total_ms, "wav_duration_fallback"
    for frame_idx in range(num_frames - 1, -1, -1):
        start = frame_idx * frame_bytes
        chunk = pcm[start : start + frame_bytes]
        samples = struct.unpack(f"<{frame_samples}h", chunk)
        mean_sq = sum(s * s for s in samples) / float(frame_samples)
        if math.sqrt(mean_sq) >= rms_threshold:
            return round((frame_idx + 1) * frame_ms, 1), "energy_rms"
    return total_ms, "wav_duration_fallback"


def assemble_final_transcript(segments: list[str]) -> tuple[str, int]:
    """Assemble multiple final segments without discarding valid text or duplicating overlaps."""
    assembled_words: list[str] = []
    duplicate_count = 0
    seen_exact: set[str] = set()
    for seg in segments:
        cleaned = " ".join((seg or "").split())
        if not cleaned:
            continue
        key = cleaned.lower()
        if key in seen_exact:
            duplicate_count += 1
            continue
        seen_exact.add(key)
        seg_words = cleaned.split()
        # Strip exact suffix-prefix word overlap between consecutive segments (up to 6 words).
        max_overlap = min(len(assembled_words), len(seg_words), 6)
        overlap = 0
        for k in range(max_overlap, 0, -1):
            tail = [re.sub(r"[^\w]", "", w.lower()) for w in assembled_words[-k:]]
            head = [re.sub(r"[^\w]", "", w.lower()) for w in seg_words[:k]]
            if tail == head and any(tail):
                overlap = k
                break
        if overlap == len(seg_words):
            duplicate_count += 1
            continue
        assembled_words.extend(seg_words[overlap:])
    return " ".join(assembled_words).strip(), duplicate_count


def redact_secret(text: str, secret: str) -> str:
    """Remove credentials and authorization tokens from any error string or log."""
    out = str(text or "")
    if secret:
        out = out.replace(secret, "[REDACTED]")
    out = re.sub(r"(?i)(token|bearer)\s+[A-Za-z0-9._\-]{8,}", r"\1 [REDACTED]", out)
    return out


def compute_case_fingerprint(
    case: dict[str, Any],
    wav_sha256: str,
    cfg: dict[str, Any],
    trailing_silence_ms: int,
) -> str:
    """Stable SHA-256 fingerprint for --resume change detection."""
    payload = {
        "case_id": case.get("id"),
        "reference": case.get("reference"),
        "wav_sha256": wav_sha256,
        "config_id": cfg.get("id"),
        "model": cfg.get("model"),
        "language": cfg.get("language"),
        "keyterms": cfg.get("keyterms") or [],
        "params": cfg.get("params") or {},
        "trailing_silence_ms": trailing_silence_ms,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def compute_transmitted_seconds(audio_duration_s: float, trailing_silence_ms: int) -> tuple[float, float, float]:
    """Return (transmitted_s, trailing_silence_s, estimated_billable_s) including frame padding."""
    raw_frames = math.ceil((audio_duration_s * 1000.0) / FRAME_MS) if audio_duration_s > 0 else 0
    trailing_frames = math.ceil(max(0, trailing_silence_ms) / FRAME_MS)
    transmitted_s = round(((raw_frames + trailing_frames) * FRAME_MS) / 1000.0, 4)
    trailing_s = round((trailing_frames * FRAME_MS) / 1000.0, 4)
    # Deepgram bills streaming per second of audio sent; conservatively round up to 0.01s min 1.0s per stream.
    billable_s = round(max(1.0, transmitted_s), 2)
    return transmitted_s, trailing_s, billable_s


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp_path, path)


def _pad_and_append_silence(pcm: bytes, trailing_silence_ms: int) -> bytes:
    rem = len(pcm) % FRAME_BYTES
    padded = pcm + (b"\x00" * (FRAME_BYTES - rem)) if rem else pcm
    trailing_frames = math.ceil(max(0, trailing_silence_ms) / FRAME_MS)
    return padded + (b"\x00" * (trailing_frames * FRAME_BYTES))


async def stream_deepgram_utterance(
    dg_key: str,
    case: dict[str, Any],
    rec: dict[str, Any],
    cfg: dict[str, Any],
    *,
    trailing_silence_ms: int = DEFAULT_TRAILING_SILENCE_MS,
    connect_timeout_s: float = DEFAULT_CONNECT_TIMEOUT_S,
    final_wait_s: float = DEFAULT_FINAL_WAIT_S,
    ws_connect: Callable[..., Any] | None = None,
    frame_interval_s: float = FRAME_MS / 1000.0,
) -> dict[str, Any]:
    """Stream a single WAV to Deepgram Nova-3 at 20 ms monotonic cadence and capture full telemetry."""
    import websockets

    url = build_deepgram_listen_url(cfg)
    headers = {"Authorization": f"Token {dg_key}"}
    pcm = read_wav_pcm16_16k(Path(rec["wav_path"]))
    full_pcm = _pad_and_append_silence(pcm, trailing_silence_ms)
    transmitted_s, trailing_s, billable_s = compute_transmitted_seconds(
        rec["audio_duration_s"], trailing_silence_ms
    )
    fingerprint = compute_case_fingerprint(case, rec["wav_sha256"], cfg, trailing_silence_ms)

    connector = ws_connect or websockets.connect
    interims: list[dict[str, Any]] = []
    finals: list[dict[str, Any]] = []
    words_all: list[dict[str, Any]] = []
    first_interim_ms: float | None = None
    connection_setup_ms: float | None = None
    replay_stats: dict[str, Any] = {}
    error_code: str | None = None
    error_message: str | None = None
    finalize_event = asyncio.Event()
    send_done = asyncio.Event()
    t_stream_start: float | None = None
    ws: Any = None

    t_conn_start = time.monotonic()
    try:
        conn_ctx = connector(
            url,
            additional_headers=headers,
            open_timeout=connect_timeout_s,
            close_timeout=5.0,
            max_size=2 * 1024 * 1024,
        )
        ws = await asyncio.wait_for(conn_ctx.__aenter__(), timeout=connect_timeout_s + 1.0)
        connection_setup_ms = round((time.monotonic() - t_conn_start) * 1000.0, 1)
        t_stream_start = time.monotonic()

        async def _receiver() -> None:
            nonlocal first_interim_ms
            try:
                async for raw in ws:
                    if not isinstance(raw, str):
                        continue
                    try:
                        msg = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(msg, dict):
                        continue
                    if msg.get("type") == "Error":
                        raise RuntimeError(str(msg.get("description") or msg.get("message") or "provider_error"))
                    if msg.get("type") != "Results":
                        continue
                    t_ms = round((time.monotonic() - (t_stream_start or time.monotonic())) * 1000.0, 1)
                    alts = msg.get("channel", {}).get("alternatives", [])
                    alt0 = alts[0] if alts and isinstance(alts[0], dict) else {}
                    text = str(alt0.get("transcript") or "").strip()
                    is_final = bool(msg.get("is_final"))
                    speech_final = bool(msg.get("speech_final"))
                    from_finalize = bool(msg.get("from_finalize"))
                    if is_final:
                        if text:
                            meta = extract_deepgram_metadata(msg)
                            alt_words = alt0.get("words") if isinstance(alt0.get("words"), list) else []
                            norm_words = [
                                {
                                    "word": w.get("word"),
                                    "punctuated_word": w.get("punctuated_word"),
                                    "start": w.get("start"),
                                    "end": w.get("end"),
                                    "confidence": w.get("confidence"),
                                }
                                for w in alt_words
                                if isinstance(w, dict)
                            ]
                            words_all.extend(norm_words)
                            finals.append(
                                {
                                    "t_ms": t_ms,
                                    "text": text,
                                    "is_final": True,
                                    "speech_final": speech_final,
                                    "from_finalize": from_finalize,
                                    "confidence": meta.utterance_confidence,
                                    "words": norm_words,
                                }
                            )
                        if from_finalize:
                            finalize_event.set()
                    else:
                        if text:
                            if first_interim_ms is None:
                                first_interim_ms = t_ms
                            interims.append({"t_ms": t_ms, "text": text})
            except websockets.ConnectionClosed as closed_exc:
                code = getattr(closed_exc, "code", None)
                if not send_done.is_set() and code not in (1000, 1001, None):
                    raise

        recv_task = asyncio.create_task(_receiver())
        try:
            replay_stats = await replay_pcm_monotonic(
                full_pcm,
                ws.send,
                frame_bytes=FRAME_BYTES,
                frame_interval_s=frame_interval_s,
            )
            send_done.set()
            await ws.send(json.dumps({"type": "Finalize"}))
            try:
                await asyncio.wait_for(finalize_event.wait(), timeout=final_wait_s)
            except asyncio.TimeoutError:
                pass
            try:
                await ws.send(json.dumps({"type": "CloseStream"}))
            except Exception:
                pass
            try:
                await asyncio.wait_for(recv_task, timeout=1.0)
            except asyncio.TimeoutError:
                recv_task.cancel()
                await asyncio.gather(recv_task, return_exceptions=True)
        except Exception:
            recv_task.cancel()
            await asyncio.gather(recv_task, return_exceptions=True)
            raise
    except Exception as exc:
        code, _ = classify_stt_error(exc)
        error_code = code
        error_message = redact_secret(str(exc), dg_key)[:240]
    finally:
        if ws is not None:
            try:
                await conn_ctx.__aexit__(None, None, None)
            except Exception:
                try:
                    await ws.close()
                except Exception:
                    pass

    assembled_text, dup_count = assemble_final_transcript([f["text"] for f in finals])
    word_confs = [float(w["confidence"]) for w in words_all if w.get("confidence") is not None]
    last_final_t_ms = finals[-1]["t_ms"] if finals else None
    speech_end_ref_ms = rec["speech_end_ref_ms"]
    speech_end_to_final_ms = (
        round(last_final_t_ms - speech_end_ref_ms, 1) if last_final_t_ms is not None else None
    )
    status = "error" if error_code else "ok"

    return {
        "id": case["id"],
        "index": rec["index"],
        "category": case.get("category"),
        "wav_path": rec["wav_path"],
        "wav_sha256": rec["wav_sha256"],
        "fingerprint": fingerprint,
        "status": status,
        "error_code": error_code,
        "error_message": error_message,
        "reference": str(case.get("reference") or ""),
        "transcript": assembled_text,
        "empty": status == "ok" and not bool(assembled_text.strip()),
        "interims": interims,
        "finals": finals,
        "words": words_all,
        "word_confidence_avg": round(sum(word_confs) / len(word_confs), 4) if word_confs else None,
        "word_confidence_min": round(min(word_confs), 4) if word_confs else None,
        "audio_duration_s": rec["audio_duration_s"],
        "trailing_silence_s": trailing_s,
        "transmitted_audio_s": transmitted_s,
        "estimated_billable_s": billable_s,
        "replay_duration_ms": replay_stats.get("actual_duration_ms"),
        "expected_replay_duration_ms": replay_stats.get("expected_duration_ms"),
        "replay_drift_ms": replay_stats.get("drift_ms"),
        "jitter_avg_ms": replay_stats.get("jitter_avg_ms"),
        "jitter_max_ms": replay_stats.get("jitter_max_ms"),
        "connection_setup_ms": connection_setup_ms,
        "first_interim_ms": first_interim_ms,
        "speech_end_ref_ms": speech_end_ref_ms,
        "speech_end_ref_source": rec["speech_end_ref_source"],
        "speech_end_to_final_ms": speech_end_to_final_ms,
        "duplicate_final_count": dup_count,
    }


def _summarize_config_payload(cases: list[dict[str, Any]], payload: dict[str, Any]) -> dict[str, Any]:
    """Compute accuracy, latency, reliability, and usage summary from a saved config result JSON."""
    items_raw = payload.get("items") or []
    items_by_id = {str(it["id"]): it for it in items_raw if isinstance(it, dict) and "id" in it}
    tx_map = payload.get("transcripts") if isinstance(payload.get("transcripts"), dict) else {}

    ok_items = [it for it in items_by_id.values() if it.get("status", "ok") == "ok"]
    err_items = [it for it in items_by_id.values() if it.get("status") == "error"]

    if items_by_id:
        scored_cases = [
            score_utterance(c, str(items_by_id[c["id"]].get("transcript", "")))
            for c in cases
            if c["id"] in items_by_id and items_by_id[c["id"]].get("status", "ok") == "ok"
        ]
        all_tx = {cid: str(it.get("transcript", "")) for cid, it in items_by_id.items() if it.get("status", "ok") == "ok"}
        first_interims = [float(it["first_interim_ms"]) for it in ok_items if it.get("first_interim_ms") is not None]
        speech_to_finals = [
            float(it["speech_end_to_final_ms"]) for it in ok_items if it.get("speech_end_to_final_ms") is not None
        ]
        conn_setups = [float(it["connection_setup_ms"]) for it in ok_items if it.get("connection_setup_ms") is not None]
        dup_total = sum(int(it.get("duplicate_final_count") or 0) for it in ok_items)
        empty_count = sum(1 for it in ok_items if not str(it.get("transcript", "")).strip())
        billable_total = round(sum(float(it.get("estimated_billable_s") or 0.0) for it in items_by_id.values()), 2)
        attempted = len(items_by_id)
        succeeded = len(ok_items)
        failed = len(err_items)
        latency = {
            "median_connection_setup_ms": _median(conn_setups),
            "median_first_interim_ms": _median(first_interims),
            "median_final_ms": _median(speech_to_finals),
            "median_speech_end_to_final_ms": _median(speech_to_finals),
            "median_turn_commit_ms": (payload.get("latency") or {}).get("median_turn_commit_ms"),
        }
    else:
        scored_cases = [score_utterance(c, str(tx_map.get(c["id"], ""))) for c in cases]
        all_tx = {str(k): str(v) for k, v in tx_map.items()}
        dup_total = payload.get("duplicate_transcript_count")
        empty_count = sum(1 for r in scored_cases if r["empty"])
        billable_total = None
        attempted = len(cases)
        succeeded = len(cases)
        failed = 0
        latency = payload.get("latency", {}) if isinstance(payload.get("latency"), dict) else {}

    summary = aggregate_scores(scored_cases)
    return {
        "summary": summary,
        "transcripts": all_tx,
        "items_by_id": items_by_id,
        "latency": latency,
        "duplicate_transcript_count": dup_total,
        "empty_transcript_count": empty_count,
        "attempted_requests": attempted,
        "successful_requests": succeeded,
        "failed_requests": failed,
        "estimated_billable_s": billable_total,
    }


def _build_endpointing_streams_from_results(
    cases: list[dict[str, Any]],
    results_by_config: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    case_map = {str(c["id"]): c for c in cases}
    streams: list[dict[str, Any]] = []
    for cfg_id, res in results_by_config.items():
        for cid, it in (res.get("items_by_id") or {}).items():
            if it.get("status", "ok") != "ok":
                continue
            case = case_map.get(cid, {})
            streams.append(
                {
                    "config_id": cfg_id,
                    "case_id": cid,
                    "speech_end_ms": float(it.get("speech_end_ref_ms") or 0.0),
                    "events": it.get("finals") or [],
                    "expected_intent": case.get("expected_intent"),
                }
            )
    return streams


def _rank_primary_configs(
    configs: list[dict[str, Any]],
    results_by_config: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Rank deployment candidates A-D separately from diagnostic E."""
    ranked: list[dict[str, Any]] = []
    for cfg in configs:
        if cfg.get("is_diagnostic"):
            continue
        res = results_by_config.get(cfg["id"])
        if not res or res.get("successful_requests", 0) == 0:
            continue
        s = res.get("summary") or {}
        norm_wer = s.get("mean_norm_wer")
        raw_wer = s.get("mean_raw_wer")
        unseen = s.get("unseen_name_accuracy")
        ranked.append(
            {
                "config_id": cfg["id"],
                "successful_requests": res["successful_requests"],
                "attempted_requests": res["attempted_requests"],
                "mean_norm_wer": norm_wer,
                "mean_raw_wer": raw_wer,
                "mean_cer": s.get("mean_cer"),
                "unseen_name_accuracy": unseen,
                "domain_entity_accuracy": s.get("domain_entity_accuracy"),
                "negation_preservation": s.get("negation_preservation"),
                "median_speech_end_to_final_ms": (res.get("latency") or {}).get("median_speech_end_to_final_ms"),
            }
        )
    ranked.sort(
        key=lambda r: (
            r["mean_norm_wer"] if r["mean_norm_wer"] is not None else 999.0,
            -(r["unseen_name_accuracy"] if r["unseen_name_accuracy"] is not None else -1.0),
            r["mean_raw_wer"] if r["mean_raw_wer"] is not None else 999.0,
        )
    )
    for idx, row in enumerate(ranked, start=1):
        row["rank"] = idx
    return ranked


def generate_all_reports(
    cases: list[dict[str, Any]],
    configs: list[dict[str, Any]],
    usage: dict[str, Any],
    results_dir: Path,
    reports_dir: Path,
    *,
    candidate_id: str = "B_business_keyterms",
    write_report_path: Path | None = None,
) -> dict[str, Path]:
    """Generate comparison_report.md, comparison_summary.json, utterance_comparison.csv, endpointing_report.md."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    results_by_config: dict[str, dict[str, Any]] = {}
    for cfg in configs:
        res_path = results_dir / f"{cfg['id']}.json"
        if not res_path.exists():
            continue
        payload = json.loads(res_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            results_by_config[cfg["id"]] = _summarize_config_payload(cases, payload)

    ranking = _rank_primary_configs(configs, results_by_config)
    md = render_comparison_markdown(
        cases, configs, usage, results_by_config=results_by_config, candidate_id=candidate_id
    )
    if ranking:
        rank_lines = [
            "",
            "## Deployment Candidate Ranking (A–D Only — Excludes Diagnostic E)",
            "",
            "> Do **not** recommend a configuration solely because it performs well on known evaluation-only names (Config E).",
            "",
            "| Rank | Config | Ok / Attempted | Norm WER | Raw WER | Unseen Name | Entity | Negation | Med Speech-End→Final (ms) |",
            "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for r in ranking:
            rank_lines.append(
                f"| {r['rank']} | {r['config_id']} | {r['successful_requests']}/{r['attempted_requests']} | "
                f"{_fmt_num(r['mean_norm_wer'])} | {_fmt_num(r['mean_raw_wer'])} | "
                f"{_fmt_pct(r['unseen_name_accuracy'])} | {_fmt_pct(r['domain_entity_accuracy'])} | "
                f"{_fmt_pct(r['negation_preservation'])} | {_fmt_num(r['median_speech_end_to_final_ms'])} |"
            )
        md = md.rstrip() + "\n" + "\n".join(rank_lines) + "\n"

    report_md_path = write_report_path or (reports_dir / "comparison_report.md")
    report_md_path.parent.mkdir(parents=True, exist_ok=True)
    report_md_path.write_text(md, encoding="utf-8")

    summary_json_path = reports_dir / "comparison_summary.json"
    summary_payload = {
        "manifest_cases": len(cases),
        "usage": usage,
        "primary_ranking_a_to_d": ranking,
        "diagnostic_note": (
            "Config E uses evaluation-only known names and is intentionally excluded from deployment ranking."
        ),
        "configs": {
            cfg["id"]: {
                "model": cfg["model"],
                "language": cfg["language"],
                "keyterm_status": cfg["keyterm_status"],
                "is_diagnostic": cfg["is_diagnostic"],
                "effective_params": cfg.get("params") or {},
                "keyterm_count": len(cfg.get("keyterms") or []),
                "attempted_requests": results_by_config.get(cfg["id"], {}).get("attempted_requests", 0),
                "successful_requests": results_by_config.get(cfg["id"], {}).get("successful_requests", 0),
                "failed_requests": results_by_config.get(cfg["id"], {}).get("failed_requests", 0),
                "empty_transcript_count": results_by_config.get(cfg["id"], {}).get("empty_transcript_count"),
                "duplicate_transcript_count": results_by_config.get(cfg["id"], {}).get("duplicate_transcript_count"),
                "estimated_billable_s": results_by_config.get(cfg["id"], {}).get("estimated_billable_s"),
                "summary": results_by_config.get(cfg["id"], {}).get("summary", {}),
                "latency": results_by_config.get(cfg["id"], {}).get("latency", {}),
            }
            for cfg in configs
        },
    }
    _atomic_write_json(summary_json_path, summary_payload)

    csv_path = reports_dir / "utterance_comparison.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "config_id",
                "id",
                "category",
                "status",
                "error_code",
                "reference",
                "transcript",
                "raw_wer",
                "norm_wer",
                "cer",
                "empty",
                "exact_name_ok",
                "connection_setup_ms",
                "first_interim_ms",
                "speech_end_ref_ms",
                "speech_end_to_final_ms",
                "duplicate_final_count",
                "estimated_billable_s",
            ]
        )
        for cfg in configs:
            res = results_by_config.get(cfg["id"])
            if not res:
                continue
            items_by_id = res.get("items_by_id") or {}
            for c in cases:
                cid = str(c["id"])
                it = items_by_id.get(cid)
                if it is None and cid not in (res.get("transcripts") or {}):
                    continue
                status = it.get("status", "ok") if it else "ok"
                tx = str(it.get("transcript", "")) if it else str(res["transcripts"].get(cid, ""))
                sc = score_utterance(c, tx) if status == "ok" else {}
                writer.writerow(
                    [
                        cfg["id"],
                        cid,
                        c.get("category"),
                        status,
                        it.get("error_code") if it else None,
                        c.get("reference"),
                        tx,
                        sc.get("raw_wer"),
                        sc.get("norm_wer"),
                        sc.get("cer"),
                        sc.get("empty"),
                        sc.get("exact_name_ok"),
                        it.get("connection_setup_ms") if it else None,
                        it.get("first_interim_ms") if it else None,
                        it.get("speech_end_ref_ms") if it else None,
                        it.get("speech_end_to_final_ms") if it else None,
                        it.get("duplicate_final_count") if it else None,
                        it.get("estimated_billable_s") if it else None,
                    ]
                )

    streams = _build_endpointing_streams_from_results(cases, results_by_config)
    ep_rows = replay_endpointing_events(streams) if streams else simulate_endpointing_candidates()
    ep_lines = [
        "# Milestone 7.4.1 — Endpointing Report",
        "",
        f"- Source: `{'captured_stt_events' if streams else 'theoretical_simulation_no_captured_events'}`",
        f"- Streams analyzed: {len(streams)}",
        "",
    ]
    if streams:
        ep_lines.extend(
            [
                "| VAD Stop (s) | Effective STT Wait (ms) | Med Speech-End→VAD (ms) | Med Speech-End→Final (ms) | Med Final→Commit (ms) | Med Total→Commit (ms) | Empty Rate | Frag Rate | Confirm Safety |",
                "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in ep_rows:
            ep_lines.append(
                f"| {r['vad_stop_secs']} | {r['effective_stt_wait_ms']} | "
                f"{_fmt_num(r['median_speech_end_to_vad_stop_ms'])} | {_fmt_num(r['median_speech_end_to_final_ms'])} | "
                f"{_fmt_num(r['median_final_to_commit_ms'])} | {_fmt_num(r['median_total_speech_end_to_commit_ms'])} | "
                f"{_fmt_pct(r['empty_transcript_rate'])} | {_fmt_pct(r['fragmented_utterance_rate'])} | "
                f"{_fmt_pct(r['confirmation_safety'])} |"
            )
    else:
        ep_lines.extend(
            [
                "No captured STT event streams found yet; showing theoretical Pipecat 1.19.0 simulation.",
                "",
                "| VAD Stop (s) | Effective STT Wait (ms) | Short Answer Commit (s) | Statement Commit (s) | Resumed Grace Commit (s) |",
                "| ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in ep_rows:
            ep_lines.append(
                f"| {r['vad_stop_secs']} | {round(r['effective_stt_wait_secs'] * 1000, 1)} | "
                f"{r['speech_end_to_commit_short_answer_s']} | {r['speech_end_to_commit_statement_s']} | "
                f"{r['speech_end_to_commit_resumed_grace_s']} |"
            )

    ep_path = reports_dir / "endpointing_report.md"
    ep_path.write_text("\n".join(ep_lines) + "\n", encoding="utf-8")

    return {
        "comparison_report": report_md_path,
        "comparison_summary": summary_json_path,
        "utterance_comparison": csv_path,
        "endpointing_report": ep_path,
    }


async def run_live_benchmark(
    cases: list[dict[str, Any]],
    configs: list[dict[str, Any]],
    recordings: list[dict[str, Any]],
    *,
    results_dir: Path,
    reports_dir: Path,
    max_billable_seconds: float,
    trailing_silence_ms: int = DEFAULT_TRAILING_SILENCE_MS,
    connect_timeout_s: float = DEFAULT_CONNECT_TIMEOUT_S,
    final_wait_s: float = DEFAULT_FINAL_WAIT_S,
    resume: bool = False,
    dg_key: str | None = None,
    ws_connect: Callable[..., Any] | None = None,
    frame_interval_s: float = FRAME_MS / 1000.0,
    candidate_id: str = "B_business_keyterms",
    write_report_path: Path | None = None,
) -> dict[str, Any]:
    """Execute sequential Deepgram live streaming benchmark with budget enforcement & resume."""
    if not cases or not recordings:
        raise ValueError("Cannot run live benchmark without validated recordings.")
    if dg_key is None:
        from app.config import get_settings

        settings = get_settings()
        secret = settings.deepgram_api_key
        dg_key = secret.get_secret_value().strip() if secret is not None else ""
    if not dg_key:
        raise ValueError("DEEPGRAM_API_KEY is missing in backend environment.")

    rec_by_id = {r["id"]: r for r in recordings}
    results_dir.mkdir(parents=True, exist_ok=True)

    # Calculate exact remaining billable seconds considering --resume skips.
    existing_by_cfg: dict[str, dict[str, dict[str, Any]]] = {}
    planned_billable_s = 0.0
    for cfg in configs:
        res_path = results_dir / f"{cfg['id']}.json"
        existing_items: dict[str, dict[str, Any]] = {}
        if resume and res_path.exists():
            try:
                loaded = json.loads(res_path.read_text(encoding="utf-8"))
                for it in loaded.get("items") or []:
                    if isinstance(it, dict) and "id" in it:
                        existing_items[str(it["id"])] = it
            except Exception:
                existing_items = {}
        existing_by_cfg[cfg["id"]] = existing_items
        for case in cases:
            rec = rec_by_id[case["id"]]
            fp = compute_case_fingerprint(case, rec["wav_sha256"], cfg, trailing_silence_ms)
            prev = existing_items.get(case["id"])
            if resume and prev and prev.get("status") == "ok" and prev.get("fingerprint") == fp:
                continue
            _, _, billable_s = compute_transmitted_seconds(rec["audio_duration_s"], trailing_silence_ms)
            planned_billable_s += billable_s

    planned_billable_s = round(planned_billable_s, 2)
    if planned_billable_s > max_billable_seconds:
        raise ValueError(
            f"Planned billable duration ({planned_billable_s}s including trailing silence padding) "
            f"exceeds --max-billable-seconds ({max_billable_seconds}s)."
        )

    spent_billable_s = 0.0
    executed_requests = 0
    skipped_requests = 0
    failed_requests = 0
    budget_stopped = False

    for cfg in configs:
        res_path = results_dir / f"{cfg['id']}.json"
        items_map = dict(existing_by_cfg[cfg["id"]])
        # Keep only items belonging to current manifest order.
        for case in cases:
            cid = case["id"]
            rec = rec_by_id[cid]
            fp = compute_case_fingerprint(case, rec["wav_sha256"], cfg, trailing_silence_ms)
            prev = items_map.get(cid)
            if resume and prev and prev.get("status") == "ok" and prev.get("fingerprint") == fp:
                skipped_requests += 1
                continue

            _, _, next_billable_s = compute_transmitted_seconds(rec["audio_duration_s"], trailing_silence_ms)
            if spent_billable_s + next_billable_s > max_billable_seconds:
                budget_stopped = True
                break

            item = await stream_deepgram_utterance(
                dg_key,
                case,
                rec,
                cfg,
                trailing_silence_ms=trailing_silence_ms,
                connect_timeout_s=connect_timeout_s,
                final_wait_s=final_wait_s,
                ws_connect=ws_connect,
                frame_interval_s=frame_interval_s,
            )
            items_map[cid] = item
            spent_billable_s = round(spent_billable_s + item["estimated_billable_s"], 2)
            executed_requests += 1
            if item["status"] == "error":
                failed_requests += 1

            ordered_items = [items_map[c["id"]] for c in cases if c["id"] in items_map]
            payload = {
                "config_id": cfg["id"],
                "model": cfg["model"],
                "language": cfg["language"],
                "keyterm_status": cfg["keyterm_status"],
                "keyterms": cfg.get("keyterms") or [],
                "is_diagnostic": cfg["is_diagnostic"],
                "effective_params": cfg.get("params") or {},
                "trailing_silence_ms": trailing_silence_ms,
                "attempted_requests": len(ordered_items),
                "successful_requests": sum(1 for it in ordered_items if it.get("status") == "ok"),
                "failed_requests": sum(1 for it in ordered_items if it.get("status") == "error"),
                "transcripts": {it["id"]: it["transcript"] for it in ordered_items if it.get("status") == "ok"},
                "items": ordered_items,
            }
            _atomic_write_json(res_path, payload)
        if budget_stopped:
            break

    usage = estimate_benchmark_usage(
        cases, configs, wav_dir=Path(recordings[0]["wav_path"]).parent, trailing_silence_ms=trailing_silence_ms
    )
    report_paths = generate_all_reports(
        cases,
        configs,
        usage,
        results_dir,
        reports_dir,
        candidate_id=candidate_id,
        write_report_path=write_report_path,
    )
    return {
        "executed_requests": executed_requests,
        "skipped_requests": skipped_requests,
        "failed_requests": failed_requests,
        "spent_billable_seconds": spent_billable_s,
        "budget_stopped": budget_stopped,
        "reports": {k: str(v) for k, v in report_paths.items()},
    }


def estimate_benchmark_usage(
    cases: list[dict[str, Any]],
    configs: list[dict[str, Any]],
    *,
    wav_dir: Path | None = None,
    fallback_seconds_per_case: float = 3.5,
    trailing_silence_ms: int = 0,
) -> dict[str, Any]:
    """Compute exact (if WAVs present) or estimated billable duration and Deepgram cost."""
    measured_count = 0
    total_audio_s = 0.0
    total_billable_single_s = 0.0
    for idx, case in enumerate(cases, start=1):
        wav_path = resolve_wav_path(wav_dir, case, idx) if wav_dir is not None else None
        if wav_path is not None:
            with wave.open(str(wav_path), "rb") as wf:
                case_s = wf.getnframes() / float(wf.getframerate())
            total_audio_s += case_s
            measured_count += 1
        else:
            case_s = fallback_seconds_per_case
            total_audio_s += case_s
        if trailing_silence_ms > 0:
            _, _, billable_case_s = compute_transmitted_seconds(case_s, trailing_silence_ms)
            total_billable_single_s += billable_case_s
        else:
            total_billable_single_s += case_s

    total_audio_s = round(total_audio_s, 2)
    total_billable_single_s = round(total_billable_single_s, 2)
    per_config: list[dict[str, Any]] = []
    total_list_usd = 0.0
    total_promo_usd = 0.0
    for cfg in configs:
        list_usd = round((total_billable_single_s / 60.0) * cfg["usd_per_min_list"], 5)
        promo_usd = round((total_billable_single_s / 60.0) * cfg["usd_per_min_promo"], 5)
        total_list_usd += list_usd
        total_promo_usd += promo_usd
        per_config.append(
            {
                "id": cfg["id"],
                "model": cfg["model"],
                "language": cfg["language"],
                "keyterm_status": cfg["keyterm_status"],
                "keyterm_count": len(cfg.get("keyterms") or []),
                "effective_params": cfg.get("params") or {},
                "is_diagnostic": cfg["is_diagnostic"],
                "audio_seconds": total_audio_s,
                "billable_seconds": total_billable_single_s,
                "request_count": len(cases),
                "estimated_cost_list_usd": list_usd,
                "estimated_cost_promo_usd": promo_usd,
            }
        )

    return {
        "duration_source": "measured_wav" if measured_count == len(cases) and cases else "estimated",
        "measured_wav_count": measured_count,
        "total_cases": len(cases),
        "single_pass_audio_seconds": total_audio_s,
        "trailing_silence_ms": trailing_silence_ms,
        "single_pass_billable_seconds": total_billable_single_s,
        "config_count": len(configs),
        "total_billable_audio_seconds": round(total_billable_single_s * len(configs), 2),
        "total_requests": len(cases) * len(configs),
        "estimated_total_list_usd": round(total_list_usd, 5),
        "estimated_total_promo_usd": round(total_promo_usd, 5),
        "per_config": per_config,
        "pricing_note": (
            "Deepgram Nova-3 PAYG streaming rates (billed per second): "
            "monolingual $0.0077/min list ($0.0048/min promo), "
            "multilingual $0.0092/min list ($0.0058/min promo). "
            "Includes trailing silence padding when trailing_silence_ms > 0. "
            "Keyterm add-on surcharge may apply per Deepgram billing plan."
        ),
    }


def _word_diff(reference: str, hypothesis: str) -> tuple[list[str], list[str]]:
    """Return (missing_words, incorrect_or_extra_words) using normalized word tokens."""
    ref_words = normalize_text(reference).split()
    hyp_words = normalize_text(hypothesis).split()
    missing: list[str] = []
    incorrect: list[str] = []
    # Multiset diff keeps implementation concise and readable for per-utterance tables.
    remaining_hyp = list(hyp_words)
    for w in ref_words:
        if w in remaining_hyp:
            remaining_hyp.remove(w)
        else:
            missing.append(w)
    incorrect.extend(remaining_hyp)
    return missing, incorrect


def _entity_errors(case: dict[str, Any], hypothesis: str) -> list[str]:
    hyp_norm = normalize_text(hypothesis)
    errors: list[str] = []
    for name in case.get("personal_names") or []:
        if not re.search(rf"\b{re.escape(str(name).lower())}\b", (hypothesis or "").lower()):
            errors.append(f"name:{name}")
    for ent in case.get("entities") or []:
        if normalize_text(str(ent)) not in hyp_norm:
            errors.append(f"entity:{ent}")
    for cur in case.get("currencies") or []:
        if normalize_text(str(cur)) not in hyp_norm:
            errors.append(f"currency:{cur}")
    return errors


def replay_endpointing_events(
    event_streams: list[dict[str, Any]],
    *,
    candidates: tuple[float, ...] = (0.60, 0.40, 0.30, 0.20),
    deepgram_ttfs_p99_s: float = 0.35,
    turnsense_post_vad_complete_s: float = 0.20,
    turnsense_short_answer_s: float = 0.12,
) -> list[dict[str, Any]]:
    """Offline endpointing replay on captured STT event streams (zero billable STT calls)."""
    results: list[dict[str, Any]] = []
    for vad_stop in candidates:
        vad_stop_ms = vad_stop * 1000.0
        effective_stt_wait_ms = max(0.0, deepgram_ttfs_p99_s - vad_stop) * 1000.0
        speech_to_vad: list[float] = []
        speech_to_first_final: list[float] = []
        speech_to_last_final: list[float] = []
        final_to_commit: list[float] = []
        speech_to_commit: list[float] = []
        premature = 0
        fragmented = 0
        empty = 0
        continued_total = 0
        continued_protected = 0
        confirm_total = 0
        confirm_safe = 0

        for stream in event_streams:
            speech_end_ms = float(stream.get("speech_end_ms", 0.0))
            events = stream.get("events", [])
            finals = [e for e in events if e.get("is_final") and str(e.get("text", "")).strip()]
            first_final_ms = float(finals[0]["t_ms"]) if finals else None
            last_final_ms = float(finals[-1]["t_ms"]) if finals else None
            commit_delay_ms = max(
                effective_stt_wait_ms,
                (turnsense_short_answer_s if len(finals) <= 1 else turnsense_post_vad_complete_s) * 1000.0,
            )
            vad_at_ms = speech_end_ms + vad_stop_ms
            commit_at_ms = max(vad_at_ms + commit_delay_ms, last_final_ms or 0.0)

            speech_to_vad.append(round(vad_at_ms - speech_end_ms, 1))
            if first_final_ms is not None:
                speech_to_first_final.append(round(first_final_ms - speech_end_ms, 1))
                speech_to_last_final.append(round((last_final_ms or first_final_ms) - speech_end_ms, 1))
                final_to_commit.append(round(max(0.0, commit_at_ms - (last_final_ms or first_final_ms)), 1))
            else:
                empty += 1
            speech_to_commit.append(round(commit_at_ms - speech_end_ms, 1))

            continued_after = stream.get("continued_speech_after_ms")
            if continued_after is not None:
                continued_total += 1
                if commit_at_ms >= speech_end_ms + float(continued_after):
                    continued_protected += 1
                else:
                    premature += 1

            if len(finals) > 1 and any(float(e["t_ms"]) > vad_at_ms for e in finals[1:]):
                fragmented += 1

            expected_intent = stream.get("expected_intent")
            if expected_intent:
                confirm_total += 1
                committed_text = " ".join(
                    str(e.get("text", "")) for e in finals if float(e["t_ms"]) <= commit_at_ms
                )
                pred = classify_confirmation_intent(committed_text, is_final=True)
                if expected_intent == "confirm" and pred == "confirm":
                    confirm_safe += 1
                elif expected_intent != "confirm" and pred != "confirm":
                    confirm_safe += 1

        n = len(event_streams) or 1
        results.append(
            {
                "mode": "simulated_from_captured_events",
                "vad_stop_secs": vad_stop,
                "effective_stt_wait_ms": round(effective_stt_wait_ms, 1),
                "sample_count": len(event_streams),
                "median_speech_end_to_vad_stop_ms": _median(speech_to_vad),
                "median_speech_end_to_first_final_ms": _median(speech_to_first_final),
                "median_speech_end_to_last_final_ms": _median(speech_to_last_final),
                "median_speech_end_to_final_ms": _median(speech_to_last_final),
                "median_final_to_commit_ms": _median(final_to_commit),
                "median_total_speech_end_to_commit_ms": _median(speech_to_commit),
                "premature_endpoint_rate": round(premature / n, 4),
                "fragmented_utterance_rate": round(fragmented / n, 4),
                "empty_transcript_rate": round(empty / n, 4),
                "continued_speech_protection": (
                    round(continued_protected / continued_total, 4) if continued_total else None
                ),
                "confirmation_safety": (
                    round(confirm_safe / confirm_total, 4) if confirm_total else None
                ),
            }
        )
    return results


def _fmt_pct(val: float | None) -> str:
    return "n/a" if val is None else f"{val * 100:.1f}%"


def _fmt_num(val: float | int | None, suffix: str = "") -> str:
    return "n/a" if val is None else f"{val}{suffix}"


def render_comparison_markdown(
    cases: list[dict[str, Any]],
    configs: list[dict[str, Any]],
    usage: dict[str, Any],
    results_by_config: dict[str, dict[str, Any]] | None = None,
    candidate_id: str = "B_business_keyterms",
) -> str:
    """Render primary (A-D) & diagnostic (E) comparison tables plus per-utterance table."""
    results_by_config = results_by_config or {}
    lines = [
        "# Milestone 7.4.1 — STT Configuration Comparison Report",
        "",
        f"> **Small-sample note:** `n={len(cases)}` utterances. Do **not** claim statistical significance from a small human evaluation set.",
        "",
        f"- Duration source: `{usage['duration_source']}` ({usage['single_pass_audio_seconds']}s single pass)",
        f"- Configurations: {usage['config_count']} (total billable: {usage['total_billable_audio_seconds']}s)",
        f"- Estimated total Deepgram cost (list / promo): `${usage['estimated_total_list_usd']:.5f}` / `${usage['estimated_total_promo_usd']:.5f}` USD",
        "",
    ]

    header = (
        "| Config | Model | Language | Keyterms | Audio (s) | Reqs | Raw WER | Norm WER | CER | "
        "Name Exact | Held-Out Name | Entity | Time | Currency | Negation | Confirm Intent | "
        "Med Interim (ms) | Med Final (ms) | Med Commit (ms) | Dups | Est Cost (list/promo) |"
    )
    sep = "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"

    def _row(cfg: dict[str, Any]) -> str:
        u = next((p for p in usage["per_config"] if p["id"] == cfg["id"]), {})
        res = results_by_config.get(cfg["id"], {})
        summary = res.get("summary", {})
        lat = res.get("latency", {})
        cost_str = f"${u.get('estimated_cost_list_usd', 0):.5f} / ${u.get('estimated_cost_promo_usd', 0):.5f}"
        return (
            f"| {cfg['id']} | {cfg['model']} | {cfg['language']} | {cfg['keyterm_status']} | "
            f"{u.get('audio_seconds', 'n/a')} | {u.get('request_count', len(cases))} | "
            f"{_fmt_num(summary.get('mean_raw_wer'))} | {_fmt_num(summary.get('mean_norm_wer'))} | "
            f"{_fmt_num(summary.get('mean_cer'))} | "
            f"{_fmt_pct(summary.get('exact_personal_name_match_rate'))} | "
            f"{_fmt_pct(summary.get('unseen_name_accuracy'))} | "
            f"{_fmt_pct(summary.get('domain_entity_accuracy'))} | "
            f"{_fmt_pct(summary.get('time_accuracy'))} | "
            f"{_fmt_pct(summary.get('currency_accuracy'))} | "
            f"{_fmt_pct(summary.get('negation_preservation'))} | "
            f"{_fmt_pct(summary.get('confirmation_intent_accuracy'))} | "
            f"{_fmt_num(lat.get('median_first_interim_ms'))} | "
            f"{_fmt_num(lat.get('median_final_ms'))} | "
            f"{_fmt_num(lat.get('median_turn_commit_ms'))} | "
            f"{_fmt_num(res.get('duplicate_transcript_count'))} | {cost_str} |"
        )

    lines.append("## Primary Accuracy Comparison (A–D)")
    lines.append("")
    lines.append(header)
    lines.append(sep)
    for cfg in configs:
        if not cfg["is_diagnostic"]:
            lines.append(_row(cfg))

    diag_cfgs = [c for c in configs if c["is_diagnostic"]]
    if diag_cfgs:
        lines.extend(
            [
                "",
                "## Diagnostic Known-Name Experiment (E — Separate from Primary Comparison)",
                "",
                "Measures the impact of prior vocabulary knowledge only, **not** unseen-customer recognition.",
                "",
                header,
                sep,
            ]
        )
        for cfg in diag_cfgs:
            lines.append(_row(cfg))

    base_tx = results_by_config.get("A_baseline", {}).get("transcripts", {})
    cand_tx = results_by_config.get(candidate_id, {}).get("transcripts", {})
    lines.extend(
        [
            "",
            f"## Per-Utterance Comparison (Baseline: `A_baseline` vs Candidate: `{candidate_id}`)",
            "",
            "| ID | Reference text | Baseline transcript | Candidate transcript | Entity errors | Missing words | Incorrect words |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for c in cases:
        cid = c["id"]
        ref = str(c.get("reference") or "")
        b = str(base_tx.get(cid, ""))
        k = str(cand_tx.get(cid, ""))
        target = k or b
        ent_err = ", ".join(_entity_errors(c, target)) if target else "n/a (not run)"
        missing, incorrect = _word_diff(ref, target) if target else ([], [])
        lines.append(
            f"| {cid} | {ref} | {b or '—'} | {k or '—'} | {ent_err or 'none'} | "
            f"{', '.join(missing) or 'none'} | {', '.join(incorrect) or 'none'} |"
        )

    return "\n".join(lines) + "\n"


def _select_configs(all_configs: list[dict[str, Any]], requested_ids: list[str] | None) -> list[dict[str, Any]]:
    if not requested_ids:
        return all_configs
    by_id = {c["id"]: c for c in all_configs}
    unknown = [cid for cid in requested_ids if cid not in by_id]
    if unknown:
        raise ValueError(f"Unknown config id(s): {', '.join(unknown)}. Valid: {', '.join(by_id)}")
    return [by_id[cid] for cid in requested_ids]


def main() -> None:
    parser = argparse.ArgumentParser(description="Milestone 7.4.1 offline-first STT evaluation & endpointing tool.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--validate", action="store_true", help="Validate all WAV recordings offline and exit.")
    parser.add_argument("--dry-run", action="store_true", help="Inspect manifest, A-E matrix & cost estimate (offline).")
    parser.add_argument("--plan", action="store_true", help="Alias for --dry-run showing full A-D + E comparison plan.")
    parser.add_argument("--simulate-endpointing", action="store_true", help="Print VAD_STOP_SECS timing matrix.")
    parser.add_argument(
        "--endpointing-events",
        type=Path,
        default=None,
        help="Offline JSON file or results dir of captured STT event streams for VAD_STOP_SECS replay.",
    )
    parser.add_argument("--score", type=Path, default=None, help="Score a JSON file mapping case id -> hypothesis text.")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="Directory of saved <config_id>.json results (default for --live: .artifacts/mic_eval/results).",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=DEFAULT_REPORT_DIR,
        help="Directory to write comparison_report.md, comparison_summary.json, utterance_comparison.csv, endpointing_report.md.",
    )
    parser.add_argument("--candidate", type=str, default="B_business_keyterms", help="Candidate config id for per-utterance table.")
    parser.add_argument("--wav-dir", type=Path, default=None, help="Directory of recorded 16 kHz mono PCM16 WAV files.")
    parser.add_argument("--write-report", type=Path, default=None, help="Optional output path for markdown comparison report.")
    parser.add_argument("--wav", type=Path, default=None, help="Local 16 kHz mono PCM16 WAV for optional replay.")
    parser.add_argument("--ref", type=str, default="", help="Reference text for --wav.")
    parser.add_argument(
        "--configs",
        nargs="+",
        default=None,
        help="Explicit config IDs to evaluate (e.g. A_baseline B_business_keyterms C_general_en D_multilingual).",
    )
    parser.add_argument("--live", action="store_true", help="Explicit opt-in flag required for billable Deepgram calls.")
    parser.add_argument("--resume", action="store_true", help="Skip completed matching evaluations using saved fingerprints.")
    parser.add_argument("--max-audio-seconds", type=float, default=60.0, help="Budget cap for single WAV replay.")
    parser.add_argument(
        "--max-billable-seconds",
        type=float,
        default=None,
        help="Hard cap on total billable audio seconds (required with --live).",
    )
    parser.add_argument(
        "--trailing-silence-ms",
        type=int,
        default=DEFAULT_TRAILING_SILENCE_MS,
        help="Trailing silence appended per utterance (ms), included in billable usage.",
    )
    parser.add_argument("--connect-timeout-seconds", type=float, default=DEFAULT_CONNECT_TIMEOUT_S)
    parser.add_argument("--final-wait-seconds", type=float, default=DEFAULT_FINAL_WAIT_S)
    parser.add_argument("--no-diagnostic", action="store_true", help="Omit diagnostic Config E from plan/report.")
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    cases = manifest.get("cases", [])
    all_configs = build_stt_config_matrix(include_diagnostic=not args.no_diagnostic or bool(args.configs and "E_diagnostic_known_names" in args.configs))
    try:
        configs = _select_configs(all_configs, args.configs)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    if args.simulate_endpointing:
        print(json.dumps(simulate_endpointing_candidates(), indent=2))
        return

    if args.endpointing_events is not None:
        if args.endpointing_events.is_dir():
            results_by_cfg: dict[str, dict[str, Any]] = {}
            for cfg in configs:
                p = args.endpointing_events / f"{cfg['id']}.json"
                if p.exists():
                    results_by_cfg[cfg["id"]] = _summarize_config_payload(
                        cases, json.loads(p.read_text(encoding="utf-8"))
                    )
            streams = _build_endpointing_streams_from_results(cases, results_by_cfg)
        else:
            loaded = json.loads(args.endpointing_events.read_text(encoding="utf-8"))
            streams = loaded.get("streams", []) if isinstance(loaded, dict) else loaded
        print(json.dumps(replay_endpointing_events(streams), indent=2))
        return

    if args.score is not None:
        raw = json.loads(args.score.read_text(encoding="utf-8"))
        scored = [score_utterance(c, str(raw.get(c["id"], ""))) for c in cases]
        print(json.dumps({"summary": aggregate_scores(scored), "cases": scored}, indent=2))
        return

    if args.validate:
        if args.wav_dir is None:
            raise SystemExit("--validate requires --wav-dir.")
        recordings, errors = validate_wav_recordings(cases, args.wav_dir)
        out = {
            "mode": "validate",
            "manifest": str(args.manifest),
            "wav_dir": str(args.wav_dir),
            "expected_cases": len(cases),
            "valid_recordings": len(recordings),
            "total_audio_seconds": round(sum(r["audio_duration_s"] for r in recordings), 2),
            "errors": errors,
        }
        print(json.dumps(out, indent=2))
        if errors:
            raise SystemExit(1)
        return

    if args.results_dir is not None and not args.live:
        usage = estimate_benchmark_usage(
            cases, configs, wav_dir=args.wav_dir, trailing_silence_ms=args.trailing_silence_ms
        )
        report_paths = generate_all_reports(
            cases,
            configs,
            usage,
            args.results_dir,
            args.reports_dir,
            candidate_id=args.candidate,
            write_report_path=args.write_report,
        )
        print(json.dumps({"mode": "offline_reports", "reports": {k: str(v) for k, v in report_paths.items()}}, indent=2))
        return

    if args.wav is not None and not args.live:
        pcm = read_wav_pcm16_16k(args.wav)
        duration_s = round(len(pcm) / (SAMPLE_RATE * 2), 2)
        est_usd = round((duration_s / 60.0) * DEEPGRAM_NOVA3_USD_PER_MIN_ESTIMATE, 5)
        print(
            json.dumps(
                {
                    "mode": "dry_run_wav_check",
                    "wav": str(args.wav),
                    "bytes": len(pcm),
                    "duration_seconds": duration_s,
                    "estimated_deepgram_cost_usd": est_usd,
                    "within_budget": duration_s <= args.max_audio_seconds,
                    "note": "No network call executed. Pass --live explicitly to stream to Deepgram.",
                },
                indent=2,
            )
        )
        return

    usage = estimate_benchmark_usage(
        cases, configs, wav_dir=args.wav_dir, trailing_silence_ms=args.trailing_silence_ms
    )
    if args.live:
        if args.dry_run:
            raise SystemExit("Do not combine --live and --dry-run.")
        if not args.configs:
            raise SystemExit("--live requires explicit --configs (e.g. A_baseline B_business_keyterms C_general_en D_multilingual).")
        if args.max_billable_seconds is None:
            raise SystemExit("--live requires explicit --max-billable-seconds.")
        if args.wav_dir is None:
            raise SystemExit("--live requires --wav-dir.")

        recordings, errors = validate_wav_recordings(cases, args.wav_dir)
        if errors:
            print(json.dumps({"mode": "live_aborted_validation_failed", "errors": errors}, indent=2))
            raise SystemExit(1)

        print(json.dumps({"mode": "live_precheck", "usage_estimate": usage}, indent=2))
        if usage["total_billable_audio_seconds"] > args.max_billable_seconds and not args.resume:
            raise SystemExit(
                f"Aborting: total billable duration ({usage['total_billable_audio_seconds']}s) exceeds "
                f"--max-billable-seconds ({args.max_billable_seconds}s)."
            )

        results_dir = args.results_dir or DEFAULT_RESULTS_DIR
        try:
            outcome = asyncio.run(
                run_live_benchmark(
                    cases,
                    configs,
                    recordings,
                    results_dir=results_dir,
                    reports_dir=args.reports_dir,
                    max_billable_seconds=args.max_billable_seconds,
                    trailing_silence_ms=args.trailing_silence_ms,
                    connect_timeout_s=args.connect_timeout_seconds,
                    final_wait_s=args.final_wait_seconds,
                    resume=args.resume,
                    candidate_id=args.candidate,
                    write_report_path=args.write_report,
                )
            )
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        print(json.dumps({"mode": "live_complete", **outcome}, indent=2))
        if outcome["failed_requests"] > 0 or outcome["budget_stopped"]:
            raise SystemExit(1)
        return

    by_source: dict[str, int] = {}
    by_category: dict[str, int] = {}
    held_out_names = 0
    for c in cases:
        by_source[c["source"]] = by_source.get(c["source"], 0) + 1
        by_category[c["category"]] = by_category.get(c["category"], 0) + 1
        if c.get("is_held_out_name"):
            held_out_names += 1

    if args.write_report is not None:
        md = render_comparison_markdown(cases, configs, usage, results_by_config={}, candidate_id=args.candidate)
        args.write_report.parent.mkdir(parents=True, exist_ok=True)
        args.write_report.write_text(md, encoding="utf-8")

    max_budget = args.max_billable_seconds if args.max_billable_seconds is not None else 600.0
    print(
        json.dumps(
            {
                "mode": "dry_run_plan" if args.plan else "dry_run",
                "manifest": str(args.manifest),
                "total_cases": len(cases),
                "by_source": by_source,
                "category_count": len(by_category),
                "held_out_name_cases": held_out_names,
                "within_max_billable_seconds": usage["total_billable_audio_seconds"] <= max_budget,
                "max_billable_seconds": max_budget,
                "usage_estimate": usage,
                "report_path": str(args.write_report) if args.write_report else None,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
