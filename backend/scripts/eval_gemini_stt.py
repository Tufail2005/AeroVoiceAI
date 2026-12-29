"""Milestone 7.4.1.1 — Gemini Transcribe Live vs Deepgram Nova-3 Benchmark CLI.

Isolated benchmarking script. Does NOT modify production providers, VAD,
TurnSense, confirmation logic, or existing Deepgram result artifacts.

Default mode is strictly OFFLINE (zero external API calls).
Live Gemini WebSocket streaming requires explicit ``--live``.

Usage (from backend/):
    uv run python scripts/eval_gemini_stt.py --validate --wav-dir .artifacts/mic_eval/wav
    uv run python scripts/eval_gemini_stt.py --dry-run --wav-dir .artifacts/mic_eval/wav
    uv run python scripts/eval_gemini_stt.py --live --wav-dir .artifacts/mic_eval/wav --configs F_gemini_verbatim G_gemini_smart H_gemini_business_vocabulary --max-audio-seconds 450 --max-requests 60
    uv run python scripts/eval_gemini_stt.py --reports-only --wav-dir .artifacts/mic_eval/wav
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import csv
import hashlib
import json
import math
import os
import re
import struct
import sys
import time
import wave
from collections.abc import Callable
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.voice.stt_provider import GEMINI_LIVE_WS_URL, classify_stt_error
from scripts.eval_stt_accuracy import (
    DEFAULT_TRAILING_SILENCE_MS,
    DIAGNOSTIC_KNOWN_NAMES_EVAL_ONLY,
    FRAME_BYTES,
    FRAME_MS,
    FRAME_SAMPLES,
    QUICK_20_MANIFEST,
    SAMPLE_RATE,
    _atomic_write_json,
    _pad_and_append_silence,
    aggregate_scores,
    assemble_final_transcript,
    build_business_vocab_fixture_keyterms,
    build_deepgram_listen_url,
    build_stt_config_matrix,
    compute_transmitted_seconds,
    read_wav_pcm16_16k,
    redact_secret,
    replay_endpointing_events,
    score_utterance,
    validate_wav_recordings,
)

GEMINI_MODEL_ID = "gemini-transcribe-live-1"
GEMINI_DEFAULT_LANGUAGE = "en-IN"
GEMINI_SUPPORTED_MODES = frozenset({"VERBATIM", "SMART"})
GEMINI_AUDIO_INPUT_USD_PER_1M_TOKENS = 2.50
GEMINI_TEXT_OUTPUT_USD_PER_1M_TOKENS = 15.00
# Official Gemini Live API audio tokenization is ~32 tokens/sec (1920 tokens/min) paid-tier estimate.
GEMINI_AUDIO_TOKENS_PER_SEC = 32.0
GEMINI_ESTIMATED_BLENDED_USD_PER_MIN = 0.0064

DEFAULT_CONNECT_TIMEOUT_S = 10.0
DEFAULT_FINAL_WAIT_S = 5.0
DEFAULT_MAX_AUDIO_SECONDS = 450.0
DEFAULT_MAX_REQUESTS = 60

DEFAULT_DG_RESULTS_DIR = Path(__file__).resolve().parents[1] / ".artifacts" / "mic_eval" / "results"
DEFAULT_DG_REPORTS_DIR = Path(__file__).resolve().parents[1] / ".artifacts" / "mic_eval" / "reports"
DEFAULT_GEMINI_DIR = Path(__file__).resolve().parents[1] / ".artifacts" / "mic_eval" / "gemini"
DEFAULT_GEMINI_RESULTS_DIR = DEFAULT_GEMINI_DIR / "results"

_DEEPGRAM_CONFIG_IDS = ("A_baseline", "B_business_keyterms", "C_general_en", "D_multilingual")


def build_gemini_config_matrix(include_diagnostic: bool = False) -> list[dict[str, Any]]:
    """Controlled Gemini Transcribe Live 1 configuration matrix."""
    business_vocab = build_business_vocab_fixture_keyterms()
    configs: list[dict[str, Any]] = [
        {
            "id": "F_gemini_verbatim",
            "label": "F. Gemini Transcribe Live (en-IN, VERBATIM)",
            "provider": "gemini",
            "model": GEMINI_MODEL_ID,
            "language": GEMINI_DEFAULT_LANGUAGE,
            "mode": "VERBATIM",
            "vocab_status": "disabled",
            "custom_vocabulary": [],
            "is_diagnostic": False,
        },
        {
            "id": "G_gemini_smart",
            "label": "G. Gemini Transcribe Live (en-IN, SMART)",
            "provider": "gemini",
            "model": GEMINI_MODEL_ID,
            "language": GEMINI_DEFAULT_LANGUAGE,
            "mode": "SMART",
            "vocab_status": "disabled",
            "custom_vocabulary": [],
            "is_diagnostic": False,
        },
        {
            "id": "H_gemini_business_vocabulary",
            "label": "H. Gemini Transcribe Live (en-IN, VERBATIM + business vocab)",
            "provider": "gemini",
            "model": GEMINI_MODEL_ID,
            "language": GEMINI_DEFAULT_LANGUAGE,
            "mode": "VERBATIM",
            "vocab_status": "business_dynamic",
            "custom_vocabulary": business_vocab,
            "is_diagnostic": False,
        },
    ]
    if include_diagnostic:
        configs.append(
            {
                "id": "I_gemini_known_names_diagnostic",
                "label": "I. Gemini Diagnostic Known Names (eval-only)",
                "provider": "gemini",
                "model": GEMINI_MODEL_ID,
                "language": GEMINI_DEFAULT_LANGUAGE,
                "mode": "VERBATIM",
                "vocab_status": "diagnostic_known_names_eval_only",
                "custom_vocabulary": list(DIAGNOSTIC_KNOWN_NAMES_EVAL_ONLY),
                "is_diagnostic": True,
            }
        )
    for cfg in configs:
        validate_gemini_config(cfg)
    return configs


def validate_gemini_config(cfg: dict[str, Any]) -> None:
    """Validate Gemini setup configuration strictly before opening any socket."""
    mode = str(cfg.get("mode") or "")
    if mode not in GEMINI_SUPPORTED_MODES:
        raise ValueError(
            f"Config {cfg.get('id')}: unsupported mode {mode!r}. Expected one of {sorted(GEMINI_SUPPORTED_MODES)}."
        )
    model = str(cfg.get("model") or "")
    if not model:
        raise ValueError(f"Config {cfg.get('id')}: missing model.")
    vocab = cfg.get("custom_vocabulary") or []
    if len(vocab) > 1000:
        raise ValueError(f"Config {cfg.get('id')}: custom_vocabulary exceeds official 1,000-phrase limit.")
    if not cfg.get("is_diagnostic"):
        eval_names = {n.lower() for n in DIAGNOSTIC_KNOWN_NAMES_EVAL_ONLY}
        leaked = [t for t in vocab if str(t).lower() in eval_names]
        if leaked:
            raise ValueError(
                f"Config {cfg.get('id')}: non-diagnostic config must not include eval-only names: {leaked}"
            )


def build_gemini_setup_payload(cfg: dict[str, Any]) -> dict[str, Any]:
    """Build official ``BidiGenerateContent`` setup payload for ``gemini-transcribe-live-1``."""
    validate_gemini_config(cfg)
    model = str(cfg["model"])
    model_name = model if model.startswith("models/") else f"models/{model}"
    iat: dict[str, Any] = {"mode": str(cfg["mode"])}
    lang = str(cfg.get("language") or "").strip()
    if lang:
        iat["languageCodes"] = [lang]
    vocab = [str(t) for t in (cfg.get("custom_vocabulary") or []) if str(t).strip()]
    if vocab:
        iat["customVocabulary"] = vocab
    return {
        "setup": {
            "model": model_name,
            "generationConfig": {"responseModalities": ["TEXT"]},
            "inputAudioTranscription": iat,
        }
    }


def redact_gemini_secret(text: str, secret: str) -> str:
    """Redact API keys and Google API key patterns from errors/logs/reports."""
    out = redact_secret(text, secret)
    out = re.sub(r"AIza[0-9A-Za-z\-_]{16,}", "[REDACTED]", out)
    out = re.sub(r"(?i)(x-goog-api-key|api_key|key)[=:\s]+[A-Za-z0-9\-_]{12,}", r"\1=[REDACTED]", out)
    return out


def compute_gemini_fingerprint(
    case: dict[str, Any],
    wav_sha256: str,
    cfg: dict[str, Any],
    trailing_silence_ms: int,
    *,
    persistent_session: bool = False,
) -> str:
    """Stable SHA-256 fingerprint for ``--resume`` safety across Gemini configs."""
    payload = {
        "provider": "gemini",
        "case_id": case.get("id"),
        "reference": case.get("reference"),
        "wav_sha256": wav_sha256,
        "config_id": cfg.get("id"),
        "model": cfg.get("model"),
        "language": cfg.get("language"),
        "mode": cfg.get("mode"),
        "custom_vocabulary": cfg.get("custom_vocabulary") or [],
        "trailing_silence_ms": trailing_silence_ms,
        "persistent_session": persistent_session,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def detect_speech_bounds_ms(
    pcm: bytes,
    *,
    sample_rate: int = SAMPLE_RATE,
    frame_ms: int = FRAME_MS,
    rms_threshold: float = 250.0,
) -> tuple[float, float, str]:
    """Energy-based ``(speech_start_ms, speech_end_ms, source)`` shared across providers."""
    frame_samples = int(sample_rate * frame_ms / 1000)
    frame_bytes = frame_samples * 2
    total_ms = round((len(pcm) / float(sample_rate * 2)) * 1000.0, 1)
    num_frames = len(pcm) // frame_bytes
    if num_frames <= 0:
        return 0.0, total_ms, "wav_duration_fallback"
    first_active: int | None = None
    last_active: int | None = None
    for idx in range(num_frames):
        chunk = pcm[idx * frame_bytes : (idx + 1) * frame_bytes]
        samples = struct.unpack(f"<{frame_samples}h", chunk)
        rms = math.sqrt(sum(s * s for s in samples) / float(frame_samples))
        if rms >= rms_threshold:
            if first_active is None:
                first_active = idx
            last_active = idx
    if first_active is None or last_active is None:
        return 0.0, total_ms, "wav_duration_fallback"
    return round(first_active * frame_ms, 1), round((last_active + 1) * frame_ms, 1), "energy_rms"


def assemble_gemini_transcript(segments: list[str], *, mode: str) -> tuple[str, int]:
    """Assemble Gemini transcript respecting ``VERBATIM`` (delta) vs ``SMART`` (cumulative)."""
    non_empty = [" ".join((s or "").split()) for s in segments if (s or "").strip()]
    if not non_empty:
        return "", 0
    if mode.upper() == "SMART":
        # Per official Google docs, SMART mode emits the cumulative session transcript on each update.
        dup_count = 0
        for prev, curr in zip(non_empty, non_empty[1:]):
            if curr.lower() == prev.lower():
                dup_count += 1
        return non_empty[-1], dup_count
    return assemble_final_transcript(non_empty)


async def stream_pcm_monotonic_with_drift(
    pcm: bytes,
    send_frame: Callable[[bytes], Any],
    *,
    frame_bytes: int = FRAME_BYTES,
    frame_interval_s: float = FRAME_MS / 1000.0,
    late_threshold_ms: float = 10.0,
) -> dict[str, Any]:
    """Stream PCM frames at monotonic absolute deadlines and record Windows scheduling drift."""
    frames = [pcm[i : i + frame_bytes] for i in range(0, len(pcm), frame_bytes) if i + frame_bytes <= len(pcm)]
    t0 = time.perf_counter()
    first_audio_sent_s: float | None = None
    last_frame_sent_s: float | None = None
    max_drift_ms = 0.0
    late_frames = 0
    bytes_sent = 0
    for idx, frame in enumerate(frames):
        target = t0 + idx * frame_interval_s
        now = time.perf_counter()
        delay = target - now
        if delay > 0:
            await asyncio.sleep(delay)
        sent_at = time.perf_counter()
        if first_audio_sent_s is None:
            first_audio_sent_s = sent_at
        drift_ms = (sent_at - target) * 1000.0
        if drift_ms > max_drift_ms:
            max_drift_ms = drift_ms
        if drift_ms > late_threshold_ms:
            late_frames += 1
        res = send_frame(frame)
        if asyncio.iscoroutine(res):
            await res
        bytes_sent += len(frame)
        last_frame_sent_s = time.perf_counter()

    actual_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    expected_ms = round(len(frames) * frame_interval_s * 1000.0, 2)
    return {
        "frames_sent": len(frames),
        "audio_bytes_sent": bytes_sent,
        "expected_stream_duration_ms": expected_ms,
        "actual_stream_duration_ms": actual_ms,
        "stream_drift_ms": round(actual_ms - expected_ms, 2),
        "max_scheduling_drift_ms": round(max_drift_ms, 2),
        "late_frames_count": late_frames,
        "first_audio_sent_offset_ms": round(((first_audio_sent_s or t0) - t0) * 1000.0, 2),
        "last_frame_sent_offset_ms": round(((last_frame_sent_s or t0) - t0) * 1000.0, 2),
    }


def _classify_gemini_fatal_error(exc: BaseException | None, server_error: dict[str, Any] | None = None) -> tuple[str, bool]:
    """Return ``(error_code, should_abort_run)``."""
    if server_error is not None:
        code = server_error.get("code")
        msg = str(server_error.get("message") or "").lower()
        if code in (401, 403) or "api key" in msg or "unauth" in msg or "permission" in msg:
            return "provider_authentication_failed", True
        if code == 429 or "quota" in msg or "rate limit" in msg or "resource_exhausted" in msg:
            return "provider_rate_limited", True
        if code == 400 or "unsupported" in msg or "invalid" in msg:
            return "provider_unsupported_configuration", True
        return f"provider_error_{code or 'unknown'}", False
    if exc is None:
        return "provider_error", False
    err_code, _ = classify_stt_error(exc)
    abort = err_code in ("provider_authentication_failed", "provider_rate_limited")
    return err_code, abort


def _make_audio_payload(chunk: bytes) -> str:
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


def _compute_latency_fields(
    *,
    speech_start_ref_ms: float,
    speech_end_ref_ms: float,
    first_interim_ms: float | None,
    first_final_ms: float | None,
    last_final_ms: float | None,
    last_speech_frame_sent_ms: float | None,
) -> dict[str, float | None]:
    return {
        "first_interim_from_speech_start_ms": (
            round(first_interim_ms - speech_start_ref_ms, 1) if first_interim_ms is not None else None
        ),
        "speech_end_to_first_final_ms": (
            round(first_final_ms - speech_end_ref_ms, 1) if first_final_ms is not None else None
        ),
        "speech_end_to_complete_transcript_ms": (
            round(last_final_ms - speech_end_ref_ms, 1) if last_final_ms is not None else None
        ),
        "last_speech_frame_sent_to_final_ms": (
            round(last_final_ms - last_speech_frame_sent_ms, 1)
            if (last_final_ms is not None and last_speech_frame_sent_ms is not None)
            else None
        ),
    }


async def stream_gemini_utterance(
    gem_key: str,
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
    """Stream one WAV file over an isolated Gemini Transcribe Live 1 WebSocket connection."""
    import websockets

    setup_payload = build_gemini_setup_payload(cfg)
    pcm = read_wav_pcm16_16k(Path(rec["wav_path"]))
    speech_start_ref_ms, speech_end_ref_ms, bounds_source = detect_speech_bounds_ms(pcm)
    full_pcm = _pad_and_append_silence(pcm, trailing_silence_ms)
    transmitted_s, trailing_s, _ = compute_transmitted_seconds(rec["audio_duration_s"], trailing_silence_ms)
    fingerprint = compute_gemini_fingerprint(case, rec["wav_sha256"], cfg, trailing_silence_ms)

    connector = ws_connect or websockets.connect
    headers = {"x-goog-api-key": gem_key}

    interims: list[dict[str, Any]] = []
    finals: list[dict[str, Any]] = []
    first_interim_ms: float | None = None
    connection_setup_ms: float | None = None
    provider_ready_ms: float | None = None
    first_audio_sent_ms: float | None = None
    stream_close_time_ms: float | None = None
    replay_stats: dict[str, Any] = {}
    error_code: str | None = None
    error_message: str | None = None
    should_abort = False
    timed_out = False
    forced_finalization = False
    turn_complete_event = asyncio.Event()
    final_received_event = asyncio.Event()
    ws: Any = None
    conn_ctx: Any = None
    t_stream_start = 0.0
    t_conn_start = time.perf_counter()

    try:
        conn_ctx = connector(
            GEMINI_LIVE_WS_URL,
            additional_headers=headers,
            open_timeout=connect_timeout_s,
            close_timeout=5.0,
            max_size=2 * 1024 * 1024,
        )
        ws = await asyncio.wait_for(conn_ctx.__aenter__(), timeout=connect_timeout_s + 1.0)
        connection_setup_ms = round((time.perf_counter() - t_conn_start) * 1000.0, 1)

        await ws.send(json.dumps(setup_payload))
        raw_setup = await asyncio.wait_for(ws.recv(), timeout=connect_timeout_s)
        setup_msg = json.loads(raw_setup) if isinstance(raw_setup, (str, bytes)) else {}
        if isinstance(setup_msg, dict) and "error" in setup_msg:
            error_code, should_abort = _classify_gemini_fatal_error(None, setup_msg.get("error"))
            error_message = redact_gemini_secret(str(setup_msg.get("error")), gem_key)[:240]
            raise RuntimeError(error_code)
        if not isinstance(setup_msg, dict) or "setupComplete" not in setup_msg:
            error_code, should_abort = "provider_unexpected_setup_response", True
            error_message = "Unexpected Gemini setup response (missing setupComplete)."
            raise RuntimeError(error_code)
        provider_ready_ms = round((time.perf_counter() - t_conn_start) * 1000.0, 1)
        t_stream_start = time.perf_counter()

        async def _receiver() -> None:
            nonlocal first_interim_ms, error_code, error_message, should_abort
            try:
                while True:
                    raw = await ws.recv()
                    if not isinstance(raw, (str, bytes)):
                        continue
                    try:
                        msg = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(msg, dict):
                        continue
                    if "error" in msg:
                        error_code, should_abort = _classify_gemini_fatal_error(None, msg.get("error"))
                        error_message = redact_gemini_secret(str(msg.get("error")), gem_key)[:240]
                        turn_complete_event.set()
                        return
                    if "goAway" in msg:
                        turn_complete_event.set()
                        return
                    sc = msg.get("serverContent")
                    if not isinstance(sc, dict):
                        continue
                    t_ms = round((time.perf_counter() - t_stream_start) * 1000.0, 1)
                    interim = sc.get("interimInputTranscription")
                    if isinstance(interim, dict):
                        text = str(interim.get("text") or "").strip()
                        if text:
                            if first_interim_ms is None:
                                first_interim_ms = t_ms
                            interims.append({"t_ms": t_ms, "text": text})
                    final = sc.get("inputTranscription")
                    if isinstance(final, dict):
                        text = str(final.get("text") or "").strip()
                        if text:
                            finals.append({"t_ms": t_ms, "text": text, "is_final": True})
                            final_received_event.set()
                    if sc.get("turnComplete") or sc.get("generationComplete"):
                        turn_complete_event.set()
            except websockets.ConnectionClosed:
                turn_complete_event.set()
            except asyncio.CancelledError:
                return

        recv_task = asyncio.create_task(_receiver())
        try:
            async def _send_chunk(chunk: bytes) -> None:
                nonlocal first_audio_sent_ms
                if first_audio_sent_ms is None:
                    first_audio_sent_ms = round((time.perf_counter() - t_stream_start) * 1000.0, 1)
                await ws.send(_make_audio_payload(chunk))

            replay_stats = await stream_pcm_monotonic_with_drift(
                full_pcm,
                _send_chunk,
                frame_bytes=FRAME_BYTES,
                frame_interval_s=frame_interval_s,
            )
            # Official signal that audio stream ended so server flushes any buffered transcription.
            await ws.send(json.dumps({"realtimeInput": {"audioStreamEnd": True}}))
            forced_finalization = True
            try:
                await asyncio.wait_for(turn_complete_event.wait(), timeout=final_wait_s)
            except asyncio.TimeoutError:
                timed_out = not final_received_event.is_set()
        finally:
            recv_task.cancel()
            await asyncio.gather(recv_task, return_exceptions=True)
    except Exception as exc:
        if error_code is None:
            error_code, should_abort = _classify_gemini_fatal_error(exc)
            error_message = redact_gemini_secret(str(exc), gem_key)[:240]
    finally:
        if ws is not None:
            t_close = time.perf_counter()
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
            stream_close_time_ms = round((time.perf_counter() - t_close) * 1000.0, 1)

    assembled_text, dup_count = assemble_gemini_transcript(
        [f["text"] for f in finals], mode=str(cfg["mode"])
    )
    first_final_ms = finals[0]["t_ms"] if finals else None
    last_final_ms = finals[-1]["t_ms"] if finals else None
    last_speech_frame_sent_ms = (
        round((speech_end_ref_ms / max(rec["audio_duration_s"] * 1000.0, 1.0)) * replay_stats.get("last_frame_sent_offset_ms", 0.0), 1)
        if replay_stats
        else None
    )
    lat_fields = _compute_latency_fields(
        speech_start_ref_ms=speech_start_ref_ms,
        speech_end_ref_ms=speech_end_ref_ms,
        first_interim_ms=first_interim_ms,
        first_final_ms=first_final_ms,
        last_final_ms=last_final_ms,
        last_speech_frame_sent_ms=last_speech_frame_sent_ms,
    )
    status = "error" if error_code else "ok"
    return {
        "id": case["id"],
        "index": rec["index"],
        "category": case.get("category"),
        "wav_path": rec["wav_path"],
        "wav_sha256": rec["wav_sha256"],
        "fingerprint": fingerprint,
        "provider": "gemini",
        "model": cfg["model"],
        "language": cfg["language"],
        "mode": cfg["mode"],
        "status": status,
        "error_code": error_code,
        "error_message": error_message,
        "abort_run": should_abort,
        "reference": str(case.get("reference") or ""),
        "transcript": assembled_text,
        "empty": status == "ok" and not bool(assembled_text.strip()),
        "timeout": timed_out,
        "provider_error": error_code is not None,
        "forced_finalization": forced_finalization,
        "final_segment_count": len(finals),
        "duplicate_final_count": dup_count,
        "interims": interims,
        "finals": finals,
        "audio_duration_s": rec["audio_duration_s"],
        "trailing_silence_s": trailing_s,
        "transmitted_audio_s": transmitted_s,
        "audio_bytes_sent": replay_stats.get("audio_bytes_sent", 0),
        "expected_stream_duration_ms": replay_stats.get("expected_stream_duration_ms"),
        "actual_stream_duration_ms": replay_stats.get("actual_stream_duration_ms"),
        "stream_drift_ms": replay_stats.get("stream_drift_ms"),
        "max_scheduling_drift_ms": replay_stats.get("max_scheduling_drift_ms"),
        "late_frames_count": replay_stats.get("late_frames_count", 0),
        "connection_setup_ms": connection_setup_ms,
        "provider_ready_ms": provider_ready_ms,
        "first_audio_sent_ms": first_audio_sent_ms,
        "speech_start_ref_ms": speech_start_ref_ms,
        "speech_end_ref_ms": speech_end_ref_ms,
        "speech_bounds_source": bounds_source,
        "first_interim_ms": first_interim_ms,
        "first_final_ms": first_final_ms,
        "last_final_ms": last_final_ms,
        "stream_close_time_ms": stream_close_time_ms,
        **lat_fields,
    }


def _stat_summary(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "p50": None, "p90": None, "p95": None, "max": None, "mean": None}
    s = sorted(values)

    def _pct(p: float) -> float:
        idx = min(len(s) - 1, max(0, math.ceil((p / 100.0) * len(s)) - 1))
        return round(s[idx], 1)

    return {
        "count": len(s),
        "p50": _pct(50.0),
        "p90": _pct(90.0),
        "p95": _pct(95.0),
        "max": round(s[-1], 1),
        "mean": round(sum(s) / len(s), 1),
    }


def _estimate_gemini_cost_usd(audio_seconds: float, word_count: int = 0) -> float:
    audio_tokens = audio_seconds * GEMINI_AUDIO_TOKENS_PER_SEC
    text_tokens = word_count * 1.4
    cost = (audio_tokens / 1_000_000.0) * GEMINI_AUDIO_INPUT_USD_PER_1M_TOKENS + (
        text_tokens / 1_000_000.0
    ) * GEMINI_TEXT_OUTPUT_USD_PER_1M_TOKENS
    return round(cost, 6)


def summarize_result_payload(
    cases: list[dict[str, Any]],
    payload: dict[str, Any],
    *,
    provider: str,
    model: str,
    language: str,
    mode: str,
    is_diagnostic: bool = False,
) -> dict[str, Any]:
    items_raw = payload.get("items") or []
    items_by_id = {str(it["id"]): it for it in items_raw if isinstance(it, dict) and "id" in it}
    ok_items = [it for it in items_by_id.values() if it.get("status", "ok") == "ok"]
    err_items = [it for it in items_by_id.values() if it.get("status") == "error"]

    scored = [
        score_utterance(c, str(items_by_id[c["id"]].get("transcript", "")))
        for c in cases
        if c["id"] in items_by_id and items_by_id[c["id"]].get("status", "ok") == "ok"
    ]
    scores = aggregate_scores(scored)

    interim_vals: list[float] = []
    first_final_vals: list[float] = []
    complete_final_vals: list[float] = []
    conn_vals: list[float] = []
    for it in ok_items:
        if it.get("connection_setup_ms") is not None:
            conn_vals.append(float(it["connection_setup_ms"]))
        if it.get("first_interim_from_speech_start_ms") is not None:
            interim_vals.append(float(it["first_interim_from_speech_start_ms"]))
        elif it.get("first_interim_ms") is not None:
            interim_vals.append(float(it["first_interim_ms"]))
        se = float(it.get("speech_end_ref_ms") or 0.0)
        finals = it.get("finals") or []
        if it.get("speech_end_to_first_final_ms") is not None:
            first_final_vals.append(float(it["speech_end_to_first_final_ms"]))
        elif finals:
            first_final_vals.append(round(float(finals[0]["t_ms"]) - se, 1))
        if it.get("speech_end_to_complete_transcript_ms") is not None:
            complete_final_vals.append(float(it["speech_end_to_complete_transcript_ms"]))
        elif it.get("speech_end_to_final_ms") is not None:
            complete_final_vals.append(float(it["speech_end_to_final_ms"]))

    transmitted_s = round(sum(float(it.get("transmitted_audio_s") or 0.0) for it in items_by_id.values()), 2)
    multi_seg = sum(1 for it in ok_items if len(it.get("finals") or []) > 1)
    frag_rate = round(multi_seg / len(ok_items), 4) if ok_items else None
    empty_count = sum(1 for it in ok_items if not str(it.get("transcript", "")).strip())
    dup_total = sum(int(it.get("duplicate_final_count") or 0) for it in ok_items)

    est_cost_usd: float | None = None
    if provider == "gemini":
        words = sum(len(str(it.get("transcript", "")).split()) for it in ok_items)
        est_cost_usd = _estimate_gemini_cost_usd(transmitted_s, words)
    elif provider == "deepgram":
        rate = 0.0092 if language == "multi" else 0.0077
        est_cost_usd = round((transmitted_s / 60.0) * rate, 5)

    return {
        "config_id": payload.get("config_id"),
        "provider": provider,
        "model": model,
        "language": language,
        "mode": mode,
        "is_diagnostic": is_diagnostic,
        "attempted_requests": len(items_by_id),
        "successful_requests": len(ok_items),
        "failed_requests": len(err_items),
        "empty_transcript_count": empty_count,
        "duplicate_final_count": dup_total,
        "fragmentation_rate": frag_rate,
        "transmitted_audio_s": transmitted_s,
        "estimated_cost_usd": est_cost_usd,
        "scores": scores,
        "latency": {
            "connection_setup_ms": _stat_summary(conn_vals),
            "interim_ms": _stat_summary(interim_vals),
            "first_final_ms": _stat_summary(first_final_vals),
            "complete_final_ms": _stat_summary(complete_final_vals),
        },
        "items_by_id": items_by_id,
    }


def _fmt_pct(val: float | None) -> str:
    return "n/a" if val is None else f"{val * 100:.1f}%"


def _fmt_num(val: float | int | None) -> str:
    return "n/a" if val is None else str(val)


def build_integrity_audit_markdown(cases: list[dict[str, Any]], dg_results_dir: Path, dg_reports_dir: Path) -> str:
    """Audit existing Deepgram A–D artifacts and explain every discrepancy empirically."""
    raw_by_cfg: dict[str, dict[str, Any]] = {}
    for cid in _DEEPGRAM_CONFIG_IDS:
        p = dg_results_dir / f"{cid}.json"
        if p.exists():
            raw_by_cfg[cid] = json.loads(p.read_text(encoding="utf-8"))

    # Transcript equality & fingerprint distinctness
    eq_lines: list[str] = []
    for a, b in (("A_baseline", "B_business_keyterms"), ("A_baseline", "C_general_en"), ("A_baseline", "D_multilingual")):
        if a in raw_by_cfg and b in raw_by_cfg:
            ta = {it["id"]: it["transcript"] for it in raw_by_cfg[a].get("items") or []}
            tb = {it["id"]: it["transcript"] for it in raw_by_cfg[b].get("items") or []}
            fa = {it["id"]: it["fingerprint"] for it in raw_by_cfg[a].get("items") or []}
            fb = {it["id"]: it["fingerprint"] for it in raw_by_cfg[b].get("items") or []}
            tx_diffs = sum(1 for k in ta if ta.get(k) != tb.get(k))
            fp_same = sum(1 for k in fa if fa.get(k) == fb.get(k))
            eq_lines.append(f"| `{a}` vs `{b}` | {tx_diffs}/20 differing transcripts | {fp_same}/20 identical fingerprints |")

    # URL verification
    url_lines: list[str] = []
    for cfg in build_stt_config_matrix(include_diagnostic=False):
        url_lines.append(f"- **`{cfg['id']}`**: `{build_deepgram_listen_url(cfg)}`")

    # Endpointing first vs last final
    first_deltas: list[float] = []
    last_deltas: list[float] = []
    multi_seg = 0
    for d in raw_by_cfg.values():
        for it in d.get("items") or []:
            se = float(it.get("speech_end_ref_ms") or 0.0)
            finals = it.get("finals") or []
            if finals:
                first_deltas.append(float(finals[0]["t_ms"]) - se)
                last_deltas.append(float(finals[-1]["t_ms"]) - se)
            if len(finals) > 1:
                multi_seg += 1
    import statistics

    first_med = round(statistics.median(first_deltas), 1) if first_deltas else None
    last_med = round(statistics.median(last_deltas), 1) if last_deltas else None

    # Re-scored comparison (old vs corrected)
    rescore_lines: list[str] = []
    for cid in _DEEPGRAM_CONFIG_IDS:
        if cid not in raw_by_cfg:
            continue
        s = summarize_result_payload(
            cases, raw_by_cfg[cid],
            provider="deepgram",
            model=str(raw_by_cfg[cid].get("model", "nova-3")),
            language=str(raw_by_cfg[cid].get("language", "")),
            mode="streaming",
        )["scores"]
        rescore_lines.append(
            f"| `{cid}` | {_fmt_num(s.get('mean_norm_wer'))} | {_fmt_num(s.get('corpus_norm_wer'))} | "
            f"{_fmt_num(s.get('mean_cer'))} | {_fmt_num(s.get('corpus_cer'))} | "
            f"{_fmt_pct(s.get('time_accuracy'))} | {_fmt_pct(s.get('direct_name_accuracy'))} | "
            f"{_fmt_pct(s.get('spelled_letter_accuracy'))} | {_fmt_pct(s.get('spelled_name_exact_accuracy'))} | "
            f"{_fmt_pct(s.get('name_recovery_accuracy'))} |"
        )

    return "\n".join(
        [
            "# Milestone 7.4.1.1 — Benchmark Integrity Audit",
            "",
            "Offline forensic audit of the existing Deepgram Nova-3 human-mic benchmark artifacts under `backend/.artifacts/mic_eval/`. Original files were preserved untouched.",
            "",
            "## A. Identical Transcripts Across A_baseline, B_business_keyterms, and C_general_en",
            "",
            "- **Verdict:** **Not a caching, resume, or result-reuse bug.** Each configuration made 20 independent WebSocket requests with distinct SHA-256 fingerprints, distinct connection latencies, and distinct transcript timestamps.",
            "- **Why A, B, and C matched:** Deepgram `nova-3` produced identical text for `en-IN` and `en` on these 20 utterances. Config B injected 18 generic dental/real-estate keyterms (`Bright Smile Dental`, `root canal`, `cavity`, `BHK`, `lakh`, etc.) that A already transcribed accurately, while excluding evaluation-only personal names (`Tufail`, `Ahmed`, `Ashish`, `Guwahati`, `Assam`).",
            "- **Provider acknowledgment limitation:** Deepgram `/v1/listen` result frames do not echo back `language` or `keyterm` parameters, so verification confirms what the client *sent* in the WebSocket query string (and that D `language=multi` differed on 13/20 utterances).",
            "",
            "| Pair | Transcript Diffs | Fingerprint Collisions |",
            "| --- | --- | --- |",
            *eq_lines,
            "",
            "### Verified Outbound WebSocket URLs",
            "",
            *url_lines,
            "",
            "## B. Time Accuracy Previously Reported as 0%",
            "",
            "- **Root cause:** `normalize_time_expr()` kept colons (`4:30`, `2:15pm`), whereas `hyp_compact` stripped spaces and colons (`0430`, `215`). Leading zero `04:30` vs `4:30` also failed exact token matching in both WER (`q_13`: `missing=4, incorrect=04`) and time accuracy.",
            "- **Fix applied in `eval_stt_accuracy.py`:** Semantic `(hour_12, minute, meridiem)` parsing covering spoken words (`four thirty`, `two fifteen in the afternoon`), numeric `12h`/`24h` (`4:30`, `04:30`, `16:30`), AM/PM/morning/afternoon/evening, and punctuation boundaries (`two fifteen. In the afternoon.`). Explicitly different AM/PM times never match, and unspecified meridiem preserves ambiguity when expected time specifies AM/PM.",
            "",
            "## C. Spelled-Name Evaluation Bug (`q_08`)",
            "",
            "- **Root cause:** `q_08` (`\"His name is spelled A S H I S H.\"`) was transcribed as `\"His name is spelled a s h I s h.\"` (0.0 WER, 6/6 exact letters), yet `exact_name_ok` checked `\\bashish\\b` against raw text and marked it failed.",
            "- **Fix applied:** Added separate metrics for `direct_name_accuracy`, `spelled_letter_accuracy`, `spelled_name_exact_accuracy`, and `name_recovery_accuracy` (zero hardcoded name replacements).",
            "",
            "## D. Endpointing Discrepancy (`878.0 ms` vs `1133.5 ms`)",
            "",
            f"- **Root cause:** `replay_endpointing_events()` reported `first_final_ms - speech_end_ms` (median **`{first_med} ms`** across 80 rows), while `utterance_comparison.csv` and `comparison_report.md` reported `last_final_ms - speech_end_ms` (median **`{last_med} ms`** across 80 rows; {multi_seg}/80 utterances have multiple final segments = 23.8%).",
            "- **Why fragmentation & commit were identical across all VAD settings:**",
            "  - `commit_at_ms = max(vad_at_ms + commit_delay_ms, last_final_ms)`. Because median `last_final_ms - speech_end_ms` (`1133.5 ms`) exceeds every simulated VAD + TurnSense wait (`350–800 ms`), the `max()` is dominated by `last_final_ms`.",
            "  - `fragmented_utterance_rate` counted multi-segment finals arriving after `vad_at_ms`, and all 19/80 multi-segment streams had a later final after 600 ms.",
            "  - The existing simulation does **not** run Silero VAD on raw PCM or model interrupted/resumed speech. Confirmation safety is labeled `simulated_from_captured_events`, **not** verified production booking safety.",
            "- **Fix applied:** `replay_endpointing_events()` now reports both `median_speech_end_to_first_final_ms` and `median_speech_end_to_last_final_ms`.",
            "",
            "## E. Re-Scored Deepgram Results (Offline — Preserving Original Artifacts)",
            "",
            "| Config | Mean Norm WER | Corpus Norm WER | Mean CER | Corpus CER | Time Acc | Direct Name | Spelled Letters | Spelled Exact | Name Recovery |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            *rescore_lines,
            "",
        ]
    ) + "\n"


def generate_gemini_reports(
    cases: list[dict[str, Any]],
    *,
    dg_results_dir: Path,
    dg_reports_dir: Path,
    gemini_results_dir: Path,
    reports_dir: Path,
    include_diagnostic: bool = False,
) -> dict[str, Path]:
    """Generate all 6 required Milestone 7.4.1.1 reports under ``reports_dir``."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    summaries: list[dict[str, Any]] = []

    for cid in _DEEPGRAM_CONFIG_IDS:
        p = dg_results_dir / f"{cid}.json"
        if not p.exists():
            continue
        payload = json.loads(p.read_text(encoding="utf-8"))
        summaries.append(
            summarize_result_payload(
                cases,
                payload,
                provider="deepgram",
                model=str(payload.get("model", "nova-3")),
                language=str(payload.get("language", "")),
                mode="streaming",
                is_diagnostic=False,
            )
        )

    gemini_cfgs = build_gemini_config_matrix(include_diagnostic=include_diagnostic)
    for cfg in gemini_cfgs:
        p = gemini_results_dir / f"{cfg['id']}.json"
        if not p.exists():
            continue
        payload = json.loads(p.read_text(encoding="utf-8"))
        summaries.append(
            summarize_result_payload(
                cases,
                payload,
                provider="gemini",
                model=cfg["model"],
                language=cfg["language"],
                mode=cfg["mode"],
                is_diagnostic=bool(cfg["is_diagnostic"]),
            )
        )

    # 1. benchmark_integrity_audit.md
    audit_path = reports_dir / "benchmark_integrity_audit.md"
    audit_path.write_text(
        build_integrity_audit_markdown(cases, dg_results_dir, dg_reports_dir), encoding="utf-8"
    )

    # 2. gemini_comparison_summary.json
    summary_path = reports_dir / "gemini_comparison_summary.json"
    summary_json = {
        "manifest_cases": len(cases),
        "small_sample_note": f"n={len(cases)} utterances; do not claim statistical significance.",
        "configs": [
            {k: v for k, v in s.items() if k != "items_by_id"} for s in summaries
        ],
    }
    _atomic_write_json(summary_path, summary_json)

    # 3. gemini_comparison_report.md
    report_lines = [
        "# Milestone 7.4.1.1 — Gemini Transcribe Live vs Deepgram Nova-3 Comparison Report",
        "",
        f"> **Small-sample note:** `n={len(cases)}` human microphone utterances (94.64 s raw audio, 1200 ms trailing silence). Do **not** claim statistical significance.",
        "",
        "| Provider | Config | Model | Language | Mode | Ok | Mean Norm WER | Corpus WER | CER | Direct Name | Spelled Exact | Name Recovery | Entity | Time | Negation | Med Interim (ms) | Med Complete Final (ms) | P95 Complete Final (ms) | Frag Rate | Empty Rate | Est Cost (USD) |",
        "| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in summaries:
        sc = s["scores"]
        lat = s["latency"]
        empty_rate = sc.get("empty_rate")
        cost_s = f"${s['estimated_cost_usd']:.5f}" if s["estimated_cost_usd"] is not None else "n/a"
        diag_tag = " *(eval-only)*" if s["is_diagnostic"] else ""
        report_lines.append(
            f"| {s['provider']} | {s['config_id']}{diag_tag} | {s['model']} | {s['language']} | {s['mode']} | "
            f"{s['successful_requests']}/{s['attempted_requests']} | "
            f"{_fmt_num(sc.get('mean_norm_wer'))} | {_fmt_num(sc.get('corpus_norm_wer'))} | {_fmt_num(sc.get('mean_cer'))} | "
            f"{_fmt_pct(sc.get('direct_name_accuracy'))} | {_fmt_pct(sc.get('spelled_name_exact_accuracy'))} | "
            f"{_fmt_pct(sc.get('name_recovery_accuracy'))} | {_fmt_pct(sc.get('domain_entity_accuracy'))} | "
            f"{_fmt_pct(sc.get('time_accuracy'))} | {_fmt_pct(sc.get('negation_preservation'))} | "
            f"{_fmt_num(lat['interim_ms']['p50'])} | {_fmt_num(lat['complete_final_ms']['p50'])} | "
            f"{_fmt_num(lat['complete_final_ms']['p95'])} | {_fmt_pct(s['fragmentation_rate'])} | "
            f"{_fmt_pct(empty_rate)} | {cost_s} |"
        )

    gemini_present = any(s["provider"] == "gemini" and s["successful_requests"] > 0 for s in summaries)
    if not gemini_present:
        report_lines.extend(
            [
                "",
                "> **Gemini live results not yet collected.** Run the manual `--live` command to populate `F_gemini_verbatim`, `G_gemini_smart`, and `H_gemini_business_vocabulary`, then regenerate reports.",
            ]
        )

    # Side-by-side transcripts per utterance
    report_lines.extend(["", "## Side-by-Side Transcripts", ""])
    cols = [s["config_id"] for s in summaries]
    report_lines.append("| ID | Reference | " + " | ".join(cols) + " |")
    report_lines.append("| --- | --- | " + " | ".join("---" for _ in cols) + " |")
    for c in cases:
        cid = str(c["id"])
        vals = [str((s["items_by_id"].get(cid) or {}).get("transcript") or "—").replace("|", "\\|") for s in summaries]
        report_lines.append(f"| {cid} | {str(c.get('reference') or '').replace('|', '\\|')} | " + " | ".join(vals) + " |")

    # Recommendations section (honest, no fabricated Gemini conclusions)
    report_lines.extend(
        [
            "",
            "## Recommendations",
            "",
        ]
    )
    if not gemini_present:
        report_lines.extend(
            [
                "- **Best accuracy configuration:** Pending live Gemini F–H results (Deepgram best so far: `A_baseline`/`B_business_keyterms`/`C_general_en` tied at 14.70% mean norm WER / 13.97% corpus WER).",
                "- **Best latency configuration:** Pending live Gemini F–H results (Deepgram best median complete final: `D_multilingual` at 1077.0 ms, `C_general_en` at 1137.5 ms, `A_baseline` at 1152.5 ms).",
                "- **Best overall voice-agent configuration:** Pending live Gemini F–H results.",
                "- **Best free-tier configuration:** Pending live Gemini F–H results (verify active project billing tier in Google AI Studio).",
                "- **Replace Deepgram? / Fallback justified?:** Do not decide until live Gemini F–H complete on the identical 20 recordings.",
                "- **Change VAD settings?:** Keep existing `VAD_STOP_SECS` and M7.3.1 continued-speech guard unchanged until live Gemini event timings are captured.",
            ]
        )
    else:
        non_diag = [s for s in summaries if not s["is_diagnostic"] and s["successful_requests"] > 0]
        best_acc = min(non_diag, key=lambda s: s["scores"].get("mean_norm_wer") if s["scores"].get("mean_norm_wer") is not None else 999.0)
        best_lat = min(non_diag, key=lambda s: s["latency"]["complete_final_ms"]["p50"] if s["latency"]["complete_final_ms"]["p50"] is not None else 999999.0)
        report_lines.extend(
            [
                f"- **Best accuracy configuration:** `{best_acc['config_id']}` (mean norm WER `{best_acc['scores'].get('mean_norm_wer')}`, corpus WER `{best_acc['scores'].get('corpus_norm_wer')}`).",
                f"- **Best latency configuration:** `{best_lat['config_id']}` (median complete final `{best_lat['latency']['complete_final_ms']['p50']} ms`).",
                "- **Best overall / free-tier / replace Deepgram?:** Compare accuracy gains vs complete-final p50/p95 latency, empty/timeout rates, and active Google AI Studio tier limits before switching production.",
                "- **Change VAD settings?:** Review `gemini_endpointing_report.md` before tuning `VAD_STOP_SECS`; preserve the M7.3.1 continued-speech confirmation guard.",
            ]
        )

    report_path = reports_dir / "gemini_comparison_report.md"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    # 4. gemini_utterance_comparison.csv
    csv_path = reports_dir / "gemini_utterance_comparison.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "provider", "config_id", "model", "language", "mode", "id", "category",
                "status", "error_code", "reference", "transcript",
                "raw_wer", "norm_wer", "cer", "empty",
                "direct_name_ok", "spelled_name_exact_ok", "name_recovery_ok",
                "time_hits", "time_total", "negation_preserved",
                "connection_setup_ms", "first_interim_ms",
                "speech_end_ref_ms", "speech_end_to_first_final_ms", "speech_end_to_complete_transcript_ms",
                "final_segment_count", "duplicate_final_count", "forced_finalization", "timeout",
            ]
        )
        for s in summaries:
            for c in cases:
                cid = str(c["id"])
                it = s["items_by_id"].get(cid)
                if it is None:
                    continue
                status = it.get("status", "ok")
                tx = str(it.get("transcript", ""))
                sc = score_utterance(c, tx) if status == "ok" else {}
                se = float(it.get("speech_end_ref_ms") or 0.0)
                finals = it.get("finals") or []
                first_f = round(float(finals[0]["t_ms"]) - se, 1) if finals else None
                comp_f = it.get("speech_end_to_complete_transcript_ms", it.get("speech_end_to_final_ms"))
                w.writerow(
                    [
                        s["provider"], s["config_id"], s["model"], s["language"], s["mode"], cid, c.get("category"),
                        status, it.get("error_code"), c.get("reference"), tx,
                        sc.get("raw_wer"), sc.get("norm_wer"), sc.get("cer"), sc.get("empty"),
                        sc.get("direct_name_ok"), sc.get("spelled_name_exact_ok"), sc.get("name_recovery_ok"),
                        sc.get("time_hits"), sc.get("time_total"), sc.get("negation_preserved"),
                        it.get("connection_setup_ms"), it.get("first_interim_ms"),
                        it.get("speech_end_ref_ms"), first_f, comp_f,
                        len(finals), it.get("duplicate_final_count"), it.get("forced_finalization"), it.get("timeout"),
                    ]
                )

    # 5. gemini_latency_breakdown.csv
    lat_csv_path = reports_dir / "gemini_latency_breakdown.csv"
    with lat_csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "provider", "config_id", "metric", "count", "p50_ms", "p90_ms", "p95_ms", "max_ms", "mean_ms",
            ]
        )
        for s in summaries:
            for metric_name, stats in s["latency"].items():
                w.writerow(
                    [
                        s["provider"], s["config_id"], metric_name, stats["count"],
                        stats["p50"], stats["p90"], stats["p95"], stats["max"], stats["mean"],
                    ]
                )

    # 6. gemini_endpointing_report.md
    case_map = {str(c["id"]): c for c in cases}
    ep_streams: list[dict[str, Any]] = []
    for s in summaries:
        if s["provider"] != "gemini":
            continue
        for cid, it in s["items_by_id"].items():
            if it.get("status", "ok") != "ok":
                continue
            ep_streams.append(
                {
                    "config_id": s["config_id"],
                    "case_id": cid,
                    "speech_end_ms": float(it.get("speech_end_ref_ms") or 0.0),
                    "events": it.get("finals") or [],
                    "expected_intent": case_map.get(cid, {}).get("expected_intent"),
                }
            )
    source_label = "simulated_from_captured_gemini_events" if ep_streams else "simulated_from_captured_deepgram_events_no_gemini_yet"
    if not ep_streams:
        for s in summaries:
            for cid, it in s["items_by_id"].items():
                if it.get("status", "ok") != "ok":
                    continue
                ep_streams.append(
                    {
                        "config_id": s["config_id"],
                        "case_id": cid,
                        "speech_end_ms": float(it.get("speech_end_ref_ms") or 0.0),
                        "events": it.get("finals") or [],
                        "expected_intent": case_map.get(cid, {}).get("expected_intent"),
                    }
                )
    ep_rows = replay_endpointing_events(ep_streams)
    ep_lines = [
        "# Milestone 7.4.1.1 — Endpointing Report (Simulated)",
        "",
        f"- Mode: **`{source_label}`** (NOT verified production Silero VAD replay or live booking safety)",
        f"- Streams analyzed: {len(ep_streams)}",
        "- Note: M7.3.1 continued-speech confirmation guard is preserved and not modified.",
        "",
        "| VAD Stop (s) | Effective STT Wait (ms) | Med Speech-End→VAD (ms) | Med First Final (ms) | Med Last Final (ms) | Med Final→Commit (ms) | Med Total→Commit (ms) | Empty Rate | Frag Rate | Sim Confirm Safety |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in ep_rows:
        ep_lines.append(
            f"| {r['vad_stop_secs']} | {r['effective_stt_wait_ms']} | "
            f"{_fmt_num(r['median_speech_end_to_vad_stop_ms'])} | "
            f"{_fmt_num(r['median_speech_end_to_first_final_ms'])} | "
            f"{_fmt_num(r['median_speech_end_to_last_final_ms'])} | "
            f"{_fmt_num(r['median_final_to_commit_ms'])} | "
            f"{_fmt_num(r['median_total_speech_end_to_commit_ms'])} | "
            f"{_fmt_pct(r['empty_transcript_rate'])} | {_fmt_pct(r['fragmented_utterance_rate'])} | "
            f"{_fmt_pct(r['confirmation_safety'])} |"
        )
    ep_path = reports_dir / "gemini_endpointing_report.md"
    ep_path.write_text("\n".join(ep_lines) + "\n", encoding="utf-8")

    return {
        "benchmark_integrity_audit": audit_path,
        "gemini_comparison_summary": summary_path,
        "gemini_comparison_report": report_path,
        "gemini_utterance_comparison": csv_path,
        "gemini_latency_breakdown": lat_csv_path,
        "gemini_endpointing_report": ep_path,
    }


async def run_live_gemini_benchmark(
    cases: list[dict[str, Any]],
    configs: list[dict[str, Any]],
    recordings: list[dict[str, Any]],
    *,
    results_dir: Path,
    reports_dir: Path,
    dg_results_dir: Path = DEFAULT_DG_RESULTS_DIR,
    dg_reports_dir: Path = DEFAULT_DG_REPORTS_DIR,
    max_audio_seconds: float = DEFAULT_MAX_AUDIO_SECONDS,
    max_requests: int = DEFAULT_MAX_REQUESTS,
    trailing_silence_ms: int = DEFAULT_TRAILING_SILENCE_MS,
    connect_timeout_s: float = DEFAULT_CONNECT_TIMEOUT_S,
    final_wait_s: float = DEFAULT_FINAL_WAIT_S,
    resume: bool = False,
    gem_key: str | None = None,
    ws_connect: Callable[..., Any] | None = None,
    frame_interval_s: float = FRAME_MS / 1000.0,
    include_diagnostic: bool = False,
) -> dict[str, Any]:
    """Execute sequential Gemini Transcribe Live 1 benchmark with budget/request caps and atomic resume."""
    if not cases or not recordings:
        raise ValueError("Cannot run live Gemini benchmark without validated recordings.")
    if gem_key is None:
        from app.config import get_settings

        settings = get_settings()
        secret = settings.gemini_api_key
        gem_key = secret.get_secret_value().strip() if secret is not None else ""
    if not gem_key:
        raise ValueError("GEMINI_API_KEY is missing in backend environment.")

    rec_by_id = {r["id"]: r for r in recordings}
    results_dir.mkdir(parents=True, exist_ok=True)

    existing_by_cfg: dict[str, dict[str, dict[str, Any]]] = {}
    planned_requests = 0
    planned_audio_s = 0.0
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
            fp = compute_gemini_fingerprint(case, rec["wav_sha256"], cfg, trailing_silence_ms)
            prev = existing_items.get(case["id"])
            if resume and prev and prev.get("status") == "ok" and prev.get("fingerprint") == fp:
                continue
            tx_s, _, _ = compute_transmitted_seconds(rec["audio_duration_s"], trailing_silence_ms)
            planned_audio_s += tx_s
            planned_requests += 1

    planned_audio_s = round(planned_audio_s, 2)
    if planned_requests > max_requests:
        raise ValueError(f"Planned requests ({planned_requests}) exceed --max-requests ({max_requests}).")
    if planned_audio_s > max_audio_seconds:
        raise ValueError(f"Planned audio ({planned_audio_s}s) exceeds --max-audio-seconds ({max_audio_seconds}s).")

    t_run_start = time.perf_counter()
    executed = 0
    skipped = 0
    failed = 0
    spent_audio_s = 0.0
    aborted_reason: str | None = None

    for cfg in configs:
        res_path = results_dir / f"{cfg['id']}.json"
        items_map = dict(existing_by_cfg[cfg["id"]])
        total_for_cfg = len(cases)
        for idx, case in enumerate(cases, start=1):
            cid = case["id"]
            rec = rec_by_id[cid]
            fp = compute_gemini_fingerprint(case, rec["wav_sha256"], cfg, trailing_silence_ms)
            prev = items_map.get(cid)
            if resume and prev and prev.get("status") == "ok" and prev.get("fingerprint") == fp:
                skipped += 1
                continue
            tx_s, _, _ = compute_transmitted_seconds(rec["audio_duration_s"], trailing_silence_ms)
            if executed >= max_requests or (spent_audio_s + tx_s) > max_audio_seconds:
                aborted_reason = "budget_exhausted"
                break

            item = await stream_gemini_utterance(
                gem_key,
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
            executed += 1
            spent_audio_s = round(spent_audio_s + item["transmitted_audio_s"], 2)
            if item["status"] == "error":
                failed += 1

            ordered_items = [items_map[c["id"]] for c in cases if c["id"] in items_map]
            payload = {
                "config_id": cfg["id"],
                "provider": "gemini",
                "model": cfg["model"],
                "language": cfg["language"],
                "mode": cfg["mode"],
                "vocab_status": cfg["vocab_status"],
                "custom_vocabulary": cfg.get("custom_vocabulary") or [],
                "is_diagnostic": cfg["is_diagnostic"],
                "trailing_silence_ms": trailing_silence_ms,
                "attempted_requests": len(ordered_items),
                "successful_requests": sum(1 for it in ordered_items if it.get("status") == "ok"),
                "failed_requests": sum(1 for it in ordered_items if it.get("status") == "error"),
                "transcripts": {it["id"]: it["transcript"] for it in ordered_items if it.get("status") == "ok"},
                "items": ordered_items,
            }
            _atomic_write_json(res_path, payload)

            elapsed_s = round(time.perf_counter() - t_run_start, 1)
            remaining = max(0, planned_requests - executed)
            print(
                f"[{cfg['id']}] {idx:02d}/{total_for_cfg:02d} completed "
                f"(status={item['status']}, elapsed={elapsed_s}s, remaining={remaining})",
                flush=True,
            )
            if item.get("abort_run"):
                aborted_reason = str(item.get("error_code") or "fatal_provider_error")
                break
        if aborted_reason is not None:
            break

    report_paths = generate_gemini_reports(
        cases,
        dg_results_dir=dg_results_dir,
        dg_reports_dir=dg_reports_dir,
        gemini_results_dir=results_dir,
        reports_dir=reports_dir,
        include_diagnostic=include_diagnostic or any(c.get("is_diagnostic") for c in configs),
    )
    return {
        "executed_requests": executed,
        "skipped_requests": skipped,
        "failed_requests": failed,
        "spent_audio_seconds": spent_audio_s,
        "aborted_reason": aborted_reason,
        "reports": {k: str(v) for k, v in report_paths.items()},
    }


def _select_gemini_configs(all_configs: list[dict[str, Any]], requested: list[str] | None) -> list[dict[str, Any]]:
    if not requested:
        return [c for c in all_configs if not c["is_diagnostic"]]
    by_id = {c["id"]: c for c in all_configs}
    unknown = [cid for cid in requested if cid not in by_id]
    if unknown:
        raise ValueError(f"Unknown Gemini config id(s): {', '.join(unknown)}. Valid: {', '.join(by_id)}")
    return [by_id[cid] for cid in requested]


def main() -> None:
    parser = argparse.ArgumentParser(description="Milestone 7.4.1.1 Gemini Transcribe Live vs Deepgram Nova-3 Benchmark.")
    parser.add_argument("--manifest", type=Path, default=QUICK_20_MANIFEST)
    parser.add_argument("--wav-dir", type=Path, default=Path(__file__).resolve().parents[1] / ".artifacts" / "mic_eval" / "wav")
    parser.add_argument("--deepgram-results-dir", type=Path, default=DEFAULT_DG_RESULTS_DIR)
    parser.add_argument("--deepgram-reports-dir", type=Path, default=DEFAULT_DG_REPORTS_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_GEMINI_RESULTS_DIR)
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_GEMINI_DIR)
    parser.add_argument("--validate", action="store_true", help="Validate WAV recordings and Gemini configs offline.")
    parser.add_argument("--dry-run", action="store_true", help="Print request/duration/cost plan without network calls.")
    parser.add_argument("--reports-only", action="store_true", help="Regenerate all 6 reports offline from saved JSONs.")
    parser.add_argument("--live", action="store_true", help="Explicitly execute live Gemini WebSocket streaming.")
    parser.add_argument("--resume", action="store_true", help="Skip completed matching recordings via SHA-256 fingerprint.")
    parser.add_argument("--configs", nargs="+", default=None, help="Config IDs (e.g. F_gemini_verbatim G_gemini_smart H_gemini_business_vocabulary).")
    parser.add_argument("--include-diagnostic", action="store_true", help="Include eval-only I_gemini_known_names_diagnostic.")
    parser.add_argument("--max-audio-seconds", type=float, default=DEFAULT_MAX_AUDIO_SECONDS)
    parser.add_argument("--max-requests", type=int, default=DEFAULT_MAX_REQUESTS)
    parser.add_argument("--trailing-silence-ms", type=int, default=DEFAULT_TRAILING_SILENCE_MS)
    parser.add_argument("--connect-timeout-seconds", type=float, default=DEFAULT_CONNECT_TIMEOUT_S)
    parser.add_argument("--final-wait-seconds", type=float, default=DEFAULT_FINAL_WAIT_S)
    parser.add_argument("--persistent-session", action="store_true", help="Write results under persistent/ subdirectory (separate from isolated runs).")
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    cases = manifest.get("cases", [])
    include_diag = args.include_diagnostic or bool(args.configs and "I_gemini_known_names_diagnostic" in args.configs)
    all_configs = build_gemini_config_matrix(include_diagnostic=include_diag)
    try:
        configs = _select_gemini_configs(all_configs, args.configs)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    results_dir = args.results_dir / "persistent" if args.persistent_session else args.results_dir
    reports_dir = args.reports_dir / "persistent" if args.persistent_session else args.reports_dir

    if args.validate:
        recordings, errors = validate_wav_recordings(cases, args.wav_dir)
        print(
            json.dumps(
                {
                    "mode": "validate",
                    "valid_recordings": len(recordings),
                    "expected_cases": len(cases),
                    "total_raw_audio_seconds": round(sum(r["audio_duration_s"] for r in recordings), 2),
                    "configs_validated": [c["id"] for c in configs],
                    "errors": errors,
                },
                indent=2,
            )
        )
        if errors:
            raise SystemExit(1)
        return

    if args.reports_only:
        paths = generate_gemini_reports(
            cases,
            dg_results_dir=args.deepgram_results_dir,
            dg_reports_dir=args.deepgram_reports_dir,
            gemini_results_dir=results_dir,
            reports_dir=reports_dir,
            include_diagnostic=include_diag,
        )
        print(json.dumps({"mode": "reports_only", "reports": {k: str(v) for k, v in paths.items()}}, indent=2))
        return

    recordings, errors = validate_wav_recordings(cases, args.wav_dir)
    if errors and (args.live or args.dry_run):
        print(json.dumps({"mode": "validation_failed", "errors": errors}, indent=2))
        raise SystemExit(1)

    single_pass_raw_s = round(sum(r["audio_duration_s"] for r in recordings), 2)
    single_pass_tx_s = round(
        sum(compute_transmitted_seconds(r["audio_duration_s"], args.trailing_silence_ms)[0] for r in recordings), 2
    )
    total_reqs = len(cases) * len(configs)
    total_tx_s = round(single_pass_tx_s * len(configs), 2)
    est_paid_usd = _estimate_gemini_cost_usd(total_tx_s, word_count=total_reqs * 7)

    if args.live:
        if args.dry_run:
            raise SystemExit("Do not combine --live and --dry-run.")
        try:
            outcome = asyncio.run(
                run_live_gemini_benchmark(
                    cases,
                    configs,
                    recordings,
                    results_dir=results_dir,
                    reports_dir=reports_dir,
                    dg_results_dir=args.deepgram_results_dir,
                    dg_reports_dir=args.deepgram_reports_dir,
                    max_audio_seconds=args.max_audio_seconds,
                    max_requests=args.max_requests,
                    trailing_silence_ms=args.trailing_silence_ms,
                    connect_timeout_s=args.connect_timeout_seconds,
                    final_wait_s=args.final_wait_seconds,
                    resume=args.resume,
                    include_diagnostic=include_diag,
                )
            )
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        print(json.dumps({"mode": "live_complete", **outcome}, indent=2))
        if outcome["failed_requests"] > 0 or outcome["aborted_reason"] is not None:
            raise SystemExit(1)
        return

    print(
        json.dumps(
            {
                "mode": "dry_run",
                "manifest": str(args.manifest),
                "total_cases": len(cases),
                "configs": [
                    {
                        "id": c["id"],
                        "model": c["model"],
                        "language": c["language"],
                        "mode": c["mode"],
                        "vocab_status": c["vocab_status"],
                        "custom_vocabulary_count": len(c["custom_vocabulary"]),
                        "is_diagnostic": c["is_diagnostic"],
                    }
                    for c in configs
                ],
                "single_pass_raw_audio_s": single_pass_raw_s,
                "single_pass_transmitted_s": single_pass_tx_s,
                "total_requests": total_reqs,
                "total_transmitted_s": total_tx_s,
                "max_audio_seconds": args.max_audio_seconds,
                "max_requests": args.max_requests,
                "within_limits": total_reqs <= args.max_requests and total_tx_s <= args.max_audio_seconds,
                "estimated_paid_tier_usd": est_paid_usd,
                "free_tier_note": "Verify active project tier in Google AI Studio before running --live (previously reported: 50,000 TPM).",
                "results_dir": str(results_dir),
                "reports_dir": str(reports_dir),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
