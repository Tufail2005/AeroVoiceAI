"""Reproducible comparative STT benchmark: Deepgram Nova-3 (en-IN) vs Gemini Transcribe Live 1 (en-IN).

Uses identical 16 kHz mono PCM16 audio streamed at real-time cadence (100 ms chunks).
Clearly separates synthetic TTS fixtures from optional user-recorded microphone tests.

Usage (from backend/):
    uv run python scripts/compare_stt.py
    uv run python scripts/compare_stt.py --wav path/to/sample.wav --ref "expected text"
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import re
import sys
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import websockets

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings

SAMPLE_RATE = 16000
CHUNK_MS = 100
CHUNK_BYTES = int(SAMPLE_RATE * 2 * CHUNK_MS / 1000)  # 3200 bytes
TRAILING_SILENCE_CHUNKS = 18  # 1.8 s

_TOKEN_RE = re.compile(r"[a-z0-9]+")


@dataclass(slots=True)
class EvalCase:
    case_id: str
    reference: str
    category: str
    expected_entities: tuple[str, ...] = ()
    expected_intent: str | None = None
    source: str = "synthetic"


DEFAULT_SYNTHETIC_CASES: tuple[EvalCase, ...] = (
    EvalCase(
        case_id="name_and_booking",
        reference="Yes, my name is Tufail. Book an appointment for tomorrow at 3 PM.",
        category="name_date_time",
        expected_entities=("tufail", "tomorrow", "3"),
        expected_intent="book",
    ),
    EvalCase(
        case_id="currency_and_property",
        reference="Show me a 2 BHK apartment in Guwahati under 75 lakh rupees.",
        category="number_currency_location",
        expected_entities=("2", "bhk", "guwahati", "75", "lakh"),
        expected_intent="search",
    ),
    EvalCase(
        case_id="short_affirmative",
        reference="Yes.",
        category="short_answer",
        expected_entities=("yes",),
        expected_intent="confirm",
    ),
    EvalCase(
        case_id="name_spelling",
        reference="No, that is incorrect. My name is T U F A I L.",
        category="name_correction",
        expected_entities=("t", "u", "f", "a", "i", "l"),
        expected_intent="correct",
    ),
    EvalCase(
        case_id="backchannel",
        reference="Hmm, okay.",
        category="backchannel",
        expected_entities=("okay",),
        expected_intent="backchannel",
    ),
)


def normalize_words(text: str) -> list[str]:
    return _TOKEN_RE.findall((text or "").lower())


def compute_wer(reference: str, hypothesis: str) -> float:
    ref = normalize_words(reference)
    hyp = normalize_words(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    dp = [[0] * (len(hyp) + 1) for _ in range(len(ref) + 1)]
    for i in range(len(ref) + 1):
        dp[i][0] = i
    for j in range(len(hyp) + 1):
        dp[0][j] = j
    for i in range(1, len(ref) + 1):
        for j in range(1, len(hyp) + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return round(dp[len(ref)][len(hyp)] / len(ref), 3)


def check_entities(expected: tuple[str, ...], hypothesis: str) -> tuple[int, int]:
    hyp_text = (hypothesis or "").lower()
    hyp_words = set(normalize_words(hypothesis))
    matched = 0
    for ent in expected:
        e = ent.lower()
        if e in hyp_words or (len(e) >= 3 and e in hyp_text):
            matched += 1
    return matched, len(expected)


def read_wav_pcm16_16k(path: Path) -> bytes:
    with wave.open(str(path), "rb") as wf:
        if wf.getnchannels() != 1 or wf.getsampwidth() != 2 or wf.getframerate() != SAMPLE_RATE:
            raise ValueError(f"{path} must be mono PCM16 at {SAMPLE_RATE} Hz.")
        return wf.readframes(wf.getnframes())


async def synthesize_pcm16(dg_key: str, text: str, voice: str = "aura-2-vesta-en") -> bytes:
    url = (
        f"https://api.deepgram.com/v1/speak"
        f"?model={voice}&encoding=linear16&sample_rate={SAMPLE_RATE}&container=none"
    )
    async with httpx.AsyncClient(timeout=20.0) as client:
        resp = await client.post(
            url,
            headers={"Authorization": f"Token {dg_key}", "Content-Type": "application/json"},
            json={"text": text},
        )
        resp.raise_for_status()
        return resp.content


async def run_deepgram_stream(
    dg_key: str,
    pcm: bytes,
    *,
    model: str = "nova-3",
    language: str = "en-IN",
) -> dict[str, Any]:
    url = (
        f"wss://api.deepgram.com/v1/listen"
        f"?model={model}&language={language}&encoding=linear16"
        f"&sample_rate={SAMPLE_RATE}&channels=1&interim_results=true"
        f"&punctuate=true&smart_format=true&endpointing=300&utterance_end_ms=1000"
    )
    headers = {"Authorization": f"Token {dg_key}"}
    chunks = [pcm[i : i + CHUNK_BYTES] for i in range(0, len(pcm), CHUNK_BYTES)] + [
        b"\x00" * CHUNK_BYTES
    ] * TRAILING_SILENCE_CHUNKS

    t0 = time.perf_counter()
    first_interim_ms: float | None = None
    first_final_ms: float | None = None
    finals: list[str] = []
    seen_finals: set[str] = set()
    dup_count = 0

    async with websockets.connect(url, additional_headers=headers, open_timeout=10, close_timeout=5) as ws:
        async def sender() -> None:
            for c in chunks:
                await ws.send(c)
                await asyncio.sleep(CHUNK_MS / 1000.0)
            await ws.send(json.dumps({"type": "Finalize"}))
            await asyncio.sleep(0.5)
            await ws.send(json.dumps({"type": "CloseStream"}))

        async def receiver() -> None:
            nonlocal first_interim_ms, first_final_ms, dup_count
            try:
                async for raw in ws:
                    if not isinstance(raw, str):
                        continue
                    msg = json.loads(raw)
                    if msg.get("type") != "Results":
                        continue
                    alts = msg.get("channel", {}).get("alternatives", [])
                    text = (alts[0].get("transcript", "") if alts else "").strip()
                    if not text:
                        continue
                    elapsed = round((time.perf_counter() - t0) * 1000.0, 1)
                    if msg.get("is_final"):
                        if first_final_ms is None:
                            first_final_ms = elapsed
                        if text.lower() in seen_finals:
                            dup_count += 1
                        seen_finals.add(text.lower())
                        finals.append(text)
                    elif first_interim_ms is None:
                        first_interim_ms = elapsed
            except websockets.ConnectionClosed:
                pass

        await asyncio.gather(sender(), receiver())

    return {
        "provider": "deepgram",
        "model": model,
        "language": language,
        "transcript": " ".join(finals).strip(),
        "final_segments": len(finals),
        "duplicate_finals": dup_count,
        "first_interim_ms": first_interim_ms,
        "first_final_ms": first_final_ms,
    }


async def run_gemini_stream(
    gem_key: str,
    pcm: bytes,
    *,
    model: str = "gemini-transcribe-live-1",
    language: str = "en-IN",
    mode: str = "VERBATIM",
) -> dict[str, Any]:
    url = (
        "wss://generativelanguage.googleapis.com/ws/"
        "google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
    )
    headers = {"x-goog-api-key": gem_key}
    chunks = [pcm[i : i + CHUNK_BYTES] for i in range(0, len(pcm), CHUNK_BYTES)] + [
        b"\x00" * CHUNK_BYTES
    ] * TRAILING_SILENCE_CHUNKS

    t0 = time.perf_counter()
    first_interim_ms: float | None = None
    first_final_ms: float | None = None
    finals: list[str] = []
    seen_finals: set[str] = set()
    dup_count = 0
    done = asyncio.Event()

    async with websockets.connect(url, additional_headers=headers, open_timeout=10, close_timeout=5) as ws:
        setup = {
            "setup": {
                "model": f"models/{model}",
                "generationConfig": {"responseModalities": ["TEXT"]},
                "inputAudioTranscription": {"mode": mode, "languageCodes": [language]},
            }
        }
        await ws.send(json.dumps(setup))
        await asyncio.wait_for(ws.recv(), timeout=10.0)
        t0 = time.perf_counter()

        async def sender() -> None:
            for c in chunks:
                if done.is_set():
                    break
                payload = {
                    "realtimeInput": {
                        "audio": {
                            "data": base64.b64encode(c).decode("ascii"),
                            "mimeType": f"audio/pcm;rate={SAMPLE_RATE}",
                        }
                    }
                }
                await ws.send(json.dumps(payload))
                await asyncio.sleep(CHUNK_MS / 1000.0)
            await asyncio.sleep(1.0)
            done.set()

        async def receiver() -> None:
            nonlocal first_interim_ms, first_final_ms, dup_count
            try:
                while not done.is_set():
                    try:
                        raw = await asyncio.wait_for(ws.recv(), timeout=0.5)
                    except asyncio.TimeoutError:
                        continue
                    msg = json.loads(raw) if isinstance(raw, (str, bytes)) else {}
                    sc = msg.get("serverContent")
                    if not isinstance(sc, dict):
                        continue
                    elapsed = round((time.perf_counter() - t0) * 1000.0, 1)
                    interim = sc.get("interimInputTranscription")
                    if isinstance(interim, dict) and str(interim.get("text") or "").strip():
                        if first_interim_ms is None:
                            first_interim_ms = elapsed
                    final = sc.get("inputTranscription")
                    if isinstance(final, dict):
                        text = str(final.get("text") or "").strip()
                        if text:
                            if first_final_ms is None:
                                first_final_ms = elapsed
                            if text.lower() in seen_finals:
                                dup_count += 1
                            seen_finals.add(text.lower())
                            finals.append(text)
            except websockets.ConnectionClosed:
                pass

        await asyncio.gather(sender(), receiver())

    return {
        "provider": "gemini",
        "model": model,
        "language": language,
        "transcript": " ".join(finals).strip(),
        "final_segments": len(finals),
        "duplicate_finals": dup_count,
        "first_interim_ms": first_interim_ms,
        "first_final_ms": first_final_ms,
    }


async def run_benchmark(wav_path: Path | None, reference: str | None) -> list[dict[str, Any]]:
    settings = get_settings()
    dg_key = settings.deepgram_api_key.get_secret_value().strip()  # type: ignore[union-attr]
    gem_key = settings.gemini_api_key.get_secret_value().strip()  # type: ignore[union-attr]

    results: list[dict[str, Any]] = []
    if wav_path is not None:
        cases = (
            EvalCase(
                case_id=wav_path.stem,
                reference=reference or "",
                category="user_wav",
                source="human_or_external_wav",
            ),
        )
        audio_map = {cases[0].case_id: read_wav_pcm16_16k(wav_path)}
    else:
        cases = DEFAULT_SYNTHETIC_CASES
        audio_map = {}
        for case in cases:
            audio_map[case.case_id] = await synthesize_pcm16(dg_key, case.reference)

    for case in cases:
        pcm = audio_map[case.case_id]
        dg = await run_deepgram_stream(dg_key, pcm, model=settings.deepgram_stt_model, language=settings.deepgram_language)
        gm = await run_gemini_stream(gem_key, pcm, model=settings.gemini_stt_model, language=settings.gemini_stt_language)
        for res in (dg, gm):
            res["case_id"] = case.case_id
            res["source"] = case.source
            res["category"] = case.category
            res["reference"] = case.reference
            res["wer"] = compute_wer(case.reference, res["transcript"]) if case.reference else None
            m, total = check_entities(case.expected_entities, res["transcript"])
            res["entities_matched"] = f"{m}/{total}"
            res["empty"] = not bool(res["transcript"])
            results.append(res)
            print(
                f"[{case.source}] {case.case_id} | {res['provider']} | "
                f"WER={res['wer']} | ent={res['entities_matched']} | "
                f"interim={res['first_interim_ms']}ms | final={res['first_final_ms']}ms | "
                f"dups={res['duplicate_finals']} | text={res['transcript']!r}"
            )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Deepgram Nova-3 vs Gemini Transcribe Live 1 (en-IN).")
    parser.add_argument("--wav", type=Path, default=None, help="Optional 16kHz mono PCM16 WAV file to evaluate.")
    parser.add_argument("--ref", type=str, default=None, help="Reference transcript for --wav.")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args()

    results = asyncio.run(run_benchmark(args.wav, args.ref))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
