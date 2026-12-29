"""Offline mocked-WebSocket verification tests for Milestone 7.4.1 automated Deepgram benchmark."""

from __future__ import annotations

import asyncio
import csv
import json
import struct
import sys
import wave
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import pytest
from websockets.exceptions import InvalidStatus
from websockets.http11 import Response

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import eval_stt_accuracy as eval_cli  # noqa: E402


def _write_wav(
    path: Path,
    *,
    sample_rate: int = 16000,
    channels: int = 1,
    sampwidth: int = 2,
    speech_ms: int = 120,
    tail_silence_ms: int = 100,
    amplitude: int = 4000,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n_speech = int(sample_rate * speech_ms / 1000)
    n_tail = int(sample_rate * tail_silence_ms / 1000)
    samples = [amplitude if (i % 20) < 10 else -amplitude for i in range(n_speech)] + [0] * n_tail
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sampwidth)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))


class _FakeWebSocket:
    def __init__(self, messages: list[dict[str, Any]], *, send_delay: float = 0.0) -> None:
        self._queue: asyncio.Queue[str | None] = asyncio.Queue()
        self._messages = list(messages)
        self._send_delay = send_delay
        self.sent_binary_bytes = 0
        self.sent_control: list[dict[str, Any]] = []
        self.closed = False
        self._finalized = False

    async def send(self, payload: Any) -> None:
        if isinstance(payload, (bytes, bytearray)):
            self.sent_binary_bytes += len(payload)
            if self._send_delay:
                await asyncio.sleep(self._send_delay)
            return
        msg = json.loads(payload)
        self.sent_control.append(msg)
        if msg.get("type") == "Finalize" and not self._finalized:
            self._finalized = True
            for m in self._messages:
                await self._queue.put(json.dumps(m))
        elif msg.get("type") == "CloseStream":
            await self._queue.put(None)

    async def close(self) -> None:
        self.closed = True
        await self._queue.put(None)

    def __aiter__(self) -> _FakeWebSocket:
        return self

    async def __anext__(self) -> str:
        item = await self._queue.get()
        if item is None:
            raise StopAsyncIteration
        return item


class _FakeWSContext:
    def __init__(
        self,
        messages: list[dict[str, Any]] | None = None,
        *,
        connect_exc: BaseException | None = None,
    ) -> None:
        self._messages = messages or []
        self._connect_exc = connect_exc
        self.ws: _FakeWebSocket | None = None

    async def __aenter__(self) -> _FakeWebSocket:
        if self._connect_exc is not None:
            raise self._connect_exc
        self.ws = _FakeWebSocket(self._messages)
        return self.ws

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self.ws is not None:
            await self.ws.close()


def _dg_result(
    text: str,
    *,
    is_final: bool = True,
    speech_final: bool = True,
    from_finalize: bool = False,
    confidence: float = 0.94,
    words: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "type": "Results",
        "is_final": is_final,
        "speech_final": speech_final,
        "from_finalize": from_finalize,
        "channel": {
            "alternatives": [
                {
                    "transcript": text,
                    "confidence": confidence,
                    "words": words or [],
                }
            ]
        },
    }


def _mini_cases() -> list[dict[str, Any]]:
    return [
        {
            "id": "q_01",
            "index": 1,
            "category": "indian_personal_names",
            "source": "human_mic",
            "reference": "My name is Tufail Ahmed.",
            "personal_names": ["Tufail", "Ahmed"],
            "is_held_out_name": True,
        },
        {
            "id": "q_02",
            "index": 2,
            "category": "short_confirmations",
            "source": "human_mic",
            "reference": "Yes, go ahead.",
            "expected_intent": "confirm",
        },
    ]


def test_config_matrix_params_urls_and_validation() -> None:
    configs = eval_cli.build_stt_config_matrix(include_diagnostic=True)
    by_id = {c["id"]: c for c in configs}
    assert set(by_id.keys()) == {
        "A_baseline",
        "B_business_keyterms",
        "C_general_en",
        "D_multilingual",
        "E_diagnostic_known_names",
    }

    # Config B must NOT contain evaluation-only personal names.
    b_terms = {t.lower() for t in by_id["B_business_keyterms"]["keyterms"]}
    eval_names = {n.lower() for n in eval_cli.DIAGNOSTIC_KNOWN_NAMES_EVAL_ONLY}
    assert b_terms
    assert b_terms.isdisjoint(eval_names)

    # URL encoding repeats keyterm= cleanly without legacy keywords=.
    url_b = eval_cli.build_deepgram_listen_url(by_id["B_business_keyterms"])
    qs_b = parse_qs(urlparse(url_b).query)
    assert qs_b["model"] == ["nova-3"]
    assert qs_b["language"] == ["en-IN"]
    assert "keyterm" in qs_b and len(qs_b["keyterm"]) == len(by_id["B_business_keyterms"]["keyterms"])
    assert "keywords" not in qs_b

    assert parse_qs(urlparse(eval_cli.build_deepgram_listen_url(by_id["C_general_en"])).query)["language"] == ["en"]
    assert parse_qs(urlparse(eval_cli.build_deepgram_listen_url(by_id["D_multilingual"])).query)["language"] == ["multi"]

    # Reject unsupported combinations.
    with pytest.raises(ValueError, match="keywords"):
        eval_cli.validate_config_params({"id": "bad1", "model": "nova-3", "params": {"keywords": ["foo"]}})
    with pytest.raises(ValueError, match="weighted"):
        eval_cli.validate_config_params({"id": "bad2", "model": "nova-3", "keyterms": ["root canal:2"]})


def test_validate_wav_missing_and_invalid_format(tmp_path: Path) -> None:
    cases = _mini_cases()
    wav_dir = tmp_path / "wav"
    _write_wav(wav_dir / "01_q_01.wav", channels=2)  # invalid stereo
    # 02_q_02.wav intentionally missing

    recs, errors = eval_cli.validate_wav_recordings(cases, wav_dir)
    assert len(recs) == 0
    assert len(errors) == 2
    assert any("Invalid WAV format for q_01" in e for e in errors)
    assert any("Missing WAV for q_02" in e for e in errors)


def test_assemble_final_transcript_multi_segment_and_overlap() -> None:
    text, dups = eval_cli.assemble_final_transcript(
        [
            "My name is",
            "My name is",  # exact duplicate
            "name is Tufail Ahmed.",  # overlapping prefix
            "I live in Guwahati.",
        ]
    )
    assert text == "My name is Tufail Ahmed. I live in Guwahati."
    assert dups == 1


@pytest.mark.asyncio
async def test_live_benchmark_multi_recording_all_configs_and_reports(tmp_path: Path) -> None:
    cases = _mini_cases()
    wav_dir = tmp_path / "wav"
    _write_wav(wav_dir / "01_q_01.wav", speech_ms=100, tail_silence_ms=120)
    _write_wav(wav_dir / "02_q_02.wav", speech_ms=80, tail_silence_ms=100)
    recs, errors = eval_cli.validate_wav_recordings(cases, wav_dir)
    assert not errors
    # Independent speech-end detector must stop before padded tail.
    assert recs[0]["speech_end_ref_source"] == "energy_rms"
    assert recs[0]["speech_end_ref_ms"] < recs[0]["audio_duration_s"] * 1000.0

    configs = eval_cli.build_stt_config_matrix(include_diagnostic=True)
    seen_urls: list[str] = []

    def _fake_connect(url: str, **kwargs: Any) -> _FakeWSContext:
        seen_urls.append(url)
        lang = parse_qs(urlparse(url).query).get("language", [""])[0]
        if "keyterm=" in url and "Tufail" in url:
            msgs = [
                _dg_result("My name is Tufail", is_final=False, speech_final=False),
                _dg_result(
                    "My name is Tufail Ahmed.",
                    from_finalize=True,
                    words=[{"word": "tufail", "confidence": 0.99, "start": 0.1, "end": 0.4}],
                ),
            ]
        elif lang == "en":
            msgs = [_dg_result("My name is Tufel Ahmed.", from_finalize=True)]
        else:
            msgs = [_dg_result("My name is Tufail Ahmed.", from_finalize=True)]
        return _FakeWSContext(msgs)

    results_dir = tmp_path / "results"
    reports_dir = tmp_path / "reports"
    outcome = await eval_cli.run_live_benchmark(
        cases,
        configs,
        recs,
        results_dir=results_dir,
        reports_dir=reports_dir,
        max_billable_seconds=60.0,
        trailing_silence_ms=40,
        final_wait_s=0.5,
        dg_key="super-secret-dg-key-12345",
        ws_connect=_fake_connect,
        frame_interval_s=0.0,
    )

    assert outcome["executed_requests"] == 10
    assert outcome["failed_requests"] == 0
    assert outcome["budget_stopped"] is False
    assert len(seen_urls) == 10

    for cfg in configs:
        p = results_dir / f"{cfg['id']}.json"
        assert p.exists()
        raw = p.read_text(encoding="utf-8")
        assert "super-secret-dg-key-12345" not in raw
        data = json.loads(raw)
        assert data["successful_requests"] == 2
        assert data["failed_requests"] == 0

    for name in (
        "comparison_report.md",
        "comparison_summary.json",
        "utterance_comparison.csv",
        "endpointing_report.md",
    ):
        assert (reports_dir / name).exists()

    summary = json.loads((reports_dir / "comparison_summary.json").read_text(encoding="utf-8"))
    ranked_ids = [r["config_id"] for r in summary["primary_ranking_a_to_d"]]
    assert "E_diagnostic_known_names" not in ranked_ids
    assert len(ranked_ids) == 4

    with (reports_dir / "utterance_comparison.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 10


@pytest.mark.asyncio
async def test_live_benchmark_errors_empty_redaction_and_resume(tmp_path: Path) -> None:
    cases = _mini_cases()
    wav_dir = tmp_path / "wav"
    _write_wav(wav_dir / "01_q_01.wav", speech_ms=60, tail_silence_ms=40)
    _write_wav(wav_dir / "02_q_02.wav", speech_ms=60, tail_silence_ms=40)
    recs, errors = eval_cli.validate_wav_recordings(cases, wav_dir)
    assert not errors
    configs = [eval_cli.build_stt_config_matrix(include_diagnostic=False)[0]]  # A_baseline
    secret = "dg_live_secret_token_999"

    calls = 0

    def _connect_mixed(url: str, **kwargs: Any) -> _FakeWSContext:
        nonlocal calls
        calls += 1
        if calls == 1:
            # Empty transcript: status="ok", empty=True (NOT a failed request).
            return _FakeWSContext([_dg_result("", from_finalize=True)])
        # HTTP 429 error leaking secret in message -> must be redacted.
        resp = Response(429, "Too Many Requests", headers={})
        return _FakeWSContext(connect_exc=InvalidStatus(resp))

    results_dir = tmp_path / "results"
    reports_dir = tmp_path / "reports"
    outcome = await eval_cli.run_live_benchmark(
        cases,
        configs,
        recs,
        results_dir=results_dir,
        reports_dir=reports_dir,
        max_billable_seconds=30.0,
        trailing_silence_ms=40,
        final_wait_s=0.3,
        dg_key=secret,
        ws_connect=_connect_mixed,
        frame_interval_s=0.0,
    )
    assert outcome["executed_requests"] == 2
    assert outcome["failed_requests"] == 1

    saved_raw = (results_dir / "A_baseline.json").read_text(encoding="utf-8")
    assert secret not in saved_raw
    saved = json.loads(saved_raw)
    assert saved["successful_requests"] == 1
    assert saved["failed_requests"] == 1
    by_id = {it["id"]: it for it in saved["items"]}
    assert by_id["q_01"]["status"] == "ok"
    assert by_id["q_01"]["empty"] is True
    assert by_id["q_02"]["status"] == "error"
    assert by_id["q_02"]["error_code"] == "provider_rate_limited"

    # Resume must skip q_01 (ok + matching fingerprint) and retry only q_02 (error).
    resume_calls = 0

    def _connect_resume(url: str, **kwargs: Any) -> _FakeWSContext:
        nonlocal resume_calls
        resume_calls += 1
        return _FakeWSContext([_dg_result("Yes, go ahead.", from_finalize=True)])

    outcome2 = await eval_cli.run_live_benchmark(
        cases,
        configs,
        recs,
        results_dir=results_dir,
        reports_dir=reports_dir,
        max_billable_seconds=30.0,
        trailing_silence_ms=40,
        final_wait_s=0.3,
        resume=True,
        dg_key=secret,
        ws_connect=_connect_resume,
        frame_interval_s=0.0,
    )
    assert resume_calls == 1
    assert outcome2["skipped_requests"] == 1
    assert outcome2["executed_requests"] == 1
    assert outcome2["failed_requests"] == 0


@pytest.mark.asyncio
async def test_live_benchmark_timeout_connection_failure_and_budget(tmp_path: Path) -> None:
    cases = _mini_cases()
    wav_dir = tmp_path / "wav"
    _write_wav(wav_dir / "01_q_01.wav", speech_ms=60, tail_silence_ms=40)
    _write_wav(wav_dir / "02_q_02.wav", speech_ms=60, tail_silence_ms=40)
    recs, _ = eval_cli.validate_wav_recordings(cases, wav_dir)
    configs = [eval_cli.build_stt_config_matrix(include_diagnostic=False)[0]]

    # Budget enforcement rejects before opening any connection.
    with pytest.raises(ValueError, match="max-billable-seconds"):
        await eval_cli.run_live_benchmark(
            cases,
            configs,
            recs,
            results_dir=tmp_path / "r1",
            reports_dir=tmp_path / "p1",
            max_billable_seconds=1.0,
            dg_key="dg-key",
            ws_connect=lambda url, **kw: _FakeWSContext([]),
            frame_interval_s=0.0,
        )

    # Timeout and generic connection error handled cleanly & persisted incrementally.
    attempt = 0

    def _connect_fail(url: str, **kwargs: Any) -> _FakeWSContext:
        nonlocal attempt
        attempt += 1
        if attempt == 1:
            return _FakeWSContext(connect_exc=asyncio.TimeoutError("timed out dg-key-abc"))
        return _FakeWSContext(connect_exc=ConnectionError("dns failed dg-key-abc"))

    out = await eval_cli.run_live_benchmark(
        cases,
        configs,
        recs,
        results_dir=tmp_path / "r2",
        reports_dir=tmp_path / "p2",
        max_billable_seconds=30.0,
        trailing_silence_ms=40,
        dg_key="dg-key-abc",
        ws_connect=_connect_fail,
        frame_interval_s=0.0,
    )
    assert out["failed_requests"] == 2
    saved_text = (tmp_path / "r2" / "A_baseline.json").read_text(encoding="utf-8")
    assert "dg-key-abc" not in saved_text
    saved = json.loads(saved_text)
    codes = {it["id"]: it["error_code"] for it in saved["items"]}
    assert codes == {"q_01": "provider_timeout", "q_02": "connection_failed"}


def test_no_external_requests_without_live_flag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import websockets

    def _forbid(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Network call attempted without --live!")

    monkeypatch.setattr(websockets, "connect", _forbid)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_stt_accuracy.py",
            "--manifest",
            str(eval_cli.QUICK_20_MANIFEST),
            "--dry-run",
        ],
    )
    eval_cli.main()
