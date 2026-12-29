"""Offline mocked verification tests for Milestone 7.4.1.1 — Gemini Transcribe Live benchmark."""

from __future__ import annotations

import asyncio
import json
import struct
import sys
import wave
from pathlib import Path
from typing import Any

import pytest
from websockets.exceptions import InvalidStatus
from websockets.http11 import Response

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import eval_gemini_stt as gem_cli  # noqa: E402
import eval_stt_accuracy as dg_cli  # noqa: E402


def _write_wav(
    path: Path,
    *,
    sample_rate: int = 16000,
    speech_ms: int = 100,
    tail_silence_ms: int = 80,
    amplitude: int = 4000,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n_speech = int(sample_rate * speech_ms / 1000)
    n_tail = int(sample_rate * tail_silence_ms / 1000)
    samples = [amplitude if (i % 20) < 10 else -amplitude for i in range(n_speech)] + [0] * n_tail
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))


class _FakeGeminiWS:
    def __init__(
        self,
        server_messages: list[dict[str, Any]],
        *,
        setup_reply: dict[str, Any] | None = None,
        delay_before_final_s: float = 0.0,
    ) -> None:
        self._queue: asyncio.Queue[str | None] = asyncio.Queue()
        self._server_messages = list(server_messages)
        self._setup_reply = setup_reply if setup_reply is not None else {"setupComplete": {}}
        self._delay_before_final_s = delay_before_final_s
        self.sent_payloads: list[dict[str, Any]] = []
        self.audio_chunks = 0
        self.closed = False

    async def send(self, raw: str) -> None:
        msg = json.loads(raw)
        self.sent_payloads.append(msg)
        if "setup" in msg:
            await self._queue.put(json.dumps(self._setup_reply))
        elif isinstance(msg.get("realtimeInput"), dict):
            ri = msg["realtimeInput"]
            if "audio" in ri:
                self.audio_chunks += 1
            if ri.get("audioStreamEnd"):
                if self._delay_before_final_s > 0:
                    await asyncio.sleep(self._delay_before_final_s)
                for sm in self._server_messages:
                    await self._queue.put(json.dumps(sm))

    async def recv(self) -> str:
        item = await self._queue.get()
        if item is None:
            raise asyncio.CancelledError()
        return item

    async def close(self) -> None:
        self.closed = True
        await self._queue.put(None)


class _FakeGeminiCtx:
    def __init__(
        self,
        server_messages: list[dict[str, Any]] | None = None,
        *,
        setup_reply: dict[str, Any] | None = None,
        connect_exc: BaseException | None = None,
        delay_before_final_s: float = 0.0,
    ) -> None:
        self._server_messages = server_messages or []
        self._setup_reply = setup_reply
        self._connect_exc = connect_exc
        self._delay_before_final_s = delay_before_final_s
        self.ws: _FakeGeminiWS | None = None

    async def __aenter__(self) -> _FakeGeminiWS:
        if self._connect_exc is not None:
            raise self._connect_exc
        self.ws = _FakeGeminiWS(
            self._server_messages,
            setup_reply=self._setup_reply,
            delay_before_final_s=self._delay_before_final_s,
        )
        return self.ws

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self.ws is not None:
            await self.ws.close()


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
            "id": "q_08",
            "index": 2,
            "category": "spelled_names",
            "source": "human_mic",
            "reference": "His name is spelled A S H I S H.",
            "personal_names": ["Ashish"],
            "is_held_out_name": True,
        },
    ]


def test_gemini_setup_schema_and_vocab_isolation() -> None:
    configs = gem_cli.build_gemini_config_matrix(include_diagnostic=True)
    by_id = {c["id"]: c for c in configs}
    assert set(by_id.keys()) == {
        "F_gemini_verbatim",
        "G_gemini_smart",
        "H_gemini_business_vocabulary",
        "I_gemini_known_names_diagnostic",
    }

    p_f = gem_cli.build_gemini_setup_payload(by_id["F_gemini_verbatim"])
    assert p_f["setup"]["model"] == "models/gemini-transcribe-live-1"
    assert p_f["setup"]["generationConfig"]["responseModalities"] == ["TEXT"]
    assert p_f["setup"]["inputAudioTranscription"] == {"mode": "VERBATIM", "languageCodes": ["en-IN"]}

    p_g = gem_cli.build_gemini_setup_payload(by_id["G_gemini_smart"])
    assert p_g["setup"]["inputAudioTranscription"]["mode"] == "SMART"
    assert "customVocabulary" not in p_g["setup"]["inputAudioTranscription"]

    p_h = gem_cli.build_gemini_setup_payload(by_id["H_gemini_business_vocabulary"])
    vocab_h = p_h["setup"]["inputAudioTranscription"]["customVocabulary"]
    eval_names = {n.lower() for n in dg_cli.DIAGNOSTIC_KNOWN_NAMES_EVAL_ONLY}
    assert vocab_h
    assert {v.lower() for v in vocab_h}.isdisjoint(eval_names)

    with pytest.raises(ValueError, match="unsupported mode"):
        gem_cli.validate_gemini_config({"id": "bad", "model": "gemini-transcribe-live-1", "mode": "AUTO"})
    with pytest.raises(ValueError, match="eval-only"):
        gem_cli.validate_gemini_config(
            {
                "id": "leak",
                "model": "gemini-transcribe-live-1",
                "mode": "VERBATIM",
                "is_diagnostic": False,
                "custom_vocabulary": ["Tufail"],
            }
        )


def test_time_normalization_and_spelled_name_metrics() -> None:
    # Semantic time matching
    assert dg_cli.times_match("4:30", "I would prefer the 04:30 appointment.") is True
    assert dg_cli.times_match("4:30", "I would prefer the four thirty appointment.") is True
    assert dg_cli.times_match("2:15 pm", "Actually, make that two fifteen. In the afternoon.") is True
    assert dg_cli.times_match("2:15 pm", "14:15") is True
    # Must NOT equate explicitly different AM/PM
    assert dg_cli.times_match("4:30 pm", "4:30 am") is False
    # Must preserve ambiguity when expected specifies meridiem and hypothesis omits it
    assert dg_cli.times_match("2:15 pm", "make that 2:15") is False

    # Spelled-name assembly (q_08 zero-WER case)
    q08 = {
        "id": "q_08",
        "category": "spelled_names",
        "source": "human_mic",
        "reference": "His name is spelled A S H I S H.",
        "personal_names": ["Ashish"],
        "is_held_out_name": True,
    }
    sc = dg_cli.score_utterance(q08, "His name is spelled a s h I s h.")
    assert sc["norm_wer"] == 0.0
    assert sc["spelled_name_exact_ok"] is True
    assert sc["spelled_letter_hits"] == 6
    assert sc["spelled_letter_total"] == 6
    assert sc["name_recovery_ok"] is True


def test_assemble_gemini_transcript_verbatim_vs_smart_and_dups() -> None:
    text_v, dups_v = gem_cli.assemble_gemini_transcript(
        ["My name is", "My name is", "name is Tufail Ahmed."], mode="VERBATIM"
    )
    assert text_v == "My name is Tufail Ahmed."
    assert dups_v == 1

    text_s, dups_s = gem_cli.assemble_gemini_transcript(
        ["My name is", "My name is Tufail.", "My name is Tufail."], mode="SMART"
    )
    assert text_s == "My name is Tufail."
    assert dups_s == 1


@pytest.mark.asyncio
async def test_stream_gemini_utterance_multi_segment_delayed_final_and_latency(tmp_path: Path) -> None:
    wav_path = tmp_path / "01_q_01.wav"
    _write_wav(wav_path, speech_ms=100, tail_silence_ms=80)
    recs, errs = dg_cli.validate_wav_recordings([_mini_cases()[0]], tmp_path)
    assert not errs

    cfg = gem_cli.build_gemini_config_matrix()[0]
    msgs = [
        {"serverContent": {"interimInputTranscription": {"text": "My name"}}},
        {"serverContent": {"inputTranscription": {"text": "My name is"}}},
        {"serverContent": {"inputTranscription": {"text": "Tufail Ahmed."}}},
        {"serverContent": {"turnComplete": True}},
    ]
    ctx = _FakeGeminiCtx(msgs, delay_before_final_s=0.05)

    res = await gem_cli.stream_gemini_utterance(
        "AIzaFakeSecretKey1234567890",
        _mini_cases()[0],
        recs[0],
        cfg,
        trailing_silence_ms=40,
        final_wait_s=2.0,
        ws_connect=lambda url, **kw: ctx,
        frame_interval_s=0.005,
    )
    assert res["status"] == "ok"
    assert res["transcript"] == "My name is Tufail Ahmed."
    assert res["final_segment_count"] == 2
    assert res["forced_finalization"] is True
    assert res["timeout"] is False
    assert res["connection_setup_ms"] is not None
    assert res["provider_ready_ms"] is not None
    assert res["first_interim_from_speech_start_ms"] is not None
    assert res["speech_end_to_first_final_ms"] is not None
    assert res["speech_end_to_complete_transcript_ms"] is not None
    assert res["stream_close_time_ms"] is not None
    assert res["audio_bytes_sent"] > 0
    assert ctx.ws is not None and ctx.ws.closed is True


@pytest.mark.asyncio
async def test_stream_gemini_empty_timeout_and_fatal_errors(tmp_path: Path) -> None:
    wav_path = tmp_path / "01_q_01.wav"
    _write_wav(wav_path, speech_ms=60, tail_silence_ms=40)
    case = _mini_cases()[0]
    recs, _ = dg_cli.validate_wav_recordings([case], tmp_path)
    cfg = gem_cli.build_gemini_config_matrix()[0]

    # Empty transcript + timeout
    res_empty = await gem_cli.stream_gemini_utterance(
        "fake-key",
        case,
        recs[0],
        cfg,
        trailing_silence_ms=20,
        final_wait_s=0.05,
        ws_connect=lambda url, **kw: _FakeGeminiCtx([]),
        frame_interval_s=0.001,
    )
    assert res_empty["status"] == "ok"
    assert res_empty["empty"] is True
    assert res_empty["timeout"] is True

    # Auth failure (HTTP 401) -> abort_run=True
    auth_exc = InvalidStatus(Response(401, "Unauthorized", {}))
    res_auth = await gem_cli.stream_gemini_utterance(
        "AIzaSecretAuthKey99999999",
        case,
        recs[0],
        cfg,
        trailing_silence_ms=20,
        ws_connect=lambda url, **kw: _FakeGeminiCtx(connect_exc=auth_exc),
        frame_interval_s=0.001,
    )
    assert res_auth["status"] == "error"
    assert res_auth["error_code"] == "provider_authentication_failed"
    assert res_auth["abort_run"] is True
    assert "AIzaSecretAuthKey99999999" not in str(res_auth["error_message"])

    # Rate limit (HTTP 429) -> abort_run=True
    rl_exc = InvalidStatus(Response(429, "Too Many Requests", {}))
    res_rl = await gem_cli.stream_gemini_utterance(
        "fake-key",
        case,
        recs[0],
        cfg,
        trailing_silence_ms=20,
        ws_connect=lambda url, **kw: _FakeGeminiCtx(connect_exc=rl_exc),
        frame_interval_s=0.001,
    )
    assert res_rl["status"] == "error"
    assert res_rl["error_code"] == "provider_rate_limited"
    assert res_rl["abort_run"] is True

    # Connection error
    res_conn = await gem_cli.stream_gemini_utterance(
        "fake-key",
        case,
        recs[0],
        cfg,
        trailing_silence_ms=20,
        ws_connect=lambda url, **kw: _FakeGeminiCtx(connect_exc=ConnectionError("socket down")),
        frame_interval_s=0.001,
    )
    assert res_conn["status"] == "error"
    assert res_conn["error_code"] == "connection_failed"


@pytest.mark.asyncio
async def test_budget_enforcement_and_resume_fingerprint(tmp_path: Path) -> None:
    cases = _mini_cases()
    wav_dir = tmp_path / "wav"
    _write_wav(wav_dir / "01_q_01.wav", speech_ms=60, tail_silence_ms=40)
    _write_wav(wav_dir / "02_q_08.wav", speech_ms=60, tail_silence_ms=40)
    recs, _ = dg_cli.validate_wav_recordings(cases, wav_dir)
    cfg = gem_cli.build_gemini_config_matrix()[0]

    # Budget check rejects before connecting.
    with pytest.raises(ValueError, match="exceed"):
        await gem_cli.run_live_gemini_benchmark(
            cases,
            [cfg],
            recs,
            results_dir=tmp_path / "results",
            reports_dir=tmp_path / "reports",
            dg_results_dir=tmp_path / "no_dg",
            max_requests=1,
            gem_key="fake-key",
        )
    with pytest.raises(ValueError, match="exceed"):
        await gem_cli.run_live_gemini_benchmark(
            cases,
            [cfg],
            recs,
            results_dir=tmp_path / "results",
            reports_dir=tmp_path / "reports",
            dg_results_dir=tmp_path / "no_dg",
            max_audio_seconds=0.01,
            gem_key="fake-key",
        )

    # First run completes 2 requests; second run with --resume skips both.
    calls = 0

    def _ws_factory(url: str, **kw: Any) -> _FakeGeminiCtx:
        nonlocal calls
        calls += 1
        return _FakeGeminiCtx(
            [
                {"serverContent": {"inputTranscription": {"text": "My name is Tufail Ahmed."}}},
                {"serverContent": {"turnComplete": True}},
            ]
        )

    out1 = await gem_cli.run_live_gemini_benchmark(
        cases,
        [cfg],
        recs,
        results_dir=tmp_path / "results",
        reports_dir=tmp_path / "reports",
        dg_results_dir=tmp_path / "no_dg",
        trailing_silence_ms=20,
        final_wait_s=1.0,
        gem_key="fake-key",
        ws_connect=_ws_factory,
        frame_interval_s=0.001,
    )
    assert out1["executed_requests"] == 2
    assert calls == 2

    out2 = await gem_cli.run_live_gemini_benchmark(
        cases,
        [cfg],
        recs,
        results_dir=tmp_path / "results",
        reports_dir=tmp_path / "reports",
        dg_results_dir=tmp_path / "no_dg",
        trailing_silence_ms=20,
        final_wait_s=1.0,
        resume=True,
        gem_key="fake-key",
        ws_connect=_ws_factory,
        frame_interval_s=0.001,
    )
    assert out2["executed_requests"] == 0
    assert out2["skipped_requests"] == 2
    assert calls == 2

    # Fingerprint changes if mode changes.
    cfg_smart = gem_cli.build_gemini_config_matrix()[1]
    assert gem_cli.compute_gemini_fingerprint(cases[0], recs[0]["wav_sha256"], cfg, 20) != (
        gem_cli.compute_gemini_fingerprint(cases[0], recs[0]["wav_sha256"], cfg_smart, 20)
    )


def test_secret_redaction() -> None:
    raw = "Failed with key=AIzaSyTestSecretKey1234567890 and x-goog-api-key: SuperSecretToken99"
    clean = gem_cli.redact_gemini_secret(raw, "SuperSecretToken99")
    assert "AIzaSyTestSecretKey1234567890" not in clean
    assert "SuperSecretToken99" not in clean
    assert "[REDACTED]" in clean
