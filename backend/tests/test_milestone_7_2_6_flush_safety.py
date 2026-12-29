"""Milestone 7.2.6 tests for Deepgram streaming TTS flush safety & FIFO ownership."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest
from pipecat.frames.frames import TTSStoppedFrame

from app.voice.streaming_tts import (
    FlushBudget,
    StreamingDeepgramTTSService,
)


class _FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _FakeWS:
    def __init__(self) -> None:
        self.state = None
        self.sent: list[dict[str, Any]] = []

    async def send(self, payload: str) -> None:
        self.sent.append(json.loads(payload))

    def flushes(self) -> list[dict[str, Any]]:
        return [m for m in self.sent if m.get("type") == "Flush"]


def _make_svc(
    clock: _FakeClock,
    *,
    max_flushes: int = 20,
    reserve_final: int = 4,
    flush_per_phrase: bool = True,
) -> tuple[StreamingDeepgramTTSService, _FakeWS, list[str], dict[str, list[Any]], list[str]]:
    ws = _FakeWS()
    available: set[str] = set()
    appended: dict[str, list[Any]] = {}
    removed: list[str] = []

    svc = StreamingDeepgramTTSService(
        api_key="test-key",
        flush_per_phrase=flush_per_phrase,
        max_flushes_per_window=max_flushes,
        flush_window_seconds=60.0,
        reserve_for_final_flushes=reserve_final,
        clock=clock,
    )
    svc._websocket = ws  # type: ignore[assignment]
    svc._get_websocket = lambda: ws  # type: ignore[method-assign]
    svc.audio_context_available = lambda cid: cid in available  # type: ignore[method-assign]

    async def _append(cid: str | None, frame: Any) -> None:
        if cid is not None:
            appended.setdefault(cid, []).append(frame)

    async def _remove(cid: str | None) -> None:
        if cid is not None:
            available.discard(cid)
            removed.append(cid)

    svc.append_to_audio_context = _append  # type: ignore[method-assign]
    svc.remove_audio_context = _remove  # type: ignore[method-assign]
    svc.start_tts_usage_metrics = _noop_async  # type: ignore[method-assign]
    svc.stop_all_metrics = _noop_async  # type: ignore[method-assign]
    svc.get_active_audio_context_id = lambda: next(iter(available), None)  # type: ignore[method-assign]

    def _open(cid: str) -> None:
        available.add(cid)

    svc._test_open_ctx = _open  # type: ignore[attr-defined]
    return svc, ws, removed, appended, list(available)


async def _noop_async(*_args: Any, **_kwargs: Any) -> None:
    return None


@pytest.mark.asyncio
async def test_long_response_uses_one_early_and_one_final_flush() -> None:
    clock = _FakeClock()
    svc, ws, removed, appended, _ = _make_svc(clock)
    svc._test_open_ctx("turn-1")  # type: ignore[attr-defined]

    phrases = [
        "I have three openings tomorrow,",
        "first at 10:00 AM with Dr. Meera,",
        "second at 2:00 PM with Dr. Priya,",
        "and third at 3:30 PM with Dr. Arjun.",
    ]
    for p in phrases:
        async for _ in svc.run_tts(p, "turn-1"):
            pass

    # Only ONE early flush should have been sent across all 4 phrases.
    assert len(ws.flushes()) == 1

    # Intermediate Flushed ack must NOT close the context or emit TTSStoppedFrame.
    await svc._handle_flushed_ack()
    assert removed == []
    assert appended == {}
    assert svc.flushed_acks_intermediate == 1

    # End-of-response sends the single final flush.
    await svc.flush_audio("turn-1")
    assert len(ws.flushes()) == 2

    # Final Flushed ack closes the owned context cleanly.
    await svc._handle_flushed_ack()
    assert removed == ["turn-1"]
    assert any(isinstance(f, TTSStoppedFrame) for f in appended["turn-1"])
    assert svc.flushed_acks_final == 1


@pytest.mark.asyncio
async def test_single_phrase_promotes_flush_and_avoids_duplicate() -> None:
    clock = _FakeClock()
    svc, ws, removed, appended, _ = _make_svc(clock)
    svc._test_open_ctx("ack-1")  # type: ignore[attr-defined]

    async for _ in svc.run_tts("Let me check that for you.", "ack-1"):
        pass
    assert len(ws.flushes()) == 1

    # Framework calls flush_audio at end of TTSSpeakFrame with no new text.
    await svc.flush_audio("ack-1")
    assert len(ws.flushes()) == 1
    assert svc.flushes_skipped_duplicate == 1

    # The single queued Flushed ack should now close ack-1 cleanly.
    await svc._handle_flushed_ack()
    assert removed == ["ack-1"]
    assert any(isinstance(f, TTSStoppedFrame) for f in appended["ack-1"])


@pytest.mark.asyncio
async def test_rapid_multi_turn_reserves_budget_for_finals_and_errors() -> None:
    clock = _FakeClock()
    svc, ws, removed, _, _ = _make_svc(clock, max_flushes=20, reserve_final=4)

    # Simulate 10 rapid turns (2 phrases each) in 30 seconds.
    for i in range(10):
        cid = f"turn-{i}"
        svc._test_open_ctx(cid)  # type: ignore[attr-defined]
        async for _ in svc.run_tts(f"Turn {i} opening phrase,", cid):
            pass
        async for _ in svc.run_tts(f"Turn {i} closing phrase.", cid):
            pass
        await svc.flush_audio(cid)
        while svc._pending_flushes:
            await svc._handle_flushed_ack()
        clock.advance(1.0)

    # Must NEVER exceed Deepgram's 20 flush / 60s hard limit.
    assert len(ws.flushes()) <= 20
    # Once early budget (16) is consumed, early flushes are deferred while finals still succeed.
    assert svc.flushes_deferred_budget > 0
    assert svc._flush_budget.count_in_window() <= 20

    # Advancing past the window frees capacity again.
    clock.advance(60.0)
    assert svc._flush_budget.count_in_window() == 0
    svc._test_open_ctx("err-1")  # type: ignore[attr-defined]
    async for _ in svc.run_tts("Sorry, something went wrong.", "err-1"):
        pass
    await svc.flush_audio("err-1")
    await svc._handle_flushed_ack()
    assert "err-1" in removed


@pytest.mark.asyncio
async def test_interruption_discards_stale_flushed_ack_and_preserves_next_turn() -> None:
    clock = _FakeClock()
    svc, ws, removed, _, _ = _make_svc(clock)

    svc._test_open_ctx("turn-old")  # type: ignore[attr-defined]
    async for _ in svc.run_tts("Sure, let me tell you about", "turn-old"):
        pass
    assert len(ws.flushes()) == 1

    # User interrupts mid-turn before Flushed returns.
    await svc.on_audio_context_interrupted("turn-old")
    assert any(m.get("type") == "Clear" for m in ws.sent)

    # New turn starts immediately.
    svc._test_open_ctx("turn-new")  # type: ignore[attr-defined]
    async for _ in svc.run_tts("No problem, how about 3:30 PM?", "turn-new"):
        pass

    # Late Flushed ack for turn-old arrives: MUST NOT close turn-new.
    await svc._handle_flushed_ack()
    assert svc.flushed_acks_stale == 1
    assert "turn-new" not in removed

    # turn-new closes cleanly on its own final flush ack.
    await svc.flush_audio("turn-new")
    await svc._handle_flushed_ack()
    assert "turn-new" in removed


@pytest.mark.asyncio
async def test_exhausted_budget_schedules_deferred_flush_without_reconnect() -> None:
    clock = _FakeClock()
    svc, ws, _, _, _ = _make_svc(clock, max_flushes=2, reserve_final=1)

    # Exhaust budget within window (0.1s window for quick real sleep).
    svc._flush_budget = FlushBudget(
        max_flushes=2,
        window_seconds=0.1,
        reserve_for_final=1,
        clock=asyncio.get_running_loop().time,
    )
    svc._test_open_ctx("t1")  # type: ignore[attr-defined]
    assert await svc._send_flush_now("t1", is_final=True, priority="final") is True
    assert await svc._send_flush_now("t1", is_final=True, priority="final") is True

    # Next Speak has unflushed text; flush_audio hits exhaustion and defers instead of dropping.
    async for _ in svc.run_tts("Final error notice.", "t1"):
        pass
    await svc.flush_audio("t1")
    assert svc.flushes_exhausted == 1
    assert svc._deferred_flush_task is not None

    # After the window elapses, the deferred flush fires cleanly.
    await asyncio.sleep(0.22)
    assert len(ws.flushes()) == 3
    assert svc._pending_speak_since_flush is False
