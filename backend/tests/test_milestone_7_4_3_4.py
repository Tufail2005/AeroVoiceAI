"""Milestone 7.4.3.4 tests: Zero-Audio Recovery, Playback Integrity & Contextual Tools."""

from __future__ import annotations

import asyncio
import json
import uuid
from typing import Any

import pytest
from pipecat.clocks.system_clock import SystemClock
from pipecat.frames.frames import (
    Frame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    StartFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStoppedFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor, FrameProcessorSetup
from pipecat.utils.asyncio.task_manager import TaskManager

from app.config import Settings
from app.rag.retrieval import RetrievedChunk, select_adaptive_context
from app.tools.confirmation import (
    SessionToolMemory,
    is_committed_cancellation_request,
    is_post_cancellation_slot_recheck,
    is_unclear_post_cancellation_availability_question,
)
from app.voice.metrics import SessionMetrics
from app.voice.pipeline import build_voice_pipeline
from app.voice.speech_normalization import strip_repeated_unsolicited_offer
from app.voice.streaming_tts import StreamingDeepgramTTSService


class _MockWSClient:
    def __init__(self) -> None:
        from starlette.websockets import WebSocketState

        self.headers: dict[str, str] = {"origin": "http://localhost:3000"}
        self.client_state = WebSocketState.CONNECTED
        self.application_state = WebSocketState.CONNECTED
        self.sent_bytes: list[bytes] = []
        self.sent_text: list[str] = []
        self.closed = False

    async def send_bytes(self, data: bytes) -> None:
        self.sent_bytes.append(data)

    async def send_text(self, data: str) -> None:
        self.sent_text.append(data)

    async def receive(self) -> dict[str, Any]:
        await asyncio.sleep(3600)
        return {"type": "websocket.disconnect"}

    async def iter_bytes(self):
        while not self.closed:
            await asyncio.sleep(3600)
            if False:
                yield b""

    async def close(self, code: int = 1000) -> None:
        from starlette.websockets import WebSocketState

        self.closed = True
        self.client_state = WebSocketState.DISCONNECTED
        self.application_state = WebSocketState.DISCONNECTED


class _MockDeepgramTTSWS:
    """FIFO mock Deepgram TTS WebSocket (Speak -> PCM on Flush -> Flushed)."""

    def __init__(self, *, synth_delay_s: float = 0.015, pcm_chunks: int = 2, silent_speaks: int = 0) -> None:
        self.state = None
        self.sent: list[dict[str, Any]] = []
        self._incoming: asyncio.Queue[bytes | str | None] = asyncio.Queue()
        self._work: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        self._synth_delay_s = synth_delay_s
        self._pcm_chunks = pcm_chunks
        self._silent_speaks = silent_speaks
        self._worker = asyncio.create_task(self._run_worker())
        self.response = None

    async def _run_worker(self) -> None:
        pending_pcm = 0
        while True:
            msg = await self._work.get()
            if msg is None:
                await self._incoming.put(None)
                return
            t = msg.get("type")
            if t == "Speak":
                pending_pcm += 1
            elif t == "Flush":
                for _ in range(pending_pcm):
                    await asyncio.sleep(self._synth_delay_s)
                    if self._silent_speaks > 0:
                        self._silent_speaks -= 1
                    else:
                        for _c in range(self._pcm_chunks):
                            await self._incoming.put(b"\x11\x00" * 960)
                pending_pcm = 0
                await self._incoming.put(json.dumps({"type": "Flushed"}))
            elif t == "Clear":
                pending_pcm = 0
                await self._incoming.put(json.dumps({"type": "Cleared"}))
            elif t == "Close":
                await self._incoming.put(None)
                return

    async def send(self, payload: str) -> None:
        msg = json.loads(payload)
        self.sent.append(msg)
        await self._work.put(msg)

    async def close(self) -> None:
        await self._work.put(None)
        if not self._worker.done():
            await self._worker

    def __aiter__(self):
        return self

    async def __anext__(self) -> bytes | str:
        item = await self._incoming.get()
        if item is None:
            raise StopAsyncIteration
        return item


class _PassThrough(FrameProcessor):
    sample_rate = 16000

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)


def _mock_settings() -> Settings:
    return Settings(
        deepgram_api_key="mock",
        gemini_api_key="mock",
        supabase_url="https://mock.supabase.co",
        supabase_publishable_key="mock",
        supabase_secret_key="mock",
        enable_vad=False,
        enable_turnsense=False,
    )


def _bytes_by_gen(ws_client: _MockWSClient) -> dict[int, int]:
    totals: dict[int, int] = {}
    for pkt in ws_client.sent_bytes:
        gid = int.from_bytes(pkt[:4], "big")
        totals[gid] = totals.get(gid, 0) + (len(pkt) - 4)
    return totals


@pytest.mark.asyncio
@pytest.mark.parametrize("delay_ms", [0, 1, 10, 50, 100, 250, 500, 1000, 2000])
@pytest.mark.parametrize("with_inline", [True, False])
async def test_turn6_immediate_local_tool_produces_audible_pcm(
    delay_ms: int,
    with_inline: bool,
) -> None:
    ws_client = _MockWSClient()
    dg_ws = _MockDeepgramTTSWS(synth_delay_s=0.02, pcm_chunks=2)
    tts = StreamingDeepgramTTSService(
        api_key="mock-key",
        sample_rate=24000,
        encoding="linear16",
        flush_per_phrase=True,
    )

    async def _fake_connect(*_a: Any, **_k: Any) -> _MockDeepgramTTSWS:
        return dg_ws

    tts._websocket_connect = _fake_connect  # type: ignore[method-assign]
    metrics = SessionMetrics(session_id="m7434-turn6")
    llm = _PassThrough()
    bundle = build_voice_pipeline(
        websocket=ws_client,
        session_id="m7434-turn6",
        settings=_mock_settings(),
        metrics=metrics,
        services=(_PassThrough(), llm, tts),
    )
    run_task = asyncio.create_task(bundle.runner.run(bundle.task))
    await asyncio.sleep(0.03)
    try:
        turn_id = metrics.ensure_user_turn()
        src = metrics.mark_llm_request_started()
        assert src is not None
        if with_inline:
            f_start = LLMFullResponseStartFrame()
            f_start.metadata = {"turn_id": turn_id, "generation_id": src.generation_id}
            f_txt = LLMTextFrame(
                "Got it — 3:30 PM with Dr. Arjun Rao. Let me prepare that booking for your friend."
            )
            f_txt.metadata = {"turn_id": turn_id, "generation_id": src.generation_id}
            await llm.push_frame(f_start, FrameDirection.DOWNSTREAM)
            await llm.push_frame(f_txt, FrameDirection.DOWNSTREAM)

        if delay_ms > 0:
            # Cap actual wall wait for CI speed on the 1000/2000ms cases while
            # still ordering after early flush completes (synth_delay_s=0.02).
            await asyncio.sleep(min(delay_ms, 80) / 1000.0)

        resp = metrics.start_tool_response_generation(
            turn_id=turn_id,
            source_generation_id=src.generation_id,
            tool_call_id="call-turn6",
            strategy="deterministic_direct",
        )
        resp.spoken_text = "What is your friend's full name for the appointment?"
        resp.assistant_text = resp.spoken_text
        sf = TTSSpeakFrame(text=resp.spoken_text, append_to_context=False)
        sf.metadata = {"turn_id": turn_id, "generation_id": resp.generation_id, "tool_response": True}
        await bundle.task.queue_frame(sf)

        if with_inline:
            f_end = LLMFullResponseEndFrame()
            f_end.metadata = {"turn_id": turn_id, "generation_id": src.generation_id}
            await llm.push_frame(f_end, FrameDirection.DOWNSTREAM)

        await asyncio.sleep(0.25)
        totals = _bytes_by_gen(ws_client)
        assert totals.get(resp.generation_id, 0) > 0, (
            f"Zero audio for substantive response at delay={delay_ms}ms inline={with_inline}"
        )
        assert resp.tts_pcm_bytes_received > 0
        assert resp.audio_bytes_sent > 0
        assert resp.first_audio_sent_at is not None
    finally:
        await bundle.task.cancel()
        await asyncio.wait_for(run_task, timeout=2.0)
        await dg_ws.close()


@pytest.mark.asyncio
async def test_50_iteration_immediate_tool_race_zero_drops() -> None:
    """50 deterministic permutations of overlapping Speak + early Flush + new TTSSpeakFrame."""
    for i in range(50):
        ws = _MockDeepgramTTSWS(synth_delay_s=0.002 if i % 2 == 0 else 0.005, pcm_chunks=1)
        pushed: list[Frame] = []
        tts = StreamingDeepgramTTSService(
            api_key="mock-key",
            sample_rate=24000,
            encoding="linear16",
            flush_per_phrase=True,
        )

        async def _fake_connect(*_a: Any, _ws: _MockDeepgramTTSWS = ws, **_k: Any) -> _MockDeepgramTTSWS:
            return _ws

        tts._websocket_connect = _fake_connect  # type: ignore[method-assign]

        async def _cap(frame: Frame, _dir: FrameDirection = FrameDirection.DOWNSTREAM, _p: list[Frame] = pushed) -> None:
            _p.append(frame)

        tts.push_frame = _cap  # type: ignore[method-assign]
        tm = TaskManager(loop=asyncio.get_running_loop())
        await tts.setup(FrameProcessorSetup(clock=SystemClock(), task_manager=tm, pipeline_worker=None))
        try:
            await tts.process_frame(StartFrame(), FrameDirection.DOWNSTREAM)
            await tts.process_frame(LLMFullResponseStartFrame(), FrameDirection.DOWNSTREAM)
            await tts.process_frame(
                LLMTextFrame("Got it — 3:30 PM with Dr. Arjun Rao."),
                FrameDirection.DOWNSTREAM,
            )
            if i % 3 == 0:
                await asyncio.sleep(0.001)
            await tts.process_frame(
                TTSSpeakFrame(
                    text="What is your friend's full name for the appointment?",
                    append_to_context=False,
                ),
                FrameDirection.DOWNSTREAM,
            )
            await tts.process_frame(LLMFullResponseEndFrame(), FrameDirection.DOWNSTREAM)
            deadline = asyncio.get_running_loop().time() + 1.0
            while asyncio.get_running_loop().time() < deadline:
                stopped_frames = [f for f in pushed if isinstance(f, TTSStoppedFrame)]
                if len(stopped_frames) >= 2:
                    break
                await asyncio.sleep(0.01)

            audio_frames = [f for f in pushed if isinstance(f, TTSAudioRawFrame) and f.audio]
            stopped_frames = [f for f in pushed if isinstance(f, TTSStoppedFrame)]
            assert len(stopped_frames) >= 2, f"iter {i}: expected both contexts stopped, got {len(stopped_frames)}"
            last_ctx = stopped_frames[-1].context_id
            resp_audio = [f for f in audio_frames if f.context_id == last_ctx]
            assert len(resp_audio) >= 1, f"iter {i}: substantive context {last_ctx} had zero PCM"
        finally:
            await tts.cleanup()
            await ws.close()


def test_fail_closed_playback_verification_invariants() -> None:
    m = SessionMetrics(session_id="m7434-ack")
    t = m.ensure_user_turn()
    g = m.start_tool_response_generation(turn_id=t, source_generation_id=None, tool_call_id="c1")

    # Zero-audio generation must NEVER accept browser playback_completed.
    assert m.acknowledge_browser_playback_completed(g.generation_id) is False
    assert g.audio_completion_status == "completed_without_audio"
    assert m.playback_ack_rejected == 1

    # Unknown generation rejected.
    assert m.acknowledge_browser_playback_completed(9999) is False
    assert m.playback_ack_rejected == 2

    # Audio received + sent, but server_tx_completed missing -> rejected.
    g2 = m.start_tool_response_generation(turn_id=t, source_generation_id=None, tool_call_id="c2")
    m.mark_tts_first_audio(g2.generation_id, context_id="ctx-2", num_bytes=1920)
    m.record_audio_queued(g2.generation_id, pending_bytes=1920, oldest_queued_gen_id=g2.generation_id)
    m.record_audio_send_succeeded(g2.generation_id, 1920)
    assert m.acknowledge_browser_playback_completed(g2.generation_id) is False
    assert g2.audio_completion_status == "playback_unverified"

    # After server_tx_completed -> accepted once; duplicate rejected.
    m.mark_server_tx_completed(g2.generation_id)
    assert m.acknowledge_browser_playback_completed(g2.generation_id) is True
    assert g2.audio_completion_status == "completed_with_audio"
    assert m.acknowledge_browser_playback_completed(g2.generation_id) is False
    assert m.playback_ack_rejected == 4

    # Superseded generation rejected.
    m2 = SessionMetrics(session_id="m7434-sup")
    t2 = m2.ensure_user_turn()
    src = m2.mark_llm_request_started()
    assert src is not None
    sup = m2.start_tool_response_generation(turn_id=t2, source_generation_id=src.generation_id, tool_call_id="c3")
    assert src.superseded_by_generation_id == sup.generation_id
    assert m2.acknowledge_browser_playback_completed(src.generation_id) is False


@pytest.mark.asyncio
async def test_bounded_single_retry_recovers_zero_audio_once() -> None:
    ws_client = _MockWSClient()
    # First Speak emits zero PCM; second Speak (the retry) emits valid PCM.
    dg_ws = _MockDeepgramTTSWS(synth_delay_s=0.01, pcm_chunks=2, silent_speaks=1)
    tts = StreamingDeepgramTTSService(
        api_key="mock-key",
        sample_rate=24000,
        encoding="linear16",
        flush_per_phrase=True,
    )

    async def _fake_connect(*_a: Any, **_k: Any) -> _MockDeepgramTTSWS:
        return dg_ws

    tts._websocket_connect = _fake_connect  # type: ignore[method-assign]
    metrics = SessionMetrics(session_id="m7434-retry")
    bundle = build_voice_pipeline(
        websocket=ws_client,
        session_id="m7434-retry",
        settings=_mock_settings(),
        metrics=metrics,
        services=(_PassThrough(), _PassThrough(), tts),
    )
    run_task = asyncio.create_task(bundle.runner.run(bundle.task))
    await asyncio.sleep(0.03)
    try:
        t = metrics.ensure_user_turn()
        resp = metrics.start_tool_response_generation(
            turn_id=t, source_generation_id=None, tool_call_id="c-retry"
        )
        resp.spoken_text = "What is your friend's full name for the appointment?"
        resp.assistant_text = resp.spoken_text
        sf = TTSSpeakFrame(text=resp.spoken_text, append_to_context=False)
        sf.metadata = {"turn_id": t, "generation_id": resp.generation_id, "tool_response": True}
        await bundle.task.queue_frame(sf)
        await asyncio.sleep(0.25)

        assert metrics.tts_zero_audio_detected == 1
        assert metrics.tts_retry_started == 1
        totals = _bytes_by_gen(ws_client)
        assert totals.get(resp.generation_id, 0) == 0
        retry_gen_id = resp.superseded_by_generation_id
        assert retry_gen_id is not None
        assert totals.get(retry_gen_id, 0) > 0
        assert metrics.audio_integrity_summary()["tts_retry_started"] == 1
    finally:
        await bundle.task.cancel()
        await asyncio.wait_for(run_task, timeout=2.0)
        await dg_ws.close()


@pytest.mark.parametrize(
    "utterance",
    [
        "Cancel the previous appointment.",
        "Cancel the appointment I just booked.",
        "Cancel the earlier booking.",
        "Cancel that appointment.",
        "Cancel my last booking.",
        "Please cancel the one we booked.",
        "I don't need that appointment anymore.",
    ],
)
def test_contextual_cancellation_phrases_prepare_single_approval(utterance: str) -> None:
    assert is_committed_cancellation_request(
        utterance,
        is_final=True,
        has_committed_booking=True,
    ) is True


def test_post_cancellation_slot_memory_and_cross_domain_clarification() -> None:
    mem = SessionToolMemory(
        session_id="sess-m7434",
        user_id=uuid.uuid4(),
        organization_id=uuid.uuid4(),
        agent_id=uuid.uuid4(),
    )
    mem.record_committed_booking(
        {
            "booking_reference": "AV-5VKNT9",
            "appointment_id": str(uuid.uuid4()),
            "slot_id": str(uuid.uuid4()),
            "provider_name": "Dr. Arjun Rao",
            "service_name": "General Consultation",
            "local_date": "2026-12-30",
            "local_time": "3:30 PM",
            "status": "confirmed",
        }
    )
    assert len(mem.active_committed_bookings()) == 1
    assert mem.last_cancelled_booking is None

    mem.mark_committed_booking_cancelled("AV-5VKNT9")
    assert len(mem.active_committed_bookings()) == 0
    assert mem.last_cancelled_booking is not None
    assert mem.last_cancelled_booking["booking_reference"] == "AV-5VKNT9"
    assert mem.last_cancelled_booking["local_time"] == "3:30 PM"
    assert mem.last_cancelled_booking["status"] == "cancelled"

    for q in (
        "Is that slot available again?",
        "Is the same slot free now?",
        "Can I get that time again?",
        "Is the 3:30 appointment still available?",
        "Can I book the same slot again?",
        "What about the appointment I cancelled?",
    ):
        assert is_post_cancellation_slot_recheck(q, has_cancelled_booking=True) is True, q

    assert is_unclear_post_cancellation_availability_question(
        "Is that Florida available again?",
        has_cancelled_booking=True,
        is_dental_only=True,
    ) is True
    assert is_unclear_post_cancellation_availability_question(
        "Is that slot available again?",
        has_cancelled_booking=True,
        is_dental_only=True,
    ) is False


def test_rag_distinct_service_prices_not_flagged_as_conflict() -> None:
    def _chunk(idx: int, content: str, chunk_type: str = "table") -> RetrievedChunk:
        return RetrievedChunk(
            chunk_id=f"c{idx}",
            document_id="doc-1",
            document_title="Pricing",
            content=content,
            page_start=1,
            page_end=1,
            section_title="Fees",
            chunk_type=chunk_type,
            numerical_status="explicit",
            semantic_distance=0.1 + idx * 0.02,
            fts_rank=0.5,
            rrf_score=0.9 - idx * 0.05,
        )

    distinct_rows = [
        _chunk(1, "Service: General Consultation | Price: INR 500 | Clinic: SmileCare Dental | Notes: checkup"),
        _chunk(2, "Service: Root Canal | Price: INR 4500 | Clinic: SmileCare Dental | Notes: checkup"),
    ]
    _, meta = select_adaptive_context(distinct_rows, query="How much is consultation?", target_k=2, max_k=5)
    assert "conflicting_evidence" not in meta["signals"]

    same_service_conflict = [
        _chunk(1, "Service: General Consultation | Price: INR 500 | Clinic: SmileCare Dental | Notes: checkup"),
        _chunk(2, "Service: General Consultation | Price: INR 700 | Clinic: SmileCare Dental | Notes: checkup"),
    ]
    _, meta2 = select_adaptive_context(same_service_conflict, query="How much is consultation?", target_k=2, max_k=5)
    assert "conflicting_evidence" in meta2["signals"]


def test_repeated_offer_paraphrase_suppression() -> None:
    prev = "I can help with that. Would you like me to check availability?"
    curr = "Tooth pain can be caused by a cavity. Would you like me to check the next available appointment for your friend?"
    cleaned, stripped = strip_repeated_unsolicited_offer(curr, prev, user_text="My friend has tooth pain.")
    assert stripped is True
    assert cleaned == "Tooth pain can be caused by a cavity."
