"""Explicit Pipecat FrameSerializer and generation-owned output transport.

Wire protocol (version 1.3.2):
- Inbound binary (client -> server): raw signed 16-bit little-endian mono PCM at 16,000 Hz
  (recommended 640 bytes / 20 ms).
- Outbound binary (server -> client): 4-byte unsigned uint32 big-endian ``generation_id``
  followed by raw signed 16-bit little-endian mono PCM at 24,000 Hz (no WAV header).
- Inbound text (JSON): ``{"type": "end_session"}`` or ``{"type": "playback_completed", "generation_id": N}``.
- Outbound text (JSON): allowlisted control events only
  (``session_ready``, ``transcript``, ``turn_started``, ``turn_completed``,
   ``interruption``, ``error``, ``session_end``).
"""

import json
import struct
import time
from collections import deque
from collections.abc import Callable
from typing import Any

from loguru import logger
from pipecat.frames.frames import (
    EndFrame,
    Frame,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    InputAudioRawFrame,
    InterruptionFrame,
    OutputAudioRawFrame,
    OutputTransportMessageFrame,
    OutputTransportMessageUrgentFrame,
    TTSStoppedFrame,
)
from pipecat.serializers.base_serializer import FrameSerializer
from pipecat.transports.websocket.fastapi import (
    FastAPIWebsocketClient,
    FastAPIWebsocketOutputTransport,
    FastAPIWebsocketParams,
    FastAPIWebsocketTransport,
)

from app.voice.protocol import (
    ALLOWED_SERVER_EVENTS,
    AUDIO_CHANNELS,
    AUDIO_FRAMING,
    AUDIO_HEADER_BYTES,
    AUDIO_IN_SAMPLE_RATE,
    AUDIO_OUT_SAMPLE_RATE,
    DEFAULT_MAX_MESSAGE_BYTES,
    PROTOCOL_VERSION,
    make_control_event,
)


class ProtocolError(ValueError):
    """Raised when a client sends an invalid binary or JSON WebSocket message."""


def pack_audio_envelope(generation_id: int, pcm: bytes) -> bytes:
    """Pack a 4-byte big-endian ``uint32`` generation header followed by PCM16 payload."""
    if not isinstance(generation_id, int) or generation_id <= 0 or generation_id > 0xFFFFFFFF:
        raise ValueError(f"Invalid generation_id for audio envelope: {generation_id!r}")
    return struct.pack(">I", generation_id) + pcm


def unpack_audio_envelope(payload: bytes) -> tuple[int, bytes]:
    """Unpack and validate a server-to-client framed binary audio payload."""
    if len(payload) < AUDIO_HEADER_BYTES:
        raise ProtocolError("Audio envelope shorter than 4-byte generation header.")
    (generation_id,) = struct.unpack(">I", payload[:AUDIO_HEADER_BYTES])
    if generation_id <= 0:
        raise ProtocolError("Audio envelope generation_id must be > 0.")
    pcm = payload[AUDIO_HEADER_BYTES:]
    if len(pcm) % 2 != 0:
        raise ProtocolError("PCM16 payload must have an even byte length.")
    return generation_id, pcm


class PCMWebSocketSerializer(FrameSerializer):
    """Serializes generation-tagged PCM16 audio and allowlisted JSON control events."""

    def __init__(
        self,
        *,
        session_id: str,
        max_message_bytes: int = DEFAULT_MAX_MESSAGE_BYTES,
        max_inbound_audio_bytes_per_sec: int = 64_000,
        audio_in_sample_rate: int = AUDIO_IN_SAMPLE_RATE,
        audio_out_sample_rate: int = AUDIO_OUT_SAMPLE_RATE,
        on_error: Callable[[str, str], None] | None = None,
        on_audio_sent: Callable[[int], None] | None = None,
        on_audio_serialized: Callable[[int, int], None] | None = None,
        on_stale_audio: Callable[[int | None, int, str], None] | None = None,
        is_generation_valid: Callable[[int], bool] | None = None,
        on_end_session: Callable[[], None] | None = None,
        on_playback_completed: Callable[[int], None] | None = None,
        on_playback_paused: Callable[[int, int | None], None] | None = None,
        on_playback_resumed: Callable[[int, int | None], None] | None = None,
        on_playback_cleared: Callable[[int, int | None], None] | None = None,
        audio_diagnostics: Any = None,
    ) -> None:
        super().__init__(
            params=FrameSerializer.InputParams(
                ignore_rtvi_messages=True,
                audio_in_sample_rate=audio_in_sample_rate,
                audio_out_sample_rate=audio_out_sample_rate,
            )
        )
        self._session_id = session_id
        self._max_message_bytes = max_message_bytes
        self._max_inbound_audio_bytes_per_sec = max(8_000, int(max_inbound_audio_bytes_per_sec))
        self._audio_rate_window_start = time.monotonic()
        self._audio_rate_bytes = 0
        self._audio_in_sample_rate = audio_in_sample_rate
        self._audio_out_sample_rate = audio_out_sample_rate
        self._on_error = on_error
        self._on_audio_sent = on_audio_sent
        self._on_audio_serialized = on_audio_serialized
        self._on_stale_audio = on_stale_audio
        self._is_generation_valid = is_generation_valid
        self._on_end_session = on_end_session
        self._on_playback_completed = on_playback_completed
        self._on_playback_paused = on_playback_paused
        self._on_playback_resumed = on_playback_resumed
        self._on_playback_cleared = on_playback_cleared
        self._audio_diagnostics = audio_diagnostics

    async def serialize(self, frame: Frame) -> list[str | bytes]:
        """Convert allowlisted outbound Pipecat frames to framed PCM bytes or JSON text."""
        if self.should_ignore_frame(frame):
            return []

        if isinstance(frame, OutputAudioRawFrame):
            if not frame.audio:
                return []
            gen_id = (
                frame.metadata.get("generation_id")
                if isinstance(frame.metadata, dict)
                else None
            )
            if not isinstance(gen_id, int) or gen_id <= 0:
                if self._on_stale_audio is not None:
                    self._on_stale_audio(None, len(frame.audio), "missing_generation_id")
                return []
            if self._is_generation_valid is not None and not self._is_generation_valid(gen_id):
                if self._on_stale_audio is not None:
                    self._on_stale_audio(gen_id, len(frame.audio), "cancelled_generation")
                return []

            if frame.sample_rate != self._audio_out_sample_rate:
                audio = await self._resample_audio_out(frame)
            else:
                audio = frame.audio
            if self._on_audio_serialized is not None:
                self._on_audio_serialized(gen_id, len(audio))
            if self._on_audio_sent is not None:
                self._on_audio_sent(len(audio))
            return [pack_audio_envelope(gen_id, audio)]

        if isinstance(frame, (OutputTransportMessageFrame, OutputTransportMessageUrgentFrame)):
            message = frame.message
            if isinstance(message, dict) and message.get("type") in ALLOWED_SERVER_EVENTS:
                return [json.dumps(message, separators=(",", ":"))]
            return []

        # Suppress all internal Pipecat frames.
        return []

    async def deserialize(self, data: str | bytes) -> list[Frame]:
        """Validate and convert inbound WebSocket payloads to Pipecat frames."""
        if isinstance(data, bytes):
            if len(data) == 0:
                self._report_error("invalid_audio", "Empty PCM payload rejected.")
                return []
            if len(data) > self._max_message_bytes:
                self._report_error("message_too_large", "Inbound audio frame exceeds size limit.")
                return []
            if len(data) % 2 != 0:
                self._report_error("invalid_audio", "PCM16 payload must have an even byte length.")
                return []
            now = time.monotonic()
            if (now - self._audio_rate_window_start) >= 1.0:
                self._audio_rate_window_start = now
                self._audio_rate_bytes = 0
            self._audio_rate_bytes += len(data)
            if self._audio_rate_bytes > self._max_inbound_audio_bytes_per_sec:
                if self._audio_diagnostics is not None:
                    self._audio_diagnostics.record_drop()
                return []
            if self._audio_diagnostics is not None:
                self._audio_diagnostics.record_frame(data, sample_rate=self._audio_in_sample_rate)
            return [
                InputAudioRawFrame(
                    audio=data,
                    sample_rate=self._audio_in_sample_rate,
                    num_channels=AUDIO_CHANNELS,
                )
            ]

        if isinstance(data, str):
            raw = data.encode("utf-8")
            if len(raw) > self._max_message_bytes:
                self._report_error("message_too_large", "Inbound control message exceeds size limit.")
                return []
            try:
                payload = json.loads(data)
            except json.JSONDecodeError:
                self._report_error("invalid_json", "Malformed JSON control message.")
                return []

            if not isinstance(payload, dict):
                self._report_error("invalid_message", "JSON control message must be an object.")
                return []

            msg_type = payload.get("type")
            if msg_type == "end_session":
                if self._on_end_session is not None:
                    self._on_end_session()
                    return []
                return [EndFrame()]
            if msg_type == "playback_completed":
                gen_id = payload.get("generation_id")
                if isinstance(gen_id, int) and not isinstance(gen_id, bool) and gen_id > 0:
                    if self._on_playback_completed is not None:
                        self._on_playback_completed(gen_id)
                return []
            if msg_type in ("playback_paused", "playback_resumed", "playback_cleared"):
                gen_id = payload.get("generation_id")
                raw_cand = payload.get("candidate_id")
                cand_id = (
                    raw_cand
                    if isinstance(raw_cand, int) and not isinstance(raw_cand, bool) and raw_cand > 0
                    else None
                )
                if isinstance(gen_id, int) and not isinstance(gen_id, bool) and gen_id > 0:
                    cb = {
                        "playback_paused": self._on_playback_paused,
                        "playback_resumed": self._on_playback_resumed,
                        "playback_cleared": self._on_playback_cleared,
                    }[msg_type]
                    if cb is not None:
                        cb(gen_id, cand_id)
                return []

            self._report_error("unsupported_message", "Unsupported control message type.")
            return []

        self._report_error("invalid_message", "Unsupported WebSocket message type.")
        return []

    def _report_error(self, code: str, message: str) -> None:
        if self._on_error is not None:
            self._on_error(code, message)


class GenerationOwnedOutputTransport(FastAPIWebsocketOutputTransport):
    """Preserves ``generation_id`` across Pipecat audio rechunking and WebSocket writes.

    Pipecat 1.19.0's ``BaseOutputTransport.MediaSender.handle_audio_frame()`` and
    ``FastAPIWebsocketOutputTransport._write_audio_frame()`` both construct fresh
    ``OutputAudioRawFrame`` instances that drop ``frame.metadata``. This subclass
    rechunks per-generation without mixing two generations in one envelope, discards
    stale/unattributed audio immediately, and reports ``on_audio_send_succeeded``
    only after ``websocket.send_bytes()`` completes without error.
    """

    def __init__(
        self,
        transport: FastAPIWebsocketTransport,
        client: FastAPIWebsocketClient,
        params: FastAPIWebsocketParams,
        *,
        is_generation_valid: Callable[[int], bool] | None = None,
        on_audio_queued: Callable[[int, int, int | None], None] | None = None,
        on_audio_dequeued: Callable[[int, float | None, int | None], None] | None = None,
        on_audio_send_succeeded: Callable[[int, int], None] | None = None,
        on_server_tx_completed: Callable[[int], None] | None = None,
        on_stale_audio: Callable[[int | None, int, str], None] | None = None,
        on_flush_stale_summaries: Callable[[], None] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(transport, client, params, **kwargs)
        self._is_generation_valid = is_generation_valid
        self._on_audio_queued = on_audio_queued
        self._on_audio_dequeued = on_audio_dequeued
        self._on_audio_send_succeeded = on_audio_send_succeeded
        self._on_server_tx_completed = on_server_tx_completed
        self._on_stale_audio = on_stale_audio
        self._on_flush_stale_summaries = on_flush_stale_summaries
        self._gen_buffer = bytearray()
        self._gen_buffer_id: int | None = None
        self._gen_buffer_channels: int = params.audio_out_channels
        self._pending_queue_items: deque[tuple[int, int, float]] = deque()
        self._current_tx_gen_id: int | None = None

    def _is_valid(self, gen_id: Any) -> bool:
        if not isinstance(gen_id, int) or gen_id <= 0:
            return False
        if self._is_generation_valid is None:
            return True
        return self._is_generation_valid(gen_id)

    def _clear_gen_buffer(self) -> None:
        self._gen_buffer.clear()
        self._gen_buffer_id = None

    def _enqueue_tracked_chunk(self, sender: Any, chunk: OutputAudioRawFrame, gen_id: int) -> tuple[int, int | None]:
        now = time.perf_counter()
        self._pending_queue_items.append((gen_id, len(chunk.audio), now))
        pending_bytes = sum(nb for _, nb, _ in self._pending_queue_items)
        oldest_gen = self._pending_queue_items[0][0] if self._pending_queue_items else gen_id
        chunk.metadata = {
            "generation_id": gen_id,
            "enqueued_at": now,
        }
        return pending_bytes, oldest_gen

    async def _flush_gen_buffer(self, sender: Any) -> None:
        if not self._gen_buffer:
            self._gen_buffer_id = None
            return
        gen_id = self._gen_buffer_id
        data = bytes(self._gen_buffer)
        self._clear_gen_buffer()
        if not self._is_valid(gen_id):
            if self._on_stale_audio is not None:
                self._on_stale_audio(
                    gen_id if isinstance(gen_id, int) else None,
                    len(data),
                    "cancelled_before_flush",
                )
            return
        assert isinstance(gen_id, int)
        chunk = OutputAudioRawFrame(
            audio=data,
            sample_rate=self.sample_rate,
            num_channels=self._gen_buffer_channels,
        )
        chunk.transport_destination = sender._destination
        pending_bytes, oldest_gen = self._enqueue_tracked_chunk(sender, chunk, gen_id)
        if self._on_audio_queued is not None:
            self._on_audio_queued(gen_id, pending_bytes, oldest_gen)
        await sender._audio_queue.put(chunk)

    async def _handle_frame(self, frame: Frame) -> None:
        sender = self._media_sender(frame)
        if not sender:
            return

        if isinstance(frame, InterruptionFrame):
            self._clear_gen_buffer()
            self._pending_queue_items.clear()
            self._current_tx_gen_id = None
            self._next_send_time = 0
            if self._on_flush_stale_summaries is not None:
                self._on_flush_stale_summaries()
            await sender.handle_interruptions(frame)
            return

        if isinstance(frame, OutputAudioRawFrame):
            if not self._params.audio_out_enabled:
                return
            gen_id = (
                frame.metadata.get("generation_id")
                if isinstance(frame.metadata, dict)
                else None
            )
            if not self._is_valid(gen_id):
                if self._on_stale_audio is not None:
                    self._on_stale_audio(
                        gen_id if isinstance(gen_id, int) else None,
                        len(frame.audio),
                        "stale_at_output_transport",
                    )
                return
            assert isinstance(gen_id, int)

            if self._gen_buffer_id is not None and self._gen_buffer_id != gen_id:
                await self._flush_gen_buffer(sender)

            audio = frame.audio
            if frame.sample_rate != self.sample_rate:
                audio = await sender._resample(frame)

            self._gen_buffer_id = gen_id
            self._gen_buffer_channels = frame.num_channels
            self._gen_buffer.extend(audio)
            chunk_size = self.audio_chunk_size
            while len(self._gen_buffer) >= chunk_size:
                payload = bytes(self._gen_buffer[:chunk_size])
                del self._gen_buffer[:chunk_size]
                chunk = OutputAudioRawFrame(
                    audio=payload,
                    sample_rate=self.sample_rate,
                    num_channels=frame.num_channels,
                )
                chunk.transport_destination = sender._destination
                pending_bytes, oldest_gen = self._enqueue_tracked_chunk(sender, chunk, gen_id)
                if self._on_audio_queued is not None:
                    self._on_audio_queued(gen_id, pending_bytes, oldest_gen)
                await sender._audio_queue.put(chunk)
            return

        if isinstance(frame, (FunctionCallInProgressFrame, FunctionCallResultFrame)):
            # Bypass paced audio queue so assistant_aggregator triggers LLM continuation
            # immediately while any acknowledgement finishes playing in FIFO order.
            await self.push_frame(frame)
            return

        if isinstance(frame, TTSStoppedFrame):
            await self._flush_gen_buffer(sender)
            await sender.handle_tts_stopped(frame)
            return

        await super()._handle_frame(frame)

    async def write_frame(self, frame: Frame) -> bool:
        if isinstance(frame, (OutputTransportMessageFrame, OutputTransportMessageUrgentFrame)):
            msg = frame.message
            if isinstance(msg, dict) and msg.get("type") == "turn_completed":
                gen_id = msg.get("generation_id")
                if isinstance(gen_id, int) and not self._is_valid(gen_id):
                    return False
                ok = await self._send_frame(frame)
                if ok and isinstance(gen_id, int) and self._on_server_tx_completed is not None:
                    self._on_server_tx_completed(gen_id)
                return ok
        return await super().write_frame(frame)

    async def _write_audio_frame(self, frame: OutputAudioRawFrame) -> bool:
        """Preserve ``generation_id`` metadata, reset stale pacing clock across generations, and confirm send."""
        if self._client.is_closing or not self._client.is_connected:
            return False

        meta = frame.metadata if isinstance(frame.metadata, dict) else {}
        gen_id = meta.get("generation_id")
        enqueued_at = meta.get("enqueued_at")
        if self._pending_queue_items and self._pending_queue_items[0][0] == gen_id:
            self._pending_queue_items.popleft()

        if not self._is_valid(gen_id):
            # Ignore Pipecat's zero-filled post-TTS trailing silence frame without
            # counting it as a stale audio rejection.
            if gen_id is None and frame.audio and not any(frame.audio):
                return False
            if self._on_stale_audio is not None:
                self._on_stale_audio(
                    gen_id if isinstance(gen_id, int) else None,
                    len(frame.audio),
                    "stale_before_ws_write",
                )
            return False
        assert isinstance(gen_id, int)

        # Transitioning to a new generation: reset pacing clock so stale sleep
        # debt from a prior turn never delays the first chunk of a new reply.
        if self._current_tx_gen_id != gen_id:
            if self._on_flush_stale_summaries is not None:
                self._on_flush_stale_summaries()
            self._next_send_time = 0
            self._current_tx_gen_id = gen_id

        queue_wait_ms = (
            (time.perf_counter() - enqueued_at) * 1000.0
            if isinstance(enqueued_at, float)
            else None
        )
        if self._on_audio_dequeued is not None:
            self._on_audio_dequeued(gen_id, queue_wait_ms, self._current_tx_gen_id)

        wrapped = OutputAudioRawFrame(
            audio=frame.audio,
            sample_rate=self.sample_rate,
            num_channels=self._params.audio_out_channels,
        )
        wrapped.metadata = {"generation_id": gen_id}

        if not self._params.serializer:
            return False

        try:
            payloads = await self._params.serializer.serialize(wrapped)
        except Exception as exc:
            logger.error(f"{self} exception serializing audio: {type(exc).__name__}")
            return False

        if not payloads:
            return False

        sent_ok = True
        for payload in payloads:
            if not self._is_valid(gen_id):
                if self._on_stale_audio is not None:
                    self._on_stale_audio(
                        gen_id if isinstance(gen_id, int) else None,
                        len(frame.audio),
                        "stale_after_serialize",
                    )
                return False
            try:
                if self._client._can_send():
                    if isinstance(payload, bytes):
                        await self._client._websocket.send_bytes(payload)
                        if self._on_audio_send_succeeded is not None:
                            self._on_audio_send_succeeded(gen_id, len(frame.audio))
                    else:
                        await self._client._websocket.send_text(payload)
                else:
                    sent_ok = False
            except Exception as exc:
                logger.warning(f"{self} exception sending audio: {type(exc).__name__}")
                sent_ok = False

        if sent_ok:
            await self._write_audio_sleep()
        return sent_ok


class GenerationOwnedWebsocketTransport(FastAPIWebsocketTransport):
    """FastAPIWebsocketTransport variant using ``GenerationOwnedOutputTransport``."""

    def __init__(
        self,
        websocket: Any,
        params: FastAPIWebsocketParams,
        *,
        is_generation_valid: Callable[[int], bool] | None = None,
        on_audio_queued: Callable[[int, int, int | None], None] | None = None,
        on_audio_dequeued: Callable[[int, float | None, int | None], None] | None = None,
        on_audio_send_succeeded: Callable[[int, int], None] | None = None,
        on_server_tx_completed: Callable[[int], None] | None = None,
        on_stale_audio: Callable[[int | None, int, str], None] | None = None,
        on_flush_stale_summaries: Callable[[], None] | None = None,
        input_name: str | None = None,
        output_name: str | None = None,
    ) -> None:
        super().__init__(
            websocket=websocket,
            params=params,
            input_name=input_name,
            output_name=output_name,
        )
        # Defer WS close so voice.py sends session_end after releasing capacity.
        async def _defer_ws_close() -> None:
            return None

        self._client.disconnect = _defer_ws_close  # type: ignore[method-assign]
        self._output = GenerationOwnedOutputTransport(
            self,
            self._client,
            self._params,
            is_generation_valid=is_generation_valid,
            on_audio_queued=on_audio_queued,
            on_audio_dequeued=on_audio_dequeued,
            on_audio_send_succeeded=on_audio_send_succeeded,
            on_server_tx_completed=on_server_tx_completed,
            on_stale_audio=on_stale_audio,
            on_flush_stale_summaries=on_flush_stale_summaries,
            name=self._output_name,
        )
