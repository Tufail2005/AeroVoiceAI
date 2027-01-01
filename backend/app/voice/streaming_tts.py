"""Incremental phrase-level Deepgram WebSocket TTS streaming.

Avoids waiting for full LLM completion before starting synthesis while never
splitting currency amounts, appointment times, phone numbers, dates, or
common abbreviations.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections import deque
from collections.abc import AsyncGenerator, AsyncIterator
from dataclasses import dataclass
from typing import Any, Literal

from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    TTSAudioRawFrame,
    TTSStoppedFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.deepgram.tts import DeepgramTTSService
from pipecat.services.tts_service import TTSService
from pipecat.utils.text.base_text_aggregator import Aggregation, BaseTextAggregator, TextType
from websockets.protocol import State

logger = logging.getLogger(__name__)

DEEPGRAM_MAX_FLUSHES_PER_WINDOW = 20
DEEPGRAM_FLUSH_WINDOW_SECONDS = 60.0
DEFAULT_RESERVED_FINAL_FLUSHES = 4

_ABBREVIATIONS = frozenset(
    {
        "dr",
        "mr",
        "mrs",
        "ms",
        "prof",
        "st",
        "jr",
        "sr",
        "rs",
        "e.g",
        "i.e",
        "etc",
        "vs",
        "no",
        "approx",
        "a.m",
        "p.m",
        "am",
        "pm",
        "jan",
        "feb",
        "mar",
        "apr",
        "jun",
        "jul",
        "aug",
        "sep",
        "sept",
        "oct",
        "nov",
        "dec",
    }
)

# Sentence-ending punctuation followed by whitespace (never inside 1,500.00 / Dr. / p.m.)
_SENTENCE_END_RE = re.compile(r"([.!?]+)(?=\s|$)")
# Natural clause boundary followed by whitespace.
_CLAUSE_END_RE = re.compile(r"([,;:\u2014]+)(?=\s)")


def _is_unsafe_period_split(text: str, dot_end: int) -> bool:
    """Return True if a period at ``dot_end`` belongs to an abbreviation, number, or time."""
    prefix = text[:dot_end].rstrip()
    # Decimal / currency / version number (e.g., 1,500.50, ₹1.5)
    before = text[: dot_end - 1]
    after = text[dot_end:]
    if before and before[-1].isdigit() and after and after[0].isdigit():
        return True
    # Extract last word token before the period.
    m = re.search(r"([A-Za-z.]+)$", prefix[:-1] if prefix.endswith(".") else prefix)
    if m:
        token = m.group(1).lower().strip(".")
        if token in _ABBREVIATIONS or len(token) == 1:
            return True
    # Check "a.m." / "p.m." partial tokens
    tail_low = prefix.lower()
    if tail_low.endswith(("a.m.", "p.m.", "e.g.", "i.e.", "u.s.")):
        return True
    return False


def _is_unsafe_clause_split(text: str, punct_end: int) -> bool:
    """Return True if ``,``/``:``/``;`` is inside a currency amount, time, phone number, or date."""
    if punct_end <= 0:
        return True
    punct = text[punct_end - 1]
    before = text[: punct_end - 1]
    after = text[punct_end:]
    # Currency comma (1,500) or appointment time colon (2:30)
    if punct in (",", ":") and before and before[-1].isdigit() and after and after[0].isdigit():
        return True
    # Avoid breaking phone numbers like "+91 98765, 43210"
    if re.search(r"\d{3,}$", before.rstrip()) and re.match(r"^\s*\d{2,}", after):
        return True
    return False


def find_safe_phrase_boundary(
    buffer: str,
    *,
    min_clause_words: int = 5,
    min_clause_chars: int = 24,
) -> int | None:
    """Return the split index (exclusive) for the earliest safe speakable phrase, or ``None``.

    Prefers complete sentences (`.`, `!`, `?`). If a sentence is still streaming,
    allows flushing at a natural clause boundary (`,`, `;`, `:`, `—`) once at least
    ``min_clause_words`` and ``min_clause_chars`` are buffered so TTS starts promptly.
    """
    if not buffer or not buffer.strip():
        return None

    # 1. Complete sentence boundary (require trailing whitespace so streaming decimals/abbrevs finish).
    for m in _SENTENCE_END_RE.finditer(buffer):
        end = m.end()
        if end >= len(buffer):
            # Wait for one more char unless the buffer is already a substantial sentence.
            if len(buffer.strip()) < min_clause_chars:
                continue
            if buffer[m.start() : m.end()] == "." and _is_unsafe_period_split(buffer, end):
                continue
            return end
        if "." in m.group(1) and _is_unsafe_period_split(buffer, end):
            continue
        return end

    # 2. Natural clause boundary once enough words/chars are buffered.
    for m in _CLAUSE_END_RE.finditer(buffer):
        end = m.end()
        if _is_unsafe_clause_split(buffer, end):
            continue
        candidate = buffer[:end].strip()
        if len(candidate) >= min_clause_chars and len(candidate.split()) >= min_clause_words:
            # Don't split right before an abbreviation tail or hanging currency symbol.
            if re.search(r"(?:₹|\$|€|£|Rs\.?|Dr\.?|Mr\.?|Ms\.?)\s*$", candidate, re.IGNORECASE):
                continue
            return end

    return None


class PhraseStreamAggregator(BaseTextAggregator):
    """Pipecat ``BaseTextAggregator`` that emits safe speakable phrases incrementally."""

    def __init__(
        self,
        *,
        aggregation_type: TextType = TextType.SENTENCE,
        language: str | None = None,
        min_clause_words: int = 5,
        min_clause_chars: int = 24,
    ) -> None:
        super().__init__(aggregation_type=aggregation_type, language=language)
        self._buffer = ""
        self._min_clause_words = min_clause_words
        self._min_clause_chars = min_clause_chars

    @property
    def text(self) -> Aggregation:
        return Aggregation(text=self._buffer.strip(), type=TextType.SENTENCE)

    async def aggregate(self, text: str) -> AsyncIterator[Aggregation]:
        if not text:
            return
        self._buffer += text
        while True:
            split_at = find_safe_phrase_boundary(
                self._buffer,
                min_clause_words=self._min_clause_words,
                min_clause_chars=self._min_clause_chars,
            )
            if split_at is None:
                break
            phrase = self._buffer[:split_at].strip()
            self._buffer = self._buffer[split_at:].lstrip()
            if phrase:
                yield Aggregation(text=phrase, type=TextType.SENTENCE)

    async def flush(self) -> Aggregation | None:
        remaining = self._buffer.strip()
        self._buffer = ""
        if not remaining:
            return None
        return Aggregation(text=remaining, type=TextType.SENTENCE)

    async def handle_interruption(self) -> None:
        self._buffer = ""

    async def reset(self) -> None:
        self._buffer = ""


@dataclass
class _PendingFlush:
    context_id: str | None
    is_final: bool
    stale: bool = False


class FlushBudget:
    """Per-connection rolling window budget for Deepgram TTS ``Flush`` messages.

    Deepgram enforces at most 20 ``Flush`` messages per 60 seconds per WebSocket.
    ``early`` flushes stop once only ``reserve_for_final`` slots remain so
    end-of-response and error flushes always retain capacity.
    """

    def __init__(
        self,
        *,
        max_flushes: int = DEEPGRAM_MAX_FLUSHES_PER_WINDOW,
        window_seconds: float = DEEPGRAM_FLUSH_WINDOW_SECONDS,
        reserve_for_final: int = DEFAULT_RESERVED_FINAL_FLUSHES,
        clock: Any = time.monotonic,
    ) -> None:
        self.max_flushes = max(1, int(max_flushes))
        self.window_seconds = float(window_seconds)
        self.reserve_for_final = max(0, min(int(reserve_for_final), self.max_flushes - 1))
        self._clock = clock
        self._timestamps: deque[float] = deque()

    def _prune(self, now: float) -> None:
        cutoff = now - self.window_seconds
        while self._timestamps and self._timestamps[0] <= cutoff:
            self._timestamps.popleft()

    def count_in_window(self) -> int:
        self._prune(self._clock())
        return len(self._timestamps)

    def remaining(self, priority: Literal["early", "final", "critical"] = "final") -> int:
        used = self.count_in_window()
        limit = self.max_flushes - self.reserve_for_final if priority == "early" else self.max_flushes
        return max(0, limit - used)

    def seconds_until_available(self) -> float:
        now = self._clock()
        self._prune(now)
        if len(self._timestamps) < self.max_flushes:
            return 0.0
        return max(0.0, (self._timestamps[0] + self.window_seconds) - now)

    def try_acquire(self, priority: Literal["early", "final", "critical"] = "early") -> bool:
        now = self._clock()
        self._prune(now)
        limit = self.max_flushes - self.reserve_for_final if priority == "early" else self.max_flushes
        if len(self._timestamps) >= limit:
            return False
        self._timestamps.append(now)
        return True

    def reset(self) -> None:
        self._timestamps.clear()


class StreamingDeepgramTTSService(DeepgramTTSService):
    """Deepgram WebSocket TTS with bounded early phrase flushing and FIFO ack tracking.

    Pipecat's stock ``DeepgramTTSService`` withholds ``Flush`` until the entire
    LLM response finishes (multi-second first-audio stall), and its
    ``_receive_messages`` emits ``TTSStoppedFrame`` + removes the audio context
    on *every* ``Flushed`` ack. This subclass:
      - Sends at most one ``early`` flush per turn for the first speakable phrase,
        leaving subsequent phrases aggregated for audio quality and budget safety.
      - Deduplicates redundant end-of-response flushes when no new ``Speak`` text
        was sent after the previous flush (promoting the queued ack to final).
      - Enforces a shared per-connection rolling 20-flush / 60s budget with
        reserved capacity for final/error completion and a bounded deferred retry
        instead of indefinite silence or uncontrolled reconnection.
      - Tracks queued ``Flush`` messages FIFO so intermediate ``Flushed`` acks
        never prematurely complete a generation or drop FIFO ownership, and
        interrupted ``Clear`` acks discard stale entries cleanly.
    """

    def __init__(
        self,
        *,
        flush_per_phrase: bool = True,
        max_flushes_per_window: int = DEEPGRAM_MAX_FLUSHES_PER_WINDOW,
        flush_window_seconds: float = DEEPGRAM_FLUSH_WINDOW_SECONDS,
        reserve_for_final_flushes: int = DEFAULT_RESERVED_FINAL_FLUSHES,
        min_clause_words: int = 5,
        min_clause_chars: int = 24,
        on_tts_submit: Any | None = None,
        clock: Any = time.monotonic,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._flush_per_phrase = flush_per_phrase
        self._on_tts_submit = on_tts_submit
        self._flush_budget = FlushBudget(
            max_flushes=max_flushes_per_window,
            window_seconds=flush_window_seconds,
            reserve_for_final=reserve_for_final_flushes,
            clock=clock,
        )
        self._pending_flushes: deque[_PendingFlush] = deque()
        self._early_flush_sent_contexts: set[str] = set()
        self._pending_speak_since_flush: bool = False
        self._unflushed_context_id: str | None = None
        self._deferred_flush_task: asyncio.Task[None] | None = None
        self._deferred_flush_context_id: str | None = None
        # Counters for diagnostics / verification
        self.flushes_sent: int = 0
        self.flushes_skipped_duplicate: int = 0
        self.flushes_deferred_budget: int = 0
        self.flushes_exhausted: int = 0
        self.flushed_acks_intermediate: int = 0
        self.flushed_acks_final: int = 0
        self.flushed_acks_stale: int = 0
        # Preserve the language initialized by DeepgramTTSService's default aggregator.
        parent_agg = getattr(self, "_text_aggregator", None)
        parent_language = getattr(parent_agg, "language", None)
        self._text_aggregator = PhraseStreamAggregator(
            aggregation_type=TextType.SENTENCE,
            language=parent_language,
            min_clause_words=min_clause_words,
            min_clause_chars=min_clause_chars,
        )

    def flush_stats(self) -> dict[str, int]:
        return {
            "in_window": self._flush_budget.count_in_window(),
            "max_per_window": self._flush_budget.max_flushes,
            "flushes_sent": self.flushes_sent,
            "flushes_skipped_duplicate": self.flushes_skipped_duplicate,
            "flushes_deferred_budget": self.flushes_deferred_budget,
            "flushes_exhausted": self.flushes_exhausted,
            "flushed_acks_intermediate": self.flushed_acks_intermediate,
            "flushed_acks_final": self.flushed_acks_final,
            "flushed_acks_stale": self.flushed_acks_stale,
            "pending_flushes": len(self._pending_flushes),
        }

    def _cancel_deferred_flush(self) -> None:
        if self._deferred_flush_task and not self._deferred_flush_task.done():
            self._deferred_flush_task.cancel()
        self._deferred_flush_task = None
        self._deferred_flush_context_id = None

    def _reset_connection_flush_state(self) -> None:
        self._cancel_deferred_flush()
        self._flush_budget.reset()
        self._pending_flushes.clear()
        self._early_flush_sent_contexts.clear()
        self._pending_speak_since_flush = False
        self._unflushed_context_id = None

    async def _connect_websocket(self):
        await super()._connect_websocket()
        if self._websocket is not None:
            self._reset_connection_flush_state()

    async def _disconnect_websocket(self):
        self._reset_connection_flush_state()
        await super()._disconnect_websocket()

    async def _send_flush_now(
        self,
        context_id: str | None,
        *,
        is_final: bool,
        priority: Literal["early", "final", "critical"],
    ) -> bool:
        if not self._websocket:
            return False
        if not self._flush_budget.try_acquire(priority=priority):
            if priority == "early":
                self.flushes_deferred_budget += 1
            else:
                self.flushes_exhausted += 1
            return False
        await self._websocket.send(json.dumps({"type": "Flush"}))
        self._pending_flushes.append(_PendingFlush(context_id=context_id, is_final=is_final))
        self._pending_speak_since_flush = False
        self.flushes_sent += 1
        return True

    def _promote_last_pending_flush_to_final(self, context_id: str | None) -> bool:
        for pf in reversed(self._pending_flushes):
            if not pf.stale and pf.context_id == context_id:
                pf.is_final = True
                return True
        return False

    def _schedule_deferred_flush(self, context_id: str | None) -> None:
        if self._deferred_flush_task and not self._deferred_flush_task.done():
            return
        delay = max(0.05, self._flush_budget.seconds_until_available() + 0.05)
        self._deferred_flush_context_id = context_id
        logger.warning(
            "Deepgram TTS flush budget exhausted (%d/%d in %.0fs); deferring final flush by %.2fs",
            self._flush_budget.count_in_window(),
            self._flush_budget.max_flushes,
            self._flush_budget.window_seconds,
            delay,
        )

        async def _run_deferred() -> None:
            try:
                await asyncio.sleep(delay)
                target = self._deferred_flush_context_id
                self._deferred_flush_task = None
                self._deferred_flush_context_id = None
                if not self._websocket or not self._pending_speak_since_flush:
                    return
                await self._send_flush_now(target, is_final=True, priority="final")
            except asyncio.CancelledError:
                return
            except Exception as e:
                logger.warning("Deferred Deepgram TTS flush failed: %s", e)

        self._deferred_flush_task = asyncio.create_task(_run_deferred())

    async def queue_frame(
        self,
        frame: Frame,
        direction: FrameDirection = FrameDirection.DOWNSTREAM,
        callback: Any = None,
    ) -> None:
        if (
            direction == FrameDirection.DOWNSTREAM
            and isinstance(frame, (FunctionCallInProgressFrame, FunctionCallResultFrame))
        ):
            if self._cancelling:
                return
            # Bypass FrameProcessor.__process_queue because DeepgramTTSService sets
            # pause_frame_processing=True and TTSService._handle_tts_speak() clears
            # __process_event while an ack audio context is open.
            await self.push_frame(frame, direction)
            if callback is not None:
                await callback(self, frame, direction)
            return
        await super().queue_frame(frame, direction, callback)

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        if (
            direction == FrameDirection.DOWNSTREAM
            and isinstance(frame, (FunctionCallInProgressFrame, FunctionCallResultFrame))
        ):
            # Bypass TTSService._audio_context_manager so tool continuation starts
            # immediately while any slow-tool acknowledgement plays in FIFO order.
            await super(TTSService, self).process_frame(frame, direction)
            await self.push_frame(frame, direction)
            return
        await super().process_frame(frame, direction)

    async def flush_audio(self, context_id: str | None = None):
        """Send a final ``Flush`` only if unflushed text exists and budget allows."""
        if not self._websocket:
            return
        # If flushing an earlier context after a newer context already sent Speak,
        # only promote/close that earlier context's FIFO entry without touching the
        # newer context's pending_speak flag.
        if (
            context_id
            and self._unflushed_context_id
            and context_id != self._unflushed_context_id
        ):
            self.flushes_skipped_duplicate += 1
            if not self._promote_last_pending_flush_to_final(context_id):
                if self.audio_context_available(context_id):
                    await self.append_to_audio_context(context_id, TTSStoppedFrame(context_id=context_id))
                    await self.remove_audio_context(context_id)
            return

        ctx = context_id or self._unflushed_context_id or self.get_active_audio_context_id()
        if not self._pending_speak_since_flush:
            self.flushes_skipped_duplicate += 1
            if not self._promote_last_pending_flush_to_final(ctx):
                # Intermediate flush ack already arrived with no subsequent Speak;
                # close the local audio context without sending a duplicate Flush.
                if ctx and self.audio_context_available(ctx):
                    await self.append_to_audio_context(ctx, TTSStoppedFrame(context_id=ctx))
                    await self.remove_audio_context(ctx)
            return

        try:
            sent = await self._send_flush_now(ctx, is_final=True, priority="final")
            if not sent:
                self._schedule_deferred_flush(ctx)
        except Exception as e:
            logger.error("%s error sending Flush message: %s", self, e)

    async def on_audio_context_interrupted(self, context_id: str):
        self._cancel_deferred_flush()
        for pf in self._pending_flushes:
            if pf.context_id == context_id:
                pf.is_final = False
                pf.stale = True
        if self._unflushed_context_id == context_id:
            self._pending_speak_since_flush = False
            self._unflushed_context_id = None
        await super().on_audio_context_interrupted(context_id)

    async def _receive_messages(self):
        """Receive Deepgram messages with FIFO ``Flushed`` ack and PCM ownership."""
        async for message in self._get_websocket():
            if isinstance(message, bytes):
                # Deepgram emits PCM strictly FIFO per queued Speak/Flush, so the
                # oldest pending flush entry owns incoming bytes even when a prior
                # context is still awaiting its Flushed ack (M7.4.3.4 P0 fix).
                ctx_id: str | None = None
                if self._pending_flushes:
                    ctx_id = self._pending_flushes[0].context_id
                if not ctx_id and self._unflushed_context_id:
                    ctx_id = self._unflushed_context_id
                if not ctx_id:
                    ctx_id = self.get_active_audio_context_id()
                frame = TTSAudioRawFrame(message, self.sample_rate, 1, context_id=ctx_id)
                await self.append_to_audio_context(ctx_id, frame)
            elif isinstance(message, str):
                try:
                    msg = json.loads(message)
                except json.JSONDecodeError:
                    logger.error("Invalid JSON message: %s", message)
                    continue
                msg_type = msg.get("type")
                if msg_type == "Metadata":
                    continue
                if msg_type == "Flushed":
                    await self._handle_flushed_ack()
                elif msg_type == "Cleared":
                    # Provider discarded everything queued prior to Clear.
                    self._pending_flushes = deque(pf for pf in self._pending_flushes if not pf.stale)
                elif msg_type == "Warning":
                    description = msg.get("warn_msg") or msg.get("description")
                    logger.warning("%s warning: %s", self, description or "Unknown warning")
                else:
                    logger.debug("Received unknown message type: %s", msg)

    async def _handle_flushed_ack(self) -> None:
        if self._pending_flushes:
            pf = self._pending_flushes.popleft()
            if pf.stale:
                self.flushed_acks_stale += 1
                return
            if not pf.is_final:
                self.flushed_acks_intermediate += 1
                return
            ctx_id = pf.context_id
        else:
            ctx_id = self.get_active_audio_context_id()

        self.flushed_acks_final += 1
        if ctx_id and self.audio_context_available(ctx_id):
            await self.append_to_audio_context(ctx_id, TTSStoppedFrame(context_id=ctx_id))
            await self.remove_audio_context(ctx_id)

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
        try:
            if not self._websocket or self._websocket.state is State.CLOSED:
                await self._connect()

            ws = self._get_websocket()
            from app.voice.speech_normalization import normalize_for_speech

            spoken_text = normalize_for_speech(text)
            if not spoken_text or not spoken_text.strip():
                yield None
                return
            # Switching to a new audio context before the previous context closed:
            # finalize the previous context's FIFO flush so it closes cleanly on its
            # Flushed ack instead of staying active and stealing the new context's PCM.
            if self._unflushed_context_id and self._unflushed_context_id != context_id:
                prev_ctx = self._unflushed_context_id
                if self._pending_speak_since_flush:
                    await self._send_flush_now(prev_ctx, is_final=True, priority="final")
                else:
                    self._promote_last_pending_flush_to_final(prev_ctx)
            for pf in self._pending_flushes:
                if not pf.stale and pf.context_id and pf.context_id != context_id:
                    self._promote_last_pending_flush_to_final(pf.context_id)
            if callable(self._on_tts_submit):
                try:
                    self._on_tts_submit(context_id, spoken_text)
                except Exception:
                    pass
            await ws.send(json.dumps({"type": "Speak", "text": spoken_text}))
            self._unflushed_context_id = context_id
            self._pending_speak_since_flush = True
            if self._flush_per_phrase and context_id not in self._early_flush_sent_contexts:
                # Only flush the first natural speakable phrase per turn; subsequent
                # phrases stay aggregated until the turn's final flush_audio().
                sent = await self._send_flush_now(context_id, is_final=False, priority="early")
                if sent:
                    self._early_flush_sent_contexts.add(context_id)
            await self.start_tts_usage_metrics(text)
            yield None
        except Exception as e:
            # Stop any in-flight TTFB/usage timer so failed turns never leak
            # stale metrics onto a subsequent generation.
            try:
                await self.stop_all_metrics()
            except Exception:
                pass
            yield ErrorFrame(error=f"Unknown error occurred: {e}")
