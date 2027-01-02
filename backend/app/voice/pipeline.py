"""Minimal English Pipecat voice pipeline for Milestone 1.3.1.

Logical processor order:
    transport.input()
    -> stt (DeepgramSTTService, nova-3, en, linear16, 16 kHz)
    -> event_tap (inbound transcript observer)
    -> user_aggregator (TranscriptionUserTurnStartStrategy +
                        TranscriptSpeechTimeoutStopStrategy, no VAD/Smart Turn)
    -> pre_llm_tap (allocates generation_id and anchors originating user message)
    -> llm (GroqLLMService, openai/gpt-oss-20b, reasoning_effort="low")
    -> outbound_tap (generation ownership, ordered context history, LLM/TTS metrics)
    -> tts (DeepgramTTSService, aura-asteria-en, linear16, 24 kHz)
    -> post_tts_tap (TTS context_id correlation, TTFB metrics, pending audio FIFO, turn_completed)
    -> transport.output()
    -> assistant_aggregator (context mutation suppressed via append_to_context=False)

No Silero VAD, no Smart Turn, no automatic interruption/barge-in, no tool calling.
"""

import asyncio
import re
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pipecat.frames.frames import (
    Frame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    MetricsFrame,
    OutputTransportMessageFrame,
    OutputTransportMessageUrgentFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSSpeakFrame,
    TTSStoppedFrame,
    TTSTextFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.metrics.metrics import TTFBMetricsData
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.pipeline.worker import ProcessorUnusablePolicy
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.deepgram.tts import DeepgramTTSService
from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams
from pipecat.turns.user_start.transcription_user_turn_start_strategy import (
    TranscriptionUserTurnStartStrategy,
)
from pipecat.turns.user_start.vad_user_turn_start_strategy import (
    VADUserTurnStartStrategy,
)
from pipecat.turns.user_stop.speech_timeout_user_turn_stop_strategy import (
    SpeechTimeoutUserTurnStopStrategy,
)
from pipecat.turns.user_turn_strategies import UserTurnStrategies

from app.config import Settings
from app.voice.agent_config import AgentConfig
from app.voice.idle import IdleSessionTracker
from app.voice.metrics import SessionMetrics
from app.voice.routing import is_termination_command
from app.voice.serializer import (
    AUDIO_CHANNELS,
    AUDIO_IN_SAMPLE_RATE,
    AUDIO_OUT_SAMPLE_RATE,
    GenerationOwnedWebsocketTransport,
    PCMWebSocketSerializer,
    make_control_event,
)
from app.voice.turnsense import (
    TurnSenseSessionState,
    classify_interruption,
    classify_interruption_detailed,
    compute_adaptive_endpoint_timeout,
    evaluate_candidate,
    is_assistant_question,
    is_likely_incomplete_utterance,
    normalize_utterance,
)

PLATFORM_VOICE_INSTRUCTIONS = """Spoken English receptionist rules:
- Keep every reply under 20 words (1–2 short sentences), natural spoken English with contractions.
- Answer only what's asked; no unrequested details or repeated booking offers. Cover multi-part questions concisely.
- One question max; no filler, Markdown, bullets, emojis, or reasoning.
- Reuse call details; keep caller, patient, and doctor distinct. Assemble spelled names immediately.
- Never diagnose, prescribe, or change requested service without consent.
- Waiting acks: 5–8 words, no patient/service/date. Distinguish upcoming vs. past bookings.
- Never fabricate prices, hours, slots, facts, or unperformed actions. Prioritize latest request."""


def count_spoken_words(text: str) -> int:
    """Lightweight spoken-word counter for response-length validation."""
    if not text or not text.strip():
        return 0
    return len(re.findall(r"[A-Za-z0-9₹$]+(?:[':-][A-Za-z0-9]+)*", text))


_RAG_ACK_TEMPLATES: dict[str, str] = {
    "knowledge_pricing": "Let me check that price for you.",
    "knowledge_hours": "Let me check our opening hours.",
    "knowledge_policy": "Let me check our policy for you.",
    "knowledge_services": "Let me check that service for you.",
    "knowledge_location": "Let me check our location for you.",
}
_DEFAULT_RAG_ACK = "Let me check that for you."


def select_rag_acknowledgement(sub_intent: str | None, *, max_words: int = 8) -> str:
    """Select a concise deterministic acknowledgement for slow knowledge retrieval."""
    if sub_intent == "knowledge_policy":
        ack = _RAG_ACK_TEMPLATES["knowledge_policy"]
    else:
        ack = _RAG_ACK_TEMPLATES.get(sub_intent or "", _DEFAULT_RAG_ACK)
    if count_spoken_words(ack) > max_words:
        return _DEFAULT_RAG_ACK
    return ack

SYSTEM_PROMPT = f"""You are Aero, a conversational voice AI assistant.

{PLATFORM_VOICE_INSTRUCTIONS}"""


def compose_system_prompt(
    agent_config: AgentConfig | None,
    *,
    enabled_tools: set[str] | None = None,
    timezone_name: str = "Asia/Kolkata",
) -> str:
    """Combine concise platform voice rules, current local date/timezone, and agent instructions."""
    from datetime import datetime
    from app.tools.schemas import get_business_tz

    tz = get_business_tz(timezone_name)
    now_local = datetime.now(tz=tz)
    date_context = (
        f"Current business date/time: {now_local.strftime('%A, %Y-%m-%d %H:%M')} ({timezone_name})."
    )
    if agent_config is None:
        return f"{SYSTEM_PROMPT}\n\n{date_context}"
    role_prompt = agent_config.system_prompt.strip()[:4000]
    if enabled_tools:
        tool_list = ", ".join(sorted(enabled_tools))
        tool_rules = f"""
Tools ({tool_list}; these override conflicting rules above):
- search_knowledge: never answer clinic hours, address, fees, or services from memory or omitted prior searches—ALWAYS call search_knowledge first unless verbatim in this turn's tool output. Answer every part of a multi-part knowledge question; if missing, say you couldn't verify it.
- check_appointment_availability: never repeat previously listed slots—ALWAYS call fresh when asked about availability (especially after a booking or cancellation).
- Use exact identifiers (slot_id, booking_reference) from tool results. If multiple slots match, ask one brief question naming those times—never pick the first. Do not ask for phone number.
- book_appointment / cancel_appointment only PREPARE proposals. If booked this call, call cancel_appointment immediately with that booking_reference—never ask the caller to read it out. Backend speaks the approval summary; never ask "Should I book/cancel?".
- Pending approval (summary_verified=true): clear yes -> decision="approve"; no -> "decline"; changed detail -> "propose"; uncertain/status question -> say awaiting confirmation, NOT completed.
- Preserve exact latest patient_name spelling; never inherit/merge surnames. For someone else without a name, ask for the patient's name first—never substitute the caller's name.
- Never claim a booking/cancellation succeeded without a successful tool result. Never speak raw JSON, tool names, internal IDs, or errors."""
    else:
        tool_rules = """
- No business or booking tools are enabled. Never imply you can check live availability, book, or cancel appointments."""
    return f"""Agent name: {agent_config.name}
{date_context}

Agent instructions:
{role_prompt}

{PLATFORM_VOICE_INSTRUCTIONS}{tool_rules}"""

# Keep system prompt plus the most recent 8 non-system messages (rolling window);
# older durable facts (names, slot, booking ref) stay pinned in [SESSION STATE].
MAX_HISTORY_MESSAGES = 8
DEFAULT_USER_SPEECH_TIMEOUT_SECS = 0.6
DEFAULT_INCOMPLETE_EXTRA_TIMEOUT_SECS = 0.9
DEFAULT_MAX_TURN_WAIT_SECS = 2.5
DEFAULT_MAX_COMPLETION_TOKENS = 160


def is_tool_only_query(
    user_text: str,
    enabled_tools: set[str] | None,
    *,
    has_pending_booking: bool = False,
    has_recent_slots: bool = False,
    has_recent_properties: bool = False,
    last_assistant_text: str = "",
) -> bool:
    """Deprecated compatibility stub; LLM decides when to call tools."""
    return False

# Compatibility helper alias kept for callers importing _normalize_utterance.
_normalize_utterance = normalize_utterance


class TranscriptSpeechTimeoutStopStrategy(SpeechTimeoutUserTurnStopStrategy):
    """Non-neural stop strategy with bounded extra wait for incomplete English utterances.

    Extends Pipecat's ``SpeechTimeoutUserTurnStopStrategy`` fallback (no VAD).
    Overriding ``requires_vad`` to ``False`` prevents ``LLMUserAggregator`` from
    silently auto-loading ``SileroVADAnalyzer`` (ONNX) when ``vad_analyzer=None``.

    Limitations (Milestone 1.3.1):
    - Uses a small English-only lexical heuristic (no acoustic prosody or semantic model).
    - Bounded by ``max_turn_wait`` so incomplete utterances never wait indefinitely.
    - Full semantic turn detection remains in Milestone 4.
    """

    def __init__(
        self,
        *,
        user_speech_timeout: float = DEFAULT_USER_SPEECH_TIMEOUT_SECS,
        incomplete_extra_timeout: float = DEFAULT_INCOMPLETE_EXTRA_TIMEOUT_SECS,
        max_turn_wait: float = DEFAULT_MAX_TURN_WAIT_SECS,
        wait_for_transcript: bool = True,
        **kwargs: Any,
    ) -> None:
        turnsense_state = kwargs.pop("turnsense_state", None)
        enable_adaptive = bool(kwargs.pop("enable_adaptive", False))
        session_metrics = kwargs.pop("session_metrics", None)
        super().__init__(
            user_speech_timeout=user_speech_timeout,
            wait_for_transcript=wait_for_transcript,
            **kwargs,
        )
        self._incomplete_extra_timeout = incomplete_extra_timeout
        self._max_turn_wait = max_turn_wait
        self._last_transcript_at: float | None = None
        self._vad_stopped_at: float | None = None
        self._vad_segment_started_at: float | None = None
        self._vad_segment_index: int = 0
        self._transcript_received_for_segment: bool = False
        self._incomplete_hold_started_at: float | None = None
        self._turnsense_state: TurnSenseSessionState | None = turnsense_state
        self._enable_adaptive: bool = enable_adaptive
        self._session_metrics: SessionMetrics | None = session_metrics

    @property
    def requires_vad(self) -> bool:
        return False

    async def _reset(self, *, clear_vad_user_speaking: bool) -> None:
        self._last_transcript_at = None
        self._vad_stopped_at = None
        self._vad_segment_started_at = None
        self._vad_segment_index = 0
        self._transcript_received_for_segment = False
        self._incomplete_hold_started_at = None
        await super()._reset(clear_vad_user_speaking=clear_vad_user_speaking)

    async def _handle_vad_user_started_speaking(
        self, frame: VADUserStartedSpeakingFrame
    ) -> None:
        self._vad_segment_started_at = time.perf_counter()
        self._vad_segment_index += 1
        self._transcript_received_for_segment = False
        await super()._handle_vad_user_started_speaking(frame)

    async def _handle_vad_user_stopped_speaking(
        self, frame: VADUserStoppedSpeakingFrame
    ) -> None:
        self._vad_stopped_at = time.perf_counter()
        await super()._handle_vad_user_stopped_speaking(frame)
        # If a resumed speech segment stopped without receiving its own final transcript
        # yet (e.g. an earlier "Yeah." arrived while the user was already speaking segment 2),
        # hold briefly for the trailing transcript before committing an earlier affirmative.
        if (
            self._vad_segment_index >= 2
            and not self._transcript_received_for_segment
            and self._text.strip()
        ):
            grace = max(self._user_speech_timeout, 0.65)
            if self._user_speech_timeout_task:
                await self.task_manager.cancel_task(self._user_speech_timeout_task)
                self._user_speech_timeout_task = None
            self._user_speech_wait_done = False
            self._user_speech_timeout_task = self.task_manager.create_task(
                self._user_speech_timeout_handler(grace),
                f"{self}::_user_speech_timeout_handler",
            )

    async def process_frame(self, frame: Frame) -> None:
        if (
            isinstance(frame, InterimTranscriptionFrame)
            and frame.text
            and frame.text.strip()
        ):
            self._last_transcript_at = time.perf_counter()
            if self._user_speech_timeout_task is not None and not self._vad_stopped:
                await self._restart_user_speech_timer()
        await super().process_frame(frame)

    async def _handle_transcription(self, frame: TranscriptionFrame) -> None:
        # Preserve a space boundary when merging consecutive transcript fragments.
        if frame.text and frame.text.strip():
            now = time.perf_counter()
            self._last_transcript_at = now
            # Only mark the current VAD segment transcribed if the frame arrived after
            # the segment stopped or well after it started (not a lagged transcript from
            # the previous segment).
            if (
                self._vad_stopped
                or self._vad_segment_started_at is None
                or (now - self._vad_segment_started_at) >= 0.35
            ):
                self._transcript_received_for_segment = True
            if self._text and not self._text[-1].isspace() and not frame.text[0].isspace():
                self._text += " "
        await super()._handle_transcription(frame)

        # Critical fix for Pipecat 1.19.0: when VAD stop arrived before the transcript,
        # the running speech timer was computed on empty text (full base_timeout).
        # Re-evaluate it immediately with the actual text so complete utterances commit
        # fast and incomplete fragments get bounded continuation hold.
        if (
            self._enable_adaptive
            and self._vad_stopped
            and not self._vad_user_speaking
            and self._text.strip()
        ):
            desired = self._compute_effective_timeout()
            elapsed = (
                max(0.0, time.perf_counter() - self._vad_stopped_at)
                if self._vad_stopped_at is not None
                else 0.0
            )
            remaining = desired - elapsed
            if remaining <= 0.02 and self._stt_wait_done:
                if self._user_speech_timeout_task:
                    await self.task_manager.cancel_task(self._user_speech_timeout_task)
                    self._user_speech_timeout_task = None
                self._user_speech_wait_done = True
                await self._maybe_report_user_turn_stopped()
            elif not self._user_speech_wait_done:
                if self._user_speech_timeout_task:
                    await self.task_manager.cancel_task(self._user_speech_timeout_task)
                    self._user_speech_timeout_task = None
                self._user_speech_timeout_task = self.task_manager.create_task(
                    self._user_speech_timeout_handler(max(0.02, remaining)),
                    f"{self}::_user_speech_timeout_handler",
                )

    def _compute_effective_timeout(self) -> float:
        base = self._user_speech_timeout
        now = time.perf_counter()
        if self._enable_adaptive:
            asked_q = (
                self._turnsense_state.last_assistant_asked_question
                if self._turnsense_state is not None
                else False
            )
            elapsed_hold = (
                max(0.0, now - self._incomplete_hold_started_at)
                if self._incomplete_hold_started_at is not None
                else 0.0
            )
            timeout, category = compute_adaptive_endpoint_timeout(
                self._text,
                base_timeout=base,
                incomplete_extra_timeout=self._incomplete_extra_timeout,
                max_inactivity_wait=self._max_turn_wait,
                assistant_asked_question=asked_q,
                elapsed_hold=elapsed_hold,
                after_vad_stop=bool(self._vad_stopped),
            )
            if category in ("incomplete_phrase", "continuation_number_or_address", "hesitation"):
                if self._incomplete_hold_started_at is None:
                    self._incomplete_hold_started_at = now
            else:
                self._incomplete_hold_started_at = None
            if self._session_metrics is not None and self._text.strip():
                source = (
                    "adaptive_post_vad"
                    if self._vad_stopped
                    else "adaptive_no_vad"
                )
                self._session_metrics.log_event(
                    "turn_endpoint_decision",
                    endpoint_category=category,
                    effective_timeout_ms=round(timeout * 1000.0, 2),
                    timeout_source=source,
                    after_vad_stop=bool(self._vad_stopped),
                    elapsed_hold_ms=round(elapsed_hold * 1000.0, 2),
                )
            return timeout

        if not is_likely_incomplete_utterance(self._text):
            self._incomplete_hold_started_at = None
            return base

        if self._incomplete_hold_started_at is None:
            self._incomplete_hold_started_at = now
        # Bound only the extra silence hold while stalled on an incomplete phrase,
        # never total speaking duration across continuous fragments.
        elapsed_hold = max(0.0, now - self._incomplete_hold_started_at)
        remaining_cap = max(0.0, self._max_turn_wait - elapsed_hold)
        desired = base + self._incomplete_extra_timeout
        return min(desired, max(base, remaining_cap))

    async def _restart_user_speech_timer(self) -> None:
        if self._user_speech_timeout_task:
            await self.task_manager.cancel_task(self._user_speech_timeout_task)
            self._user_speech_timeout_task = None
        self._user_speech_wait_done = False
        timeout = self._compute_effective_timeout()
        self._user_speech_timeout_task = self.task_manager.create_task(
            self._user_speech_timeout_handler(timeout),
            f"{self}::_user_speech_timeout_handler",
        )


def compact_historical_knowledge_results(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compact bulky ``evidence``/``sources`` arrays on already-answered ``search_knowledge`` tool messages."""
    from app.voice.llm_provider import (
        compact_historical_knowledge_results as _compact_knowledge,
    )

    compacted, _ = _compact_knowledge(messages)
    return compacted


_CALLER_NAME_INTRO_RE = re.compile(
    r"\b(?:my\s+name\s+is|i\s+am|i['’]m|this\s+is|call\s+me)\s+([A-Za-z][A-Za-z'-]{1,24}(?:\s+[A-Za-z][A-Za-z'-]{1,24})?)",
    re.IGNORECASE,
)
_NON_NAME_WORDS = frozenset(
    {
        "a", "an", "the", "my", "your", "his", "her", "their", "our",
        "booking", "calling", "looking", "asking", "checking", "trying",
        "interested", "here", "there", "ready", "sorry", "good", "fine",
        "okay", "ok", "sure", "yes", "no", "not", "just", "also", "very",
        "really", "having", "wondering", "wanting", "needing", "going",
        "back", "still", "free", "busy", "available", "new", "old", "in",
        "at", "on", "for", "from", "with", "about", "that", "this", "it",
    }
)


def extract_caller_name(text: str) -> str | None:
    """Extract an explicit caller self-introduction name, keeping it separate from patient_name."""
    if not text or not text.strip():
        return None
    for match in _CALLER_NAME_INTRO_RE.finditer(text):
        words = match.group(1).strip().split()
        # Trim trailing stop/non-name words (e.g. "I'm Mustak calling" -> "Mustak").
        cleaned: list[str] = []
        for w in words:
            if w.lower().strip(".,!?") in _NON_NAME_WORDS:
                break
            cleaned.append(w.strip(".,!?"))
        if cleaned:
            return " ".join(w.capitalize() if w.islower() else w for w in cleaned)
    return None


_PATIENT_REL_RE = re.compile(
    r"\b(?:for\s+)?my\s+(?:friend|brother|sister|son|daughter|mother|mom|father|dad|parent|wife|husband|spouse|partner|colleague)"
    r"(?:['’]s\s+name\s+is)?\s+([A-Za-z][A-Za-z'-]{1,24}(?:\s+[A-Za-z][A-Za-z'-]{1,24})?)",
    re.IGNORECASE,
)
_BOOKING_FOR_RE = re.compile(
    r"\b(?:booking|book|appointment)(?:\s+is)?\s+for\s+([A-Za-z][A-Za-z'-]{1,24}(?:\s+[A-Za-z][A-Za-z'-]{1,24})?)",
    re.IGNORECASE,
)
_PATIENT_STOP_WORDS = _NON_NAME_WORDS | frozenset(
    {
        "is", "was", "are", "has", "have", "had", "experiencing", "suffering",
        "feeling", "feels", "needs", "need", "wants", "want", "called", "named",
        "who", "and", "or", "to", "them", "him", "her", "me", "myself", "us",
        "you", "yourself", "someone", "somebody", "friend", "brother", "sister",
        "son", "daughter", "mother", "mom", "father", "dad", "parent", "wife",
        "husband", "spouse", "partner", "colleague", "patient", "caller",
        "doctor", "dr", "today", "tomorrow", "tonight", "yesterday",
        "toothache", "pain", "checkup", "cleaning", "consultation",
    }
)


def extract_patient_name(text: str) -> str | None:
    """Extract an explicit third-party patient name, ignoring caller self-intros and placeholders."""
    if not text or not text.strip():
        return None
    from app.tools.execution import _is_placeholder_patient_name

    for pattern in (_PATIENT_REL_RE, _BOOKING_FOR_RE):
        for match in pattern.finditer(text):
            cleaned: list[str] = []
            for w in match.group(1).strip().split():
                token = w.strip(".,!?")
                if token.lower() in _PATIENT_STOP_WORDS:
                    break
                cleaned.append(token)
            if not cleaned:
                continue
            candidate = " ".join(w.capitalize() if w.islower() else w for w in cleaned)
            if not _is_placeholder_patient_name(candidate):
                return candidate
    return None


def _clean_state_value(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def build_session_state_block(
    memory: Any = None,
    *,
    caller_name: str | None = None,
    patient_name: str | None = None,
    service: str | None = None,
    preferred_date: str | None = None,
    selected_slot: str | None = None,
    active_booking_ref: str | None = None,
) -> str:
    """Build a compact, deterministic ``[SESSION STATE]`` block omitting empty fields."""
    resolved_caller = _clean_state_value(caller_name)
    resolved_patient = _clean_state_value(patient_name)
    resolved_service = _clean_state_value(service)
    resolved_date = _clean_state_value(preferred_date)
    resolved_slot = _clean_state_value(selected_slot)
    resolved_ref = _clean_state_value(active_booking_ref)

    if memory is not None:
        if resolved_caller is None:
            resolved_caller = _clean_state_value(getattr(memory, "caller_name", None))

        # Prefer active cancellation -> active booking proposal -> latest booking record.
        pending_cancel = memory.active_cancellation() if hasattr(memory, "active_cancellation") else None
        pending_book = memory.active_confirmation() if hasattr(memory, "active_confirmation") else None
        bookings = list(getattr(memory, "session_bookings", {}).values())
        confirmed_bookings = [b for b in bookings if getattr(b, "status", None) == "confirmed"]
        latest_booking = confirmed_bookings[-1] if confirmed_bookings else (bookings[-1] if bookings else None)

        source = pending_cancel or pending_book or latest_booking
        if source is not None:
            if resolved_patient is None:
                resolved_patient = _clean_state_value(getattr(source, "patient_name", None))
            if resolved_service is None:
                resolved_service = _clean_state_value(getattr(source, "service", None))
            if resolved_date is None:
                resolved_date = _clean_state_value(getattr(source, "date", None))
            if resolved_slot is None:
                slot_id = _clean_state_value(getattr(source, "slot_id", None))
                start_time = _clean_state_value(getattr(source, "start_time", None))
                if slot_id and start_time:
                    resolved_slot = f"{slot_id} ({start_time})"
                else:
                    resolved_slot = slot_id or start_time

        if resolved_ref is None:
            if pending_cancel is not None:
                resolved_ref = _clean_state_value(getattr(pending_cancel, "booking_reference", None))
            elif latest_booking is not None:
                resolved_ref = _clean_state_value(getattr(latest_booking, "booking_reference", None))

    fields = [
        ("caller_name", resolved_caller),
        ("patient_name", resolved_patient),
        ("service", resolved_service),
        ("preferred_date", resolved_date),
        ("selected_slot", resolved_slot),
        ("active_booking_ref", resolved_ref),
    ]
    lines = [f"{k}: {v}" for k, v in fields if v]
    if not lines:
        return ""
    return "[SESSION STATE]\n" + "\n".join(lines)


def trim_conversation_context(
    context: LLMContext, max_history_messages: int = MAX_HISTORY_MESSAGES
) -> None:
    """Keep the system message plus the latest ``max_history_messages`` turns.

    Preserves coherent assistant ``tool_calls`` + ``tool`` result pairs so rolling
    truncation does not create orphaned tool-result messages.
    """
    messages = list(context.get_messages())
    system_messages = [m for m in messages if m.get("role") == "system"]
    other_messages = [m for m in messages if m.get("role") != "system"]
    if len(other_messages) > max_history_messages:
        start = len(other_messages) - max_history_messages
        # Step backward to include the assistant tool_calls message and originating user turn
        # so rolling truncation preserves complete conversational interactions.
        while start > 0 and other_messages[start].get("role") in ("tool", "assistant"):
            start -= 1
        kept = other_messages[start:]
        # Drop any leading orphaned tool/assistant messages if no preceding user turn exists.
        while kept and kept[0].get("role") == "tool":
            kept.pop(0)
        other_messages = kept
    compacted = compact_historical_knowledge_results(other_messages)
    if compacted is other_messages and len(other_messages) == len(messages) - len(system_messages):
        return
    context.set_messages(system_messages[:1] + compacted)


def insert_assistant_reply_ordered(
    context: LLMContext,
    *,
    user_message_ref: dict[str, Any] | None,
    content: str,
    max_history_messages: int = MAX_HISTORY_MESSAGES,
) -> bool:
    """Insert an assistant reply immediately after its originating user message.

    Returns ``False`` if the originating user message was already evicted so a
    delayed reply is never appended under a newer user turn.
    """
    text = content.strip()
    if not text:
        return False

    messages = list(context.get_messages())
    reply_msg = {"role": "assistant", "content": text}

    if user_message_ref is None:
        messages.append(reply_msg)
        context.set_messages(messages)
        trim_conversation_context(context, max_history_messages=max_history_messages)
        return True

    target_idx = next(
        (i for i, msg in enumerate(messages) if msg is user_message_ref), None
    )
    if target_idx is None:
        return False

    messages.insert(target_idx + 1, reply_msg)
    context.set_messages(messages)
    trim_conversation_context(context, max_history_messages=max_history_messages)
    return True


def _tag_frame(frame: Frame, *, turn_id: int, generation_id: int) -> None:
    if isinstance(frame.metadata, dict):
        frame.metadata["turn_id"] = turn_id
        frame.metadata["generation_id"] = generation_id


EMPTY_TRANSCRIPT_RECOVERY_MESSAGE = (
    "Sorry, I didn't catch that. Could you repeat it?"
)
DETERMINISTIC_GOODBYE_MESSAGE = "Goodbye! Thanks for calling."
TOOL_ACK_MESSAGE = "Let me check that for you."
DEFAULT_MAX_CONSECUTIVE_EMPTY_RECOVERIES = 1


class EmptyTranscriptRecoveryState:
    """Bounded per-session recovery state for confirmed interruptions with no usable transcript.

    Prevents indefinite silence after ``sustained_speech_no_transcript`` invalidates
    a generation without causing noise-triggered clarification loops.
    """

    def __init__(self, *, max_consecutive: int = DEFAULT_MAX_CONSECUTIVE_EMPTY_RECOVERIES) -> None:
        self._max_consecutive = max(0, max_consecutive)
        self._awaiting_recovery: bool = False
        self._cancelled_generation_id: int | None = None
        self._cancelled_reason: str | None = None
        self._consecutive_prompts: int = 0

    def record_interruption_confirmed(self, *, generation_id: int, reason: str) -> None:
        if reason == "stop_command":
            self.clear_pending()
            return
        if reason == "sustained_speech_no_transcript":
            self._awaiting_recovery = True
            self._cancelled_generation_id = generation_id
            self._cancelled_reason = reason

    def record_valid_transcript(self) -> None:
        self._awaiting_recovery = False
        self._cancelled_generation_id = None
        self._cancelled_reason = None
        self._consecutive_prompts = 0

    def clear_pending(self) -> None:
        self._awaiting_recovery = False
        self._cancelled_generation_id = None
        self._cancelled_reason = None

    def should_prompt_recovery(self, *, abandon_reason: str) -> bool:
        if abandon_reason != "empty_transcript":
            return False
        if not self._awaiting_recovery:
            return False
        if self._cancelled_reason == "stop_command":
            return False
        if self._consecutive_prompts >= self._max_consecutive:
            self.clear_pending()
            return False
        return True

    def mark_prompt_sent(self) -> None:
        self._awaiting_recovery = False
        self._cancelled_generation_id = None
        self._cancelled_reason = None
        self._consecutive_prompts += 1


class _InboundEventProcessor(FrameProcessor):
    """Emits user transcript control events and coordinates TurnSense barge-in & recovery."""

    def __init__(
        self,
        *,
        session_id: str,
        session_metrics: SessionMetrics,
        enable_interruption: bool = False,
        enable_turnsense: bool = False,
        turnsense_state: TurnSenseSessionState | None = None,
        candidate_timeout_ms: int = 350,
        pause_delay_ms: int = 300,
        max_pause_ms: int = 750,
        min_speech_ms: int = 150,
        tool_executor: Any = None,
        idle_tracker: IdleSessionTracker | None = None,
        empty_recovery: EmptyTranscriptRecoveryState | None = None,
        stt_service: Any = None,
    ) -> None:
        super().__init__()
        self._session_id = session_id
        self._session_metrics = session_metrics
        self._enable_interruption = enable_interruption
        self._enable_turnsense = enable_turnsense
        self._turnsense = turnsense_state or TurnSenseSessionState(session_id=session_id)
        self._candidate_timeout_ms = candidate_timeout_ms
        self._pause_delay_ms = pause_delay_ms
        self._max_pause_ms = max_pause_ms
        self._min_speech_ms = min_speech_ms
        self._tool_executor = tool_executor
        self._idle_tracker = idle_tracker
        self._empty_recovery = empty_recovery
        self._stt_service = stt_service

    async def _emit_playback_pause(self, cand: Any, *, source: str) -> None:
        if cand.is_terminal or cand.pause_sent:
            return
        active = self._session_metrics.interruptible_generation
        if active is None or active.generation_id != cand.generation_id:
            return
        cand.pause_sent = True
        cand.pause_requested_at = time.perf_counter()
        cand.state = "playback_paused"
        self._turnsense.pauses_requested += 1
        self._session_metrics.log_event(
            "playback_pause_requested",
            turn_id=cand.turn_id,
            generation_id=cand.generation_id,
            candidate_id=cand.candidate_id,
            reason=source,
        )
        await self.push_frame(
            OutputTransportMessageUrgentFrame(
                message=make_control_event(
                    "playback_pause",
                    session_id=self._session_id,
                    turn_id=cand.turn_id,
                    generation_id=cand.generation_id,
                    candidate_id=cand.candidate_id,
                    reason=source,
                )
            )
        )

    async def start_interruption_candidate(self, *, source: str = "vad_speech_onset") -> bool:
        """Start a speculative interruption candidate with an optional delayed pause window."""
        if not self._enable_interruption:
            return False
        active = self._session_metrics.interruptible_generation
        if active is None:
            return False

        # Fallback to immediate M3 cancellation when TurnSense is disabled.
        if not self._enable_turnsense:
            return await self.trigger_interruption(source=source, reason=source)

        existing = self._turnsense.active_candidate
        if existing is not None and not existing.is_terminal:
            if existing.generation_id == active.generation_id:
                existing.vad_stopped = False
                return False
            self._turnsense.record_terminal(
                existing,
                state="cancelled",
                reason="superseded_generation",
                now=time.perf_counter(),
            )

        now = time.perf_counter()
        deadline = now + (self._candidate_timeout_ms / 1000.0)
        cand = self._turnsense.next_candidate(
            generation_id=active.generation_id,
            turn_id=active.turn_id,
            vad_onset_at=now,
            deadline_at=deadline,
            assistant_speaking=True,
        )
        self._session_metrics.log_event(
            "interruption_candidate_started",
            turn_id=active.turn_id,
            generation_id=active.generation_id,
            candidate_id=cand.candidate_id,
            source=source,
            pause_delay_ms=self._pause_delay_ms,
        )
        if self._pause_delay_ms <= 0:
            await self._emit_playback_pause(cand, source=source)
        # Schedule cancellation-safe evidence/pause/max-pause evaluation timer.
        timer_task = asyncio.create_task(self._candidate_timer(cand.candidate_id, source=source))
        self._turnsense.set_timer(timer_task)
        return True

    async def _candidate_timer(self, candidate_id: int, *, source: str = "vad_speech_onset") -> None:
        try:
            # Phase 1: short unpaused evidence window so brief backchannels & noise
            # resolve with completely uninterrupted playback.
            if self._pause_delay_ms > 0:
                await asyncio.sleep(self._pause_delay_ms / 1000.0)
                cand = self._turnsense.active_candidate
                if cand is None or cand.candidate_id != candidate_id or cand.is_terminal:
                    return
                decision = evaluate_candidate(
                    cand,
                    now=time.perf_counter(),
                    candidate_timeout_ms=self._candidate_timeout_ms,
                    max_pause_ms=self._max_pause_ms,
                    min_speech_ms=self._min_speech_ms,
                )
                if decision.action != "wait":
                    await self._apply_candidate_decision(cand, decision.action, decision.reason, decision.tag)
                    return
                await self._emit_playback_pause(cand, source=source)

            # Phase 2: wait until candidate_timeout_ms (if still remaining) then max_pause_ms.
            cand = self._turnsense.active_candidate
            if cand is None or cand.candidate_id != candidate_id or cand.is_terminal:
                return
            remaining_to_max = max(
                0.0,
                (cand.vad_onset_at + self._max_pause_ms / 1000.0) - time.perf_counter(),
            )
            if remaining_to_max > 0:
                await asyncio.sleep(remaining_to_max)
            cand = self._turnsense.active_candidate
            if cand is None or cand.candidate_id != candidate_id or cand.is_terminal:
                return
            decision = evaluate_candidate(
                cand,
                now=time.perf_counter(),
                candidate_timeout_ms=self._candidate_timeout_ms,
                max_pause_ms=self._max_pause_ms,
                min_speech_ms=self._min_speech_ms,
            )
            await self._apply_candidate_decision(cand, decision.action, decision.reason, decision.tag)
        except asyncio.CancelledError:
            return

    async def _apply_candidate_decision(
        self,
        cand: Any,
        action: str,
        reason: str,
        tag: str,
    ) -> None:
        if cand.is_terminal:
            return
        now = time.perf_counter()
        if action == "wait":
            return

        # Never cancel or resume a generation that is no longer active.
        active = self._session_metrics.interruptible_generation
        if active is None or active.generation_id != cand.generation_id:
            self._turnsense.record_terminal(
                cand, state="cancelled", reason="stale_generation", now=now, tag=tag
            )
            return

        if action == "reject_resume":
            if not self._turnsense.record_terminal(
                cand, state="interruption_rejected", reason=reason, now=now, tag=tag
            ):
                return
            self._session_metrics.log_event(
                "interruption_rejected",
                turn_id=cand.turn_id,
                generation_id=cand.generation_id,
                candidate_id=cand.candidate_id,
                reason=reason,
                classification=tag,
                paused=cand.pause_sent,
                duration_ms=round(max(0.0, (now - cand.vad_onset_at) * 1000.0), 2),
            )
            if not cand.pause_sent:
                return
            self._turnsense.resumes_requested += 1
            self._session_metrics.log_event(
                "playback_resume_requested",
                turn_id=cand.turn_id,
                generation_id=cand.generation_id,
                candidate_id=cand.candidate_id,
                reason=reason,
            )
            await self.push_frame(
                OutputTransportMessageUrgentFrame(
                    message=make_control_event(
                        "playback_resume",
                        session_id=self._session_id,
                        turn_id=cand.turn_id,
                        generation_id=cand.generation_id,
                        candidate_id=cand.candidate_id,
                        reason=reason,
                    )
                )
            )
            return

        # Confirmed interruption or explicit stop command.
        if not self._turnsense.record_terminal(
            cand, state="interruption_confirmed", reason=reason, now=now, tag=tag
        ):
            return
        self._session_metrics.log_event(
            "interruption_confirmed",
            turn_id=cand.turn_id,
            generation_id=cand.generation_id,
            candidate_id=cand.candidate_id,
            reason=reason,
            classification=tag,
            duration_ms=round(max(0.0, (now - cand.vad_onset_at) * 1000.0), 2),
        )
        source = "final_transcript" if cand.is_final else ("interim_transcript" if cand.transcript else "turnsense_timer")
        await self.trigger_interruption(
            source=source,
            reason=reason,
            is_final=cand.is_final if cand.transcript else None,
            candidate_id=cand.candidate_id,
        )

    async def notify_vad_stopped(self) -> None:
        """Inform TurnSense that VAD detected end of speech."""
        cand = self._turnsense.active_candidate
        if cand is None or cand.is_terminal:
            return
        now = time.perf_counter()
        cand.vad_stopped = True
        cand.vad_stopped_at = now
        decision = evaluate_candidate(
            cand,
            now=now,
            candidate_timeout_ms=self._candidate_timeout_ms,
            max_pause_ms=self._max_pause_ms,
            min_speech_ms=self._min_speech_ms,
        )
        await self._apply_candidate_decision(cand, decision.action, decision.reason, decision.tag)

    async def trigger_interruption(
        self,
        *,
        source: str,
        reason: str,
        is_final: bool | None = None,
        candidate_id: int | None = None,
    ) -> bool:
        """Single authoritative, idempotent interruption coordinator for VAD and STT."""
        if not self._enable_interruption:
            return False
        active = self._session_metrics.interruptible_generation
        if active is None:
            return False

        # Cancel any lingering candidate timer when interruption is confirmed.
        existing = self._turnsense.active_candidate
        if existing is not None and not existing.is_terminal:
            self._turnsense.record_terminal(
                existing,
                state="interruption_confirmed",
                reason=reason,
                now=time.perf_counter(),
            )

        detected_at = time.perf_counter()
        invalidated = self._session_metrics.invalidate_active_generation(
            reason=reason, generation_id=active.generation_id
        )
        if invalidated is None:
            return False
        if self._empty_recovery is not None:
            self._empty_recovery.record_interruption_confirmed(
                generation_id=invalidated.generation_id,
                reason=reason,
            )
        if self._tool_executor is not None:
            pending = self._tool_executor.memory.active_confirmation()
            if (
                pending is not None
                and pending.state == "awaiting_confirmation"
                and pending.summary_generation_id == invalidated.generation_id
            ):
                pending.mark_summary_interrupted(invalidated.generation_id)
                self._session_metrics.log_event(
                    "proposal_invalidated",
                    turn_id=invalidated.turn_id,
                    generation_id=invalidated.generation_id,
                    confirmation_id=pending.confirmation_id,
                    reason="summary_interrupted",
                )
            pending_cancel = self._tool_executor.memory.active_cancellation()
            if (
                pending_cancel is not None
                and pending_cancel.state == "awaiting_confirmation"
                and pending_cancel.summary_generation_id == invalidated.generation_id
            ):
                pending_cancel.mark_summary_interrupted(invalidated.generation_id)
                self._session_metrics.log_event(
                    "cancellation_approval_rejected",
                    turn_id=invalidated.turn_id,
                    generation_id=invalidated.generation_id,
                    confirmation_id=pending_cancel.confirmation_id,
                    reason="summary_interrupted",
                )

        log_extra: dict[str, object] = {
            "source": source,
            "interruption_reason": reason,
        }
        if is_final is not None:
            log_extra["is_final"] = is_final
        if candidate_id is not None:
            log_extra["candidate_id"] = candidate_id
        self._session_metrics.log_event(
            "interruption_detected",
            turn_id=invalidated.turn_id,
            generation_id=invalidated.generation_id,
            **log_extra,
        )
        event_fields: dict[str, Any] = {"reason": reason}
        if candidate_id is not None:
            event_fields["candidate_id"] = candidate_id
        # Dispatch browser interruption event immediately before provider cancellation.
        await self.push_frame(
            OutputTransportMessageUrgentFrame(
                message=make_control_event(
                    "interruption",
                    session_id=self._session_id,
                    turn_id=invalidated.turn_id,
                    generation_id=invalidated.generation_id,
                    **event_fields,
                )
            )
        )
        dispatch_ms = round((time.perf_counter() - detected_at) * 1000.0, 2)
        self._session_metrics.log_event(
            "interruption_event_sent",
            turn_id=invalidated.turn_id,
            generation_id=invalidated.generation_id,
            duration_ms=dispatch_ms,
            source=source,
            interruption_reason=reason,
        )
        self._session_metrics.log_event(
            "llm_cancel_requested",
            turn_id=invalidated.turn_id,
            generation_id=invalidated.generation_id,
        )
        self._session_metrics.log_event(
            "tts_cancel_requested",
            turn_id=invalidated.turn_id,
            generation_id=invalidated.generation_id,
        )
        await self.broadcast_interruption()
        return True

    async def _maybe_interrupt(self, text: str, *, is_final: bool) -> None:
        if not self._enable_interruption:
            return
        # Target any generation still generating, synthesizing, transmitting,
        # or awaiting browser playback acknowledgement.
        active = self._session_metrics.interruptible_generation
        if active is None:
            return
        if not is_final:
            self._session_metrics.mark_first_interim_during_assistant(active.generation_id)

        asked_q = self._turnsense.last_assistant_asked_question
        intent, tag = classify_interruption_detailed(
            text,
            is_final=is_final,
            assistant_asked_question=asked_q,
        )
        self._session_metrics.log_event(
            "interruption_classification",
            turn_id=active.turn_id,
            generation_id=active.generation_id,
            classification=tag,
            is_final=is_final,
        )

        # If a speculative TurnSense candidate is active, evolve it with transcript evidence.
        cand = self._turnsense.active_candidate
        if self._enable_turnsense and cand is not None and not cand.is_terminal:
            if cand.generation_id == active.generation_id:
                cand.transcript = text
                cand.is_final = is_final
                cand.transcript_revision_count += 1
                cand.classification_tag = tag
                decision = evaluate_candidate(
                    cand,
                    now=time.perf_counter(),
                    candidate_timeout_ms=self._candidate_timeout_ms,
                    max_pause_ms=self._max_pause_ms,
                    min_speech_ms=self._min_speech_ms,
                )
                await self._apply_candidate_decision(
                    cand, decision.action, decision.reason, decision.tag
                )
                return

        if intent == "ignore":
            return

        reason = "stop_command" if intent == "stop_only" else "user_speech"
        source = "final_transcript" if is_final else "interim_transcript"
        await self.trigger_interruption(source=source, reason=reason, is_final=is_final)

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        # LLMUserAggregator broadcasts raw VAD stop/start frames upstream as well as
        # downstream; observe them directly so TurnSense does not wait on wait_for_transcript.
        if isinstance(frame, VADUserStoppedSpeakingFrame):
            self._session_metrics.mark_vad_speech_stopped_raw()
            vad_stopped_fn = getattr(self._stt_service, "notify_vad_stopped", None)
            if callable(vad_stopped_fn):
                cur_turn = getattr(self._session_metrics, "current_turn", None)
                vad_stopped_fn(turn_id=cur_turn.turn_id if cur_turn is not None else None)
            if self._stt_service is not None and (
                hasattr(self._stt_service, "audio_queue_size")
                or hasattr(self._stt_service, "dropped_audio_frames")
            ):
                self._session_metrics.record_stt_audio_stats(
                    queue_size=int(getattr(self._stt_service, "audio_queue_size", 0)),
                    dropped_frames=int(getattr(self._stt_service, "dropped_audio_frames", 0)),
                )
            if self._enable_turnsense:
                await self.notify_vad_stopped()
        elif isinstance(frame, VADUserStartedSpeakingFrame):
            if self._idle_tracker is not None:
                self._idle_tracker.record_user_activity()
            self._session_metrics.mark_vad_speech_started_raw()
            if self._tool_executor is not None:
                mem_vad = self._tool_executor.memory
                mem_vad.last_vad_start_at = time.monotonic()
                if mem_vad.active_confirmation() is not None:
                    mem_vad.confirmation_pending_speech_segment = True
            reset_fn = getattr(self._stt_service, "reset_utterance_dedup", None)
            if callable(reset_fn):
                reset_fn()
            vad_started_fn = getattr(self._stt_service, "notify_vad_started", None)
            if callable(vad_started_fn):
                vad_started_fn()
            if self._enable_turnsense:
                cand = self._turnsense.active_candidate
                if cand is not None and not cand.is_terminal:
                    cand.vad_stopped = False
        if direction == FrameDirection.DOWNSTREAM:
            if isinstance(frame, InterimTranscriptionFrame) and frame.text.strip():
                if self._idle_tracker is not None:
                    self._idle_tracker.record_user_activity()
                if self._empty_recovery is not None:
                    self._empty_recovery.record_valid_transcript()
                await self._maybe_interrupt(frame.text, is_final=False)
                turn_id = self._session_metrics.ensure_user_turn()
                self._session_metrics.mark_first_stt_interim(turn_id)
                await self.push_frame(
                    OutputTransportMessageUrgentFrame(
                        message=make_control_event(
                            "transcript",
                            session_id=self._session_id,
                            turn_id=turn_id,
                            role="user",
                            text=frame.text,
                            is_final=False,
                        )
                    )
                )
            elif isinstance(frame, TranscriptionFrame) and frame.text.strip():
                if self._idle_tracker is not None:
                    self._idle_tracker.record_user_activity()
                if self._empty_recovery is not None:
                    self._empty_recovery.record_valid_transcript()
                if self._tool_executor is not None:
                    mem_tx = self._tool_executor.memory
                    mem_tx.last_final_transcript_at = time.monotonic()
                    if (
                        mem_tx.last_vad_start_at is None
                        or mem_tx.last_final_transcript_at >= mem_tx.last_vad_start_at
                    ):
                        mem_tx.confirmation_pending_speech_segment = False
                await self._maybe_interrupt(frame.text, is_final=True)
                from app.voice.transcript_meta import extract_deepgram_metadata

                tx_meta = extract_deepgram_metadata(getattr(frame, "result", None))
                turn_id = self._session_metrics.mark_final_transcript()
                if tx_meta.has_metadata:
                    self._session_metrics.log_event(
                        "stt_transcript_metadata",
                        turn_id=turn_id,
                        **tx_meta.to_log_dict(),
                    )
                await self.push_frame(
                    OutputTransportMessageUrgentFrame(
                        message=make_control_event(
                            "transcript",
                            session_id=self._session_id,
                            turn_id=turn_id,
                            role="user",
                            text=frame.text,
                            is_final=True,
                        )
                    )
                )
        await self.push_frame(frame, direction)


async def _emit_transaction_speech(
    *,
    session_id: str,
    session_metrics: SessionMetrics,
    context: LLMContext,
    turn_id: int,
    gen_id: int,
    text: str,
    send_frame: Callable[[Frame], Any],
    turnsense_state: TurnSenseSessionState | None = None,
    extra_metadata: dict[str, Any] | None = None,
    append_context: bool = True,
) -> None:
    """Single shared FIFO TTS delivery path for authoritative transaction speech.

    Used for booking/cancellation approval summaries, committed outcomes, and
    declines so every generation enqueues a pending TTS slot and preserves
    ``spoken_text`` for bounded zero-audio recovery.
    """
    rec = session_metrics.get_generation(gen_id)
    if rec is not None and not rec.is_cancelled_or_failed:
        rec.spoken_text = text
        rec.assistant_text = text
        if rec.state in ("pending", "generating"):
            rec.state = "synthesizing"
        session_metrics.enqueue_tts_generation(gen_id)
        session_metrics._active_tts_gen_id = gen_id
    if turnsense_state is not None:
        turnsense_state.last_assistant_text = text
        turnsense_state.last_assistant_asked_question = is_assistant_question(text)
    if append_context:
        insert_assistant_reply_ordered(context, user_message_ref=None, content=text)
    await send_frame(
        OutputTransportMessageUrgentFrame(
            message=make_control_event(
                "transcript",
                session_id=session_id,
                turn_id=turn_id,
                generation_id=gen_id,
                role="assistant",
                text=text,
                is_final=True,
            )
        )
    )
    sf = TTSSpeakFrame(text=text, append_to_context=False)
    if isinstance(sf.metadata, dict):
        sf.metadata["turn_id"] = turn_id
        sf.metadata["generation_id"] = gen_id
        if extra_metadata:
            sf.metadata.update(extra_metadata)
    await send_frame(sf)


class _PreLLMEventProcessor(FrameProcessor):
    """Allocates generation ownership, handles explicit pending approvals, and forwards turns to the LLM."""

    def __init__(
        self,
        *,
        session_id: str = "",
        session_metrics: SessionMetrics,
        context: LLMContext,
        enable_interruption: bool = False,
        retriever: Any = None,
        user_id: uuid.UUID | None = None,
        agent_config: AgentConfig | None = None,
        has_ready_documents: bool = False,
        tool_executor: Any = None,
        enabled_tools: set[str] | None = None,
        idle_tracker: IdleSessionTracker | None = None,
        turnsense_state: TurnSenseSessionState | None = None,
        on_termination_requested: Callable[[int], None] | None = None,
        rag_ack_enabled: bool = False,
        rag_ack_delay_seconds: float = 0.35,
        rag_ack_max_words: int = 8,
        rag_ack_cooldown_seconds: float = 8.0,
    ) -> None:
        super().__init__()
        self._session_id = session_id or session_metrics.session_id
        self._session_metrics = session_metrics
        self._context = context
        self._enable_interruption = enable_interruption
        self._retriever = retriever
        self._user_id = user_id
        self._agent_config = agent_config
        self._has_ready_documents = has_ready_documents
        self._tool_executor = tool_executor
        self._enabled_tools = enabled_tools
        self._idle_tracker = idle_tracker
        self._turnsense = turnsense_state
        self._on_termination_requested = on_termination_requested
        msgs = context.get_messages()
        self._base_system_prompt: str = (
            str(msgs[0].get("content") or "")
            if msgs and msgs[0].get("role") == "system"
            else ""
        )
        self._caller_name: str | None = None
        self._patient_name: str | None = None

    def _refresh_session_state_system_note(
        self, context: LLMContext, *, user_text: str = ""
    ) -> None:
        if not self._base_system_prompt:
            return
        if user_text:
            detected_caller = extract_caller_name(user_text)
            if detected_caller:
                self._caller_name = detected_caller
            detected_patient = extract_patient_name(user_text)
            if detected_patient:
                self._patient_name = detected_patient
        memory = getattr(self._tool_executor, "memory", None) if self._tool_executor is not None else None
        if memory is not None and self._patient_name:
            mem_source = (
                memory.active_cancellation()
                or memory.active_confirmation()
                or next(reversed(memory.session_bookings.values()), None)
            )
            mem_patient = _clean_state_value(getattr(mem_source, "patient_name", None)) if mem_source else None
            if (
                mem_patient
                and mem_patient.lower().startswith(self._patient_name.lower())
                and len(mem_patient) > len(self._patient_name)
            ):
                self._patient_name = mem_patient
        state_block = build_session_state_block(
            memory,
            caller_name=self._caller_name,
            patient_name=self._patient_name,
        )
        legacy_note = ""
        if memory is not None:
            from app.tools.confirmation import format_session_state_note

            legacy_note = format_session_state_note(memory)
        parts = [self._base_system_prompt]
        if state_block:
            parts.append(state_block)
        if legacy_note:
            parts.append(legacy_note)
        effective = "\n\n".join(parts)
        messages = list(context.get_messages())
        if messages and messages[0].get("role") == "system":
            if messages[0].get("content") != effective:
                messages[0] = {"role": "system", "content": effective}
                context.set_messages(messages)

    async def _speak_direct(
        self,
        *,
        text: str,
        turn_id: int,
        gen_id: int,
        direction: FrameDirection,
    ) -> None:
        self._session_metrics.mark_llm_completed(gen_id, assistant_text=text)
        await _emit_transaction_speech(
            session_id=self._session_id,
            session_metrics=self._session_metrics,
            context=self._context,
            turn_id=turn_id,
            gen_id=gen_id,
            text=text,
            send_frame=lambda f: self.push_frame(f, direction),
            turnsense_state=self._turnsense,
            extra_metadata={"transaction_result": True},
        )

    async def _maybe_handle_pending_approval(
        self,
        *,
        user_text: str,
        turn_id: int,
        gen_id: int,
        direction: FrameDirection,
    ) -> bool:
        if self._tool_executor is None:
            return False
        from app.tools.confirmation import is_explicit_approval, is_explicit_decline

        mem = self._tool_executor.memory
        pending_cancel = mem.active_cancellation()
        if pending_cancel is not None and pending_cancel.state == "awaiting_confirmation":
            if is_explicit_decline(user_text):
                cfm_id = pending_cancel.confirmation_id
                bk_ref = pending_cancel.booking_reference
                mem.clear_pending_cancellation("cancelled")
                if hasattr(self._tool_executor, "emit_proposal_resolved"):
                    await self._tool_executor.emit_proposal_resolved(
                        tool_name="cancel_appointment",
                        status="cancellation_declined",
                        summary=f"Kept appointment {bk_ref}",
                        confirmation_id=cfm_id,
                        booking_reference=bk_ref,
                        turn_id=turn_id,
                        generation_id=gen_id,
                    )
                await self._speak_direct(
                    text="Okay, I'll keep that appointment.",
                    turn_id=turn_id,
                    gen_id=gen_id,
                    direction=direction,
                )
                return True
            if is_explicit_approval(user_text):
                if (
                    pending_cancel.is_delivery_verified()
                    and pending_cancel.approved_turn_id is None
                    and pending_cancel.is_after_summary_turn(turn_id)
                ):
                    pending_cancel.approved_turn_id = str(turn_id)
                    self._session_metrics.log_event(
                        "cancellation_approval_received",
                        turn_id=turn_id,
                        generation_id=gen_id,
                        confirmation_id=pending_cancel.confirmation_id,
                        proposal_revision=pending_cancel.proposal_revision,
                    )
                    result = await self._tool_executor.execute_approved_cancellation(
                        turn_id=str(turn_id),
                        generation_id=gen_id,
                        require_delivery_verified=True,
                    )
                    spoken = str(result.get("message") or "Your appointment has been cancelled.")
                    await self._speak_direct(
                        text=spoken,
                        turn_id=turn_id,
                        gen_id=gen_id,
                        direction=direction,
                    )
                    return True
                if pending_cancel.delivery_status == "interrupted":
                    # Never execute cancellation from an interrupted summary. Revalidate
                    # the booking and replay one concise summary requiring fresh approval.
                    booking = mem.get_session_booking(pending_cancel.booking_reference)
                    if booking is None or booking.status == "cancelled":
                        mem.clear_pending_cancellation("cancelled")
                        await self._speak_direct(
                            text="That appointment is no longer active to cancel.",
                            turn_id=turn_id,
                            gen_id=gen_id,
                            direction=direction,
                        )
                        return True
                    confirmed_count = sum(
                        1 for r in mem.session_bookings.values() if r.status == "confirmed"
                    )
                    pending_cancel.mark_summary_queued(gen_id)
                    self._session_metrics.log_event(
                        "cancellation_summary_replayed",
                        turn_id=turn_id,
                        generation_id=gen_id,
                        confirmation_id=pending_cancel.confirmation_id,
                        proposal_revision=pending_cancel.proposal_revision,
                        reason="interrupted_recovery",
                    )
                    await self._speak_direct(
                        text=pending_cancel.summary_prompt(include_reference=confirmed_count > 1),
                        turn_id=turn_id,
                        gen_id=gen_id,
                        direction=direction,
                    )
                    return True
            return False

        pending_book = mem.active_confirmation()
        if pending_book is not None and pending_book.state == "awaiting_confirmation":
            if is_explicit_decline(user_text):
                cfm_id = pending_book.confirmation_id
                mem.clear_pending_booking("cancelled")
                if hasattr(self._tool_executor, "emit_proposal_resolved"):
                    await self._tool_executor.emit_proposal_resolved(
                        tool_name="book_appointment",
                        status="booking_declined",
                        summary="Booking declined by caller",
                        confirmation_id=cfm_id,
                        turn_id=turn_id,
                        generation_id=gen_id,
                    )
                await self._speak_direct(
                    text="Okay, I didn't book that appointment.",
                    turn_id=turn_id,
                    gen_id=gen_id,
                    direction=direction,
                )
                return True
            if is_explicit_approval(user_text):
                if (
                    pending_book.is_delivery_verified()
                    and pending_book.approved_turn_id is None
                    and pending_book.is_after_summary_turn(turn_id)
                ):
                    pending_book.approved_turn_id = str(turn_id)
                    self._session_metrics.log_event(
                        "booking_approval_received",
                        turn_id=turn_id,
                        generation_id=gen_id,
                        confirmation_id=pending_book.confirmation_id,
                        proposal_revision=pending_book.proposal_revision,
                    )
                    result = await self._tool_executor.execute_approved_booking(
                        turn_id=str(turn_id),
                        generation_id=gen_id,
                        require_delivery_verified=True,
                    )
                    spoken = str(result.get("message") or "Your appointment is confirmed.")
                    await self._speak_direct(
                        text=spoken,
                        turn_id=turn_id,
                        gen_id=gen_id,
                        direction=direction,
                    )
                    return True
                if pending_book.delivery_status == "interrupted":
                    # Never execute booking from an interrupted summary. Replay one
                    # concise summary and require fresh approval after verified playback.
                    pending_book.mark_summary_queued(gen_id)
                    self._session_metrics.log_event(
                        "booking_summary_replayed",
                        turn_id=turn_id,
                        generation_id=gen_id,
                        confirmation_id=pending_book.confirmation_id,
                        proposal_revision=pending_book.proposal_revision,
                        reason="interrupted_recovery",
                    )
                    await self._speak_direct(
                        text=pending_book.summary_prompt(),
                        turn_id=turn_id,
                        gen_id=gen_id,
                        direction=direction,
                    )
                    return True
            return False

        return False

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if direction != FrameDirection.DOWNSTREAM:
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, InterruptionFrame):
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, LLMContextFrame):
            messages = list(frame.context.get_messages())
            last_user = next(
                (m for m in reversed(messages) if m.get("role") == "user"),
                None,
            )
            user_text = str(last_user.get("content") or "").strip() if last_user else ""
            if self._idle_tracker is not None and user_text:
                self._idle_tracker.record_user_activity()

            if self._enable_interruption and user_text:
                if classify_interruption(user_text, is_final=True) == "stop_only":
                    self._session_metrics.log_event(
                        "turn_ignored",
                        reason="stop_command",
                    )
                    return

            rec = self._session_metrics.start_generation(user_message_ref=last_user)
            if self._on_termination_requested is not None and user_text and is_termination_command(user_text):
                self._on_termination_requested(rec.generation_id)
                return

            if user_text and await self._maybe_handle_pending_approval(
                user_text=user_text,
                turn_id=rec.turn_id,
                gen_id=rec.generation_id,
                direction=direction,
            ):
                return

            self._refresh_session_state_system_note(frame.context, user_text=user_text)
            trim_conversation_context(frame.context)
            _tag_frame(frame, turn_id=rec.turn_id, generation_id=rec.generation_id)
            await self.push_frame(frame, direction)
            return

        await self.push_frame(frame, direction)


# Guard only fabricated booking-success claims when no confirmed booking exists.
_UNOFFICIAL_BOOKING_APPROVAL_RE = re.compile(
    r"\byour\s+(?:appointment|consultation|booking)\s+is\s+(?:now\s+)?confirmed\b",
    re.IGNORECASE,
)


_CONFIRMED_STATUS_CLAIM_RE = re.compile(
    r"\byour\s+(?:appointment|consultation|booking)\s+is\s+(?:now\s+)?confirmed\b",
    re.IGNORECASE,
)


def _contains_unofficial_booking_approval(
    text: str,
    *,
    has_confirmed_booking: bool = False,
) -> bool:
    if not text or not _UNOFFICIAL_BOOKING_APPROVAL_RE.search(text):
        return False
    # Allow truthful status references when this session actually has a confirmed booking.
    if has_confirmed_booking:
        without_status = _CONFIRMED_STATUS_CLAIM_RE.sub("", text)
        return bool(_UNOFFICIAL_BOOKING_APPROVAL_RE.search(without_status))
    return True


class _OutboundEventProcessor(FrameProcessor):
    """Tracks generation-scoped LLM/TTS events and omits interrupted assistant history."""

    def __init__(
        self,
        *,
        session_id: str,
        session_metrics: SessionMetrics,
        context: LLMContext,
        on_turn_completed: Callable[[], None] | None = None,
        turnsense_state: TurnSenseSessionState | None = None,
        tool_executor: Any = None,
        idle_tracker: IdleSessionTracker | None = None,
    ) -> None:
        super().__init__()
        self._session_id = session_id
        self._session_metrics = session_metrics
        self._context = context
        self._on_turn_completed = on_turn_completed
        self._turnsense = turnsense_state
        self._tool_executor = tool_executor
        self._idle_tracker = idle_tracker
        self._active_gen_id: int | None = None
        self._active_turn_id: int | None = None
        self._assistant_buffer: list[str] = []
        self._offer_holdback: str = ""
        self._emitted_sentence_count: int = 0
        self._ended_sentence: bool = False
        self._repeated_offer_active: bool | None = None
        self._approval_guard_blocked: bool = False
        self._approval_holdback: str = ""
        self._blocked_approval_count: int = 0

    def _reset_offer_state(self) -> None:
        self._offer_holdback = ""
        self._emitted_sentence_count = 0
        self._ended_sentence = False
        self._repeated_offer_active = None
        self._approval_guard_blocked = False
        self._approval_holdback = ""

    def _has_confirmed_booking(self) -> bool:
        if self._tool_executor is None:
            return False
        mem = getattr(self._tool_executor, "memory", None)
        if mem is None:
            return False
        return any(
            rec.status == "confirmed"
            for rec in getattr(mem, "session_bookings", {}).values()
        )

    def _needs_unofficial_approval_guard(self) -> bool:
        if self._tool_executor is None:
            return False
        mem = getattr(self._tool_executor, "memory", None)
        if mem is None:
            return False
        return mem.active_confirmation() is None and mem.active_cancellation() is None

    def _replacement_for_blocked_approval(self) -> str:
        self._blocked_approval_count += 1
        return "I haven't booked that appointment yet."

    async def _emit_llm_text(self, text: str, *, turn_id: int, gen_id: int) -> None:
        """Push a vetted LLMTextFrame + partial transcript downstream to TTS."""
        if not text:
            return
        frame = LLMTextFrame(text=text)
        frame.append_to_context = False
        _tag_frame(frame, turn_id=turn_id, generation_id=gen_id)
        await self.push_frame(frame)
        await self.push_frame(
            OutputTransportMessageUrgentFrame(
                message=make_control_event(
                    "transcript",
                    session_id=self._session_id,
                    turn_id=turn_id,
                    generation_id=gen_id,
                    role="assistant",
                    text=text,
                    is_final=False,
                )
            )
        )

    def _turn_offer_context(self, gen_id: int) -> tuple[str, str]:
        prev_assistant = self._turnsense.last_assistant_text if self._turnsense is not None else ""
        rec = self._session_metrics.get_generation(gen_id)
        user_txt = ""
        if rec is not None and isinstance(rec.user_message_ref, dict):
            user_txt = str(rec.user_message_ref.get("content") or "")
        return prev_assistant, user_txt

    def _current_ids(self, frame: Frame) -> tuple[int, int]:
        meta_gen = frame.metadata.get("generation_id") if isinstance(frame.metadata, dict) else None
        if isinstance(meta_gen, int):
            rec = self._session_metrics.get_generation(meta_gen)
            if rec is not None:
                return rec.turn_id, rec.generation_id
        if self._active_gen_id is not None and self._active_turn_id is not None:
            return self._active_turn_id, self._active_gen_id
        rec = self._session_metrics.mark_llm_request_started()
        assert rec is not None
        self._active_gen_id = rec.generation_id
        self._active_turn_id = rec.turn_id
        return rec.turn_id, rec.generation_id

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, InterruptionFrame):
            # Clear local streaming buffer immediately on interruption.
            self._assistant_buffer.clear()
            self._reset_offer_state()
            self._active_gen_id = None
            self._active_turn_id = None
            if self._idle_tracker is not None:
                self._idle_tracker.clear_hold("llm")
            await self.push_frame(frame, direction)
            return

        if direction == FrameDirection.DOWNSTREAM:
            if isinstance(frame, LLMContextFrame):
                rec = self._session_metrics.mark_llm_request_started()
                if rec is not None:
                    self._active_gen_id = rec.generation_id
                    self._active_turn_id = rec.turn_id
                    _tag_frame(frame, turn_id=rec.turn_id, generation_id=rec.generation_id)
            elif isinstance(frame, LLMFullResponseStartFrame):
                self._assistant_buffer.clear()
                self._reset_offer_state()
                turn_id, gen_id = self._current_ids(frame)
                if self._session_metrics.is_generation_terminal_or_stale(gen_id):
                    return
                if self._idle_tracker is not None:
                    self._idle_tracker.begin_hold("llm")
                self._active_turn_id = turn_id
                self._active_gen_id = gen_id
                self._session_metrics.mark_llm_request_started(gen_id)
                _tag_frame(frame, turn_id=turn_id, generation_id=gen_id)
            elif isinstance(frame, LLMTextFrame) and frame.text:
                turn_id, gen_id = self._current_ids(frame)
                if self._session_metrics.is_generation_terminal_or_stale(gen_id):
                    self._session_metrics.record_stale_text_discarded(
                        gen_id, reason="cancelled_llm_token"
                    )
                    return
                if self._approval_guard_blocked:
                    # Already replaced this generation with a safe deterministic prompt.
                    self._assistant_buffer.append(frame.text)
                    return
                self._session_metrics.mark_llm_first_token(gen_id)
                self._session_metrics.enqueue_tts_generation(gen_id)
                self._assistant_buffer.append(frame.text)
                rec_sp = self._session_metrics.get_generation(gen_id)
                if rec_sp is not None and rec_sp.first_speakable_text_at is None:
                    from app.voice.streaming_tts import find_safe_phrase_boundary

                    if find_safe_phrase_boundary("".join(self._assistant_buffer)) is not None:
                        rec_sp.first_speakable_text_at = time.perf_counter()
                # Suppress blind append inside LLMAssistantAggregator; we insert
                # strictly after the originating user message on completed LLM output.
                frame.append_to_context = False
                _tag_frame(frame, turn_id=turn_id, generation_id=gen_id)

                # M7.4.3.6: Pre-TTS guard blocking unofficial booking approvals or
                # invented-name statements whenever no server-owned proposal exists.
                if self._needs_unofficial_approval_guard():
                    self._approval_holdback += frame.text
                    candidate_full = "".join(self._assistant_buffer)
                    if _contains_unofficial_booking_approval(candidate_full, has_confirmed_booking=self._has_confirmed_booking()):
                        self._approval_guard_blocked = True
                        replacement = self._replacement_for_blocked_approval()
                        self._session_metrics.log_event(
                            "unofficial_booking_approval_blocked",
                            turn_id=turn_id,
                            generation_id=gen_id,
                            reason="no_authoritative_proposal",
                            approval_blocked_reason="no_authoritative_proposal",
                        )
                        self._approval_holdback = ""
                        await self._emit_llm_text(replacement, turn_id=turn_id, gen_id=gen_id)
                        return
                    self._approval_holdback = ""

                from app.voice.speech_normalization import (
                    _SENTENCE_SPLIT_RE,
                    could_be_unsolicited_offer_prefix,
                    should_check_repeated_offer,
                )

                if self._repeated_offer_active is None:
                    prev_assistant, user_txt = self._turn_offer_context(gen_id)
                    self._repeated_offer_active = should_check_repeated_offer(
                        prev_assistant, user_text=user_txt
                    )

                if not self._repeated_offer_active:
                    await self.push_frame(frame, direction)
                    await self.push_frame(
                        OutputTransportMessageUrgentFrame(
                            message=make_control_event(
                                "transcript",
                                session_id=self._session_id,
                                turn_id=turn_id,
                                generation_id=gen_id,
                                role="assistant",
                                text=frame.text,
                                is_final=False,
                            )
                        )
                    )
                    return

                # Pre-TTS streaming hold-back: emit non-offer text immediately and hold
                # only a trailing sentence fragment that could match a repeated offer.
                self._offer_holdback += frame.text
                parts = _SENTENCE_SPLIT_RE.split(self._offer_holdback)
                to_emit = ""
                if len(parts) > 1:
                    # All segments before the last are guaranteed non-trailing sentences.
                    last_part = parts[-1]
                    cutoff = len(self._offer_holdback) - len(last_part)
                    to_emit = self._offer_holdback[:cutoff]
                    self._offer_holdback = last_part
                    self._emitted_sentence_count += len(parts) - 1
                    self._ended_sentence = True
                if self._emitted_sentence_count >= 1 or self._ended_sentence:
                    if not could_be_unsolicited_offer_prefix(self._offer_holdback):
                        to_emit += self._offer_holdback
                        self._offer_holdback = ""
                else:
                    # First sentence: stream immediately (repeated offer stripping only
                    # applies when at least one earlier sentence precedes the offer).
                    to_emit += self._offer_holdback
                    self._offer_holdback = ""
                if to_emit:
                    if to_emit.rstrip().endswith((".", "!", "?")):
                        self._ended_sentence = True
                        self._emitted_sentence_count = max(self._emitted_sentence_count, 1)
                    await self._emit_llm_text(to_emit, turn_id=turn_id, gen_id=gen_id)
                return
            elif isinstance(frame, LLMFullResponseEndFrame):
                if self._idle_tracker is not None:
                    self._idle_tracker.clear_hold("llm")
                turn_id, gen_id = self._current_ids(frame)
                rec = self._session_metrics.get_generation(gen_id)
                full_text = "".join(self._assistant_buffer).strip()
                self._assistant_buffer.clear()
                _tag_frame(frame, turn_id=turn_id, generation_id=gen_id)
                self._active_gen_id = None
                self._active_turn_id = None

                holdback = self._offer_holdback
                approval_holdback = self._approval_holdback
                was_approval_blocked = self._approval_guard_blocked
                self._reset_offer_state()

                # BaseOpenAILLMService emits LLMFullResponseEndFrame from its finally
                # block even after CancelledError; never finalize cancelled generations.
                if rec is not None and rec.is_terminal:
                    if rec.state in ("interrupted", "cancelled"):
                        cancel_ms = (
                            round((time.perf_counter() - rec.cancelled_at) * 1000.0, 2)
                            if rec.cancelled_at is not None
                            else None
                        )
                        self._session_metrics.log_event(
                            "llm_cancelled",
                            turn_id=rec.turn_id,
                            generation_id=rec.generation_id,
                            duration_ms=cancel_ms,
                        )
                    return

                if was_approval_blocked:
                    full_text = self._replacement_for_blocked_approval()
                elif full_text and self._needs_unofficial_approval_guard() and _contains_unofficial_booking_approval(full_text, has_confirmed_booking=self._has_confirmed_booking()):
                    full_text = self._replacement_for_blocked_approval()
                    self._session_metrics.log_event(
                        "unofficial_booking_approval_blocked",
                        turn_id=turn_id,
                        generation_id=gen_id,
                        reason="no_authoritative_proposal",
                        approval_blocked_reason="no_authoritative_proposal",
                    )
                    await self._emit_llm_text(full_text, turn_id=turn_id, gen_id=gen_id)
                elif approval_holdback:
                    await self._emit_llm_text(approval_holdback, turn_id=turn_id, gen_id=gen_id)

                if full_text:
                    from app.voice.speech_normalization import strip_repeated_unsolicited_offer

                    if not was_approval_blocked:
                        prev_assistant, user_txt = self._turn_offer_context(gen_id)
                        full_text, stripped_offer = strip_repeated_unsolicited_offer(
                            full_text,
                            prev_assistant,
                            user_text=user_txt,
                        )
                        if stripped_offer:
                            self._session_metrics.log_event(
                                "repeated_offer_suppressed",
                                turn_id=turn_id,
                                generation_id=gen_id,
                            )
                        elif holdback:
                            # Not a repeated offer: flush held-back fragment to TTS BEFORE end frame.
                            await self._emit_llm_text(holdback, turn_id=turn_id, gen_id=gen_id)
                    self._session_metrics.mark_llm_completed(gen_id, assistant_text=full_text)
                    if self._turnsense is not None:
                        self._turnsense.last_assistant_text = full_text
                        self._turnsense.last_assistant_asked_question = is_assistant_question(full_text)
                    if self._tool_executor is not None:
                        pending = self._tool_executor.memory.active_confirmation()
                        if pending is not None and pending.state == "awaiting_confirmation" and pending.summary_generation_id is None:
                            pending.mark_summary_queued(gen_id)
                            self._session_metrics.log_event(
                                "booking_summary_generation_created",
                                turn_id=turn_id,
                                generation_id=gen_id,
                                confirmation_id=pending.confirmation_id,
                                proposal_revision=pending.proposal_revision,
                            )
                    insert_assistant_reply_ordered(
                        self._context,
                        user_message_ref=rec.user_message_ref if rec else None,
                        content=full_text,
                    )
                    await self.push_frame(
                        OutputTransportMessageUrgentFrame(
                            message=make_control_event(
                                "transcript",
                                session_id=self._session_id,
                                turn_id=turn_id,
                                generation_id=gen_id,
                                role="assistant",
                                text=full_text,
                                is_final=True,
                            )
                        )
                    )
                else:
                    # Intermediate tool-call LLM passes emit empty text; keep the generation
                    # active when tools are enabled so the follow-up spoken pass owns it.
                    # Never silently mark an empty/failed response as completed.
                    if self._tool_executor is None:
                        self._session_metrics.mark_generation_failed(
                            gen_id,
                            error_code="empty_llm_response",
                            failure_status="empty_response",
                        )
                if self._on_turn_completed is not None and full_text:
                    self._on_turn_completed()
            elif isinstance(frame, TTSTextFrame) and frame.text:
                turn_id, gen_id = self._current_ids(frame)
                if self._session_metrics.is_generation_terminal_or_stale(gen_id):
                    self._session_metrics.record_stale_text_discarded(
                        gen_id, reason="cancelled_tts_text"
                    )
                    return
                frame.append_to_context = False
                self._session_metrics.mark_tts_first_text(gen_id)
                _tag_frame(frame, turn_id=turn_id, generation_id=gen_id)
            elif isinstance(frame, TTSAudioRawFrame) and frame.audio:
                turn_id, gen_id = self._current_ids(frame)
                if self._session_metrics.is_generation_terminal_or_stale(gen_id):
                    self._session_metrics.record_stale_audio_discarded(
                        gen_id, num_bytes=len(frame.audio), reason="cancelled_before_tts"
                    )
                    return
                self._session_metrics.mark_tts_first_audio(
                    gen_id, context_id=frame.context_id, num_bytes=len(frame.audio)
                )
                _tag_frame(frame, turn_id=turn_id, generation_id=gen_id)
        await self.push_frame(frame, direction)


class _PostTTSEventProcessor(FrameProcessor):
    """Correlates TTS frames/TTFB with generation identity, drops stale audio, and emits ``turn_completed``."""

    def __init__(
        self,
        *,
        session_id: str,
        session_metrics: SessionMetrics,
        tts_processor_name: str | None = None,
        idle_tracker: IdleSessionTracker | None = None,
        on_zero_audio: Callable[[Any], Any] | None = None,
    ) -> None:
        super().__init__()
        self._session_id = session_id
        self._session_metrics = session_metrics
        self._tts_processor_name = tts_processor_name
        self._idle_tracker = idle_tracker
        self._on_zero_audio = on_zero_audio
        self._saw_interruption_fence = False

    def _resolve_gen_id(self, frame: Frame) -> int | None:
        meta_gen = frame.metadata.get("generation_id") if isinstance(frame.metadata, dict) else None
        if isinstance(meta_gen, int):
            return meta_gen
        context_id = getattr(frame, "context_id", None)
        return self._session_metrics.resolve_generation_for_tts(context_id)

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, InterruptionFrame):
            if self._idle_tracker is not None:
                self._idle_tracker.clear_hold("tts")
            cleared = self._session_metrics.clear_stale_tombstones_on_fence()
            self._saw_interruption_fence = True
            self._session_metrics.log_event(
                "tts_cancelled_or_cleared",
                tombstones_cleared=cleared,
            )
            await self.push_frame(frame, direction)
            return

        if direction == FrameDirection.DOWNSTREAM:
            if isinstance(frame, TTSTextFrame):
                # Prevent LLMAssistantAggregator from appending a duplicate assistant message.
                frame.append_to_context = False
            if isinstance(frame, TTSStartedFrame):
                if self._idle_tracker is not None:
                    self._idle_tracker.begin_hold("tts")
                ctx_id = getattr(frame, "context_id", None)
                meta_gen = (
                    frame.metadata.get("generation_id")
                    if isinstance(frame.metadata, dict)
                    else None
                )
                gen_id: int | None
                if isinstance(meta_gen, int):
                    gen_id = meta_gen
                elif ctx_id and ctx_id in self._session_metrics._tts_context_to_gen:
                    gen_id = self._session_metrics._tts_context_to_gen[ctx_id]
                else:
                    gen_id = self._session_metrics.claim_pending_tts_generation(ctx_id)
                    if gen_id is None:
                        gen_id = self._resolve_gen_id(frame)
                if ctx_id and gen_id is not None and not self._session_metrics.is_generation_terminal_or_stale(gen_id):
                    self._session_metrics.bind_tts_context(ctx_id, gen_id)
                await self.push_frame(frame, direction)
                return

            if isinstance(frame, MetricsFrame):
                for item in frame.data:
                    if isinstance(item, TTFBMetricsData) and item.value > 0:
                        proc = item.processor or ""
                        is_tts = (
                            proc == self._tts_processor_name
                            if self._tts_processor_name
                            else "tts" in proc.lower()
                        )
                        if is_tts:
                            gen_id = self._resolve_gen_id(frame)
                            self._session_metrics.record_tts_ttfb_ms(
                                item.value * 1000.0, generation_id=gen_id
                            )
            elif isinstance(frame, TTSAudioRawFrame) and frame.audio:
                gen_id = self._resolve_gen_id(frame)
                if gen_id is None:
                    gen_id = self._session_metrics.claim_pending_tts_generation(frame.context_id)
                if gen_id is None:
                    if self._session_metrics.is_context_cancelled(frame.context_id):
                        reason = "cancelled_context_audio"
                    elif self._saw_interruption_fence:
                        reason = "post_fence_unknown_context"
                    else:
                        reason = "unattributed_no_pending_slot"
                    self._session_metrics.record_stale_audio_discarded(
                        None,
                        num_bytes=len(frame.audio),
                        reason=reason,
                    )
                    return
                if self._session_metrics.is_generation_terminal_or_stale(gen_id):
                    self._session_metrics.record_stale_audio_discarded(
                        gen_id,
                        num_bytes=len(frame.audio),
                        reason="cancelled_context_audio",
                    )
                    return
                self._saw_interruption_fence = False
                rec = self._session_metrics.get_generation(gen_id)
                assert rec is not None
                if frame.context_id:
                    self._session_metrics.bind_tts_context(frame.context_id, gen_id)
                self._session_metrics.mark_tts_first_audio(
                    gen_id, context_id=frame.context_id, num_bytes=len(frame.audio)
                )
                _tag_frame(frame, turn_id=rec.turn_id, generation_id=gen_id)
            elif isinstance(frame, TTSStoppedFrame):
                if self._idle_tracker is not None:
                    self._idle_tracker.clear_hold("tts")
                gen_id = self._resolve_gen_id(frame)
                rec = self._session_metrics.get_generation(gen_id) if gen_id is not None else None
                # TTS synthesis finished; do NOT mark browser playback completed here.
                # Emit turn_completed as a non-urgent frame ordered behind all PCM chunks so
                # GenerationOwnedOutputTransport confirms server_tx_completed after sending.
                # Fail-closed (M7.4.3.4): never emit turn_completed when zero PCM arrived.
                had_audio = (
                    rec is not None
                    and (rec.tts_pcm_bytes_received > 0 or rec.audio_bytes_sent > 0)
                )
                should_emit_tx_end = (
                    rec is not None
                    and not rec.is_cancelled_or_failed
                    and rec.tts_completed_at is None
                    and had_audio
                    and (rec.llm_completed_at is not None or rec.llm_request_started_at is None)
                )
                zero_audio_completed = (
                    rec is not None
                    and not rec.is_cancelled_or_failed
                    and not had_audio
                    and rec.superseded_by_generation_id is None
                    and (
                        rec.is_tool_response
                        or rec.is_tts_retry
                        or rec.llm_completed_at is not None
                        or rec.tts_first_text_at is not None
                    )
                )
                await self.push_frame(frame, direction)
                if should_emit_tx_end and rec is not None:
                    self._session_metrics.mark_tts_synthesis_completed(rec.generation_id)
                    await self.push_frame(
                        OutputTransportMessageFrame(
                            message=make_control_event(
                                "turn_completed",
                                session_id=self._session_id,
                                turn_id=rec.turn_id,
                                generation_id=rec.generation_id,
                            )
                        )
                    )
                elif zero_audio_completed and rec is not None:
                    self._session_metrics.mark_audio_completed_without_audio(
                        rec.generation_id,
                        context_id=getattr(frame, "context_id", None),
                        reason="tts_stopped_without_pcm",
                    )
                    if self._on_zero_audio is not None:
                        await self._on_zero_audio(rec)
                return
        await self.push_frame(frame, direction)


@dataclass(slots=True)
class VoicePipelineBundle:
    """Container for one session's isolated Pipecat pipeline and state."""

    session_id: str
    pipeline: Pipeline
    task: PipelineTask
    runner: PipelineRunner
    context: LLMContext
    metrics: SessionMetrics
    serializer: PCMWebSocketSerializer
    transport: GenerationOwnedWebsocketTransport
    stt: Any
    llm: Any
    tts: Any
    turnsense: TurnSenseSessionState | None = None
    tool_memory: Any = None
    tool_executor: Any = None
    audio_diagnostics: Any = None


def build_turn_strategies(
    user_speech_timeout: float = DEFAULT_USER_SPEECH_TIMEOUT_SECS,
    *,
    enable_vad: bool = False,
    enable_turnsense: bool = False,
    turnsense_state: TurnSenseSessionState | None = None,
    smart_turn_analyzer: Any = None,
    session_metrics: SessionMetrics | None = None,
) -> UserTurnStrategies:
    """Return turn strategies with optional Silero VAD, TurnSense, and Smart Turn V3.

    Both start strategies set ``enable_interruptions=False`` so our single
    authoritative coordinator owns interruption dispatch and prevents duplicates.
    """
    start: list[Any] = []
    if enable_vad:
        start.append(VADUserTurnStartStrategy(enable_interruptions=False))
    start.append(
        TranscriptionUserTurnStartStrategy(
            use_interim=True,
            enable_interruptions=False,
        )
    )
    if smart_turn_analyzer is not None:
        from pipecat.turns.user_stop.turn_analyzer_user_turn_stop_strategy import (
            TurnAnalyzerUserTurnStopStrategy,
        )

        stop_strategies: list[Any] = [
            TurnAnalyzerUserTurnStopStrategy(
                turn_analyzer=smart_turn_analyzer,
                wait_for_transcript=True,
            )
        ]
    else:
        stop_strategies = [
            TranscriptSpeechTimeoutStopStrategy(
                user_speech_timeout=user_speech_timeout,
                incomplete_extra_timeout=DEFAULT_INCOMPLETE_EXTRA_TIMEOUT_SECS,
                max_turn_wait=DEFAULT_MAX_TURN_WAIT_SECS,
                wait_for_transcript=True,
                turnsense_state=turnsense_state,
                enable_adaptive=enable_turnsense,
                session_metrics=session_metrics,
            )
        ]
    return UserTurnStrategies(start=start, stop=stop_strategies)


def create_default_services(
    settings: Settings,
    *,
    voice_id: str | None = None,
    session_id: str | None = None,
    session_metrics: SessionMetrics | None = None,
    agent_config: AgentConfig | None = None,
    enabled_tools: set[str] | None = None,
) -> tuple[Any, Any, DeepgramTTSService]:
    """Instantiate native Deepgram STT (default) or optional Gemini STT wrapper, resilient LLM, and Deepgram TTS."""
    settings.validate_provider_credentials()
    dg_key = settings.deepgram_api_key.get_secret_value()  # type: ignore[union-attr]
    selected_voice = voice_id or settings.deepgram_tts_en_model

    if settings.stt_primary_provider == "deepgram" and not settings.stt_fallback_enabled:
        dg_kwargs: dict[str, Any] = {
            "model": settings.deepgram_stt_model,
            "language": settings.deepgram_language,
            "interim_results": True,
            "punctuate": True,
            "smart_format": True,
            "endpointing": settings.deepgram_endpointing_ms,
            "utterance_end_ms": settings.deepgram_utterance_end_ms,
            "numerals": settings.deepgram_numerals,
        }
        if settings.deepgram_vad_events:
            dg_kwargs["extra"] = {"vad_events": True}
        keyterms_applied: list[str] = []
        if settings.deepgram_keyterms_enabled:
            from app.voice.stt_provider import build_deepgram_keyterms

            keyterms_applied = build_deepgram_keyterms(
                agent_config,
                enabled_tools=enabled_tools,
                max_terms=settings.deepgram_keyterms_max_terms,
            )
            if keyterms_applied:
                dg_kwargs["keyterm"] = keyterms_applied
        stt: Any = DeepgramSTTService(
            api_key=dg_key,
            encoding="linear16",
            channels=AUDIO_CHANNELS,
            sample_rate=AUDIO_IN_SAMPLE_RATE,
            settings=DeepgramSTTService.Settings(**dg_kwargs),
        )
        if session_metrics is not None:
            session_metrics.log_event(
                "deepgram_stt_configured",
                model=settings.deepgram_stt_model,
                language=settings.deepgram_language,
                endpointing_ms=settings.deepgram_endpointing_ms,
                utterance_end_ms=settings.deepgram_utterance_end_ms,
                numerals=settings.deepgram_numerals,
                vad_events=settings.deepgram_vad_events,
                keyterms_enabled=settings.deepgram_keyterms_enabled,
                keyterm_count=len(keyterms_applied),
            )
    else:
        from app.voice.stt_provider import build_stt_service

        stt = build_stt_service(
            settings,
            session_id=session_id or "session",
            session_metrics=session_metrics,
            agent_config=agent_config,
            enabled_tools=enabled_tools,
        )

    from app.voice.llm_provider import ResilientLLMService, build_llm_targets

    targets = build_llm_targets(settings)
    llm = ResilientLLMService(
        targets=targets,
        session_id=session_id or "session",
        session_metrics=session_metrics,
        request_timeout_seconds=settings.llm_request_timeout_seconds,
        first_content_timeout_seconds=settings.llm_first_content_timeout_seconds,
        total_first_content_budget_seconds=settings.llm_total_first_content_budget_seconds,
        failover_strategy=settings.llm_failover_strategy,
        max_failover_duration_seconds=settings.llm_max_failover_duration_seconds,
        turn_budget_seconds=settings.llm_turn_budget_seconds,
        cooldown_default_seconds=settings.llm_cooldown_default_seconds,
        cooldown_max_seconds=settings.llm_cooldown_max_seconds,
        max_completion_tokens=DEFAULT_MAX_COMPLETION_TOKENS,
        temperature=0.4,
    )

    from app.voice.streaming_tts import StreamingDeepgramTTSService

    def _on_tts_submit(ctx_id: str, _text: str) -> None:
        if session_metrics is None:
            return
        gen_id = session_metrics.resolve_generation_for_tts(ctx_id)
        if gen_id is None:
            cur = session_metrics.current_turn
            gen_id = cur.generation_id if cur is not None else None
        if gen_id is not None:
            rec = session_metrics.get_generation(gen_id)
            if rec is not None and rec.first_tts_submission_at is None:
                rec.first_tts_submission_at = time.perf_counter()

    tts_settings_kwargs: dict[str, Any] = {"voice": selected_voice}
    if settings.deepgram_tts_speed is not None and selected_voice.startswith("aura-2-"):
        tts_settings_kwargs["speed"] = settings.deepgram_tts_speed
    tts = StreamingDeepgramTTSService(
        api_key=dg_key,
        encoding="linear16",
        sample_rate=AUDIO_OUT_SAMPLE_RATE,
        settings=DeepgramTTSService.Settings(**tts_settings_kwargs),
        on_tts_submit=_on_tts_submit,
    )

    return stt, llm, tts


# Compatibility note: shares only the stateless ONNX InferenceSession across
# sessions using Pipecat 1.19.0 internal Silero fields (_model, _windows_since_reset,
# _low_confidence_windows). Re-verify test_shared_silero_onnx_session_isolates_per_session_state
# before upgrading pipecat-ai.
_SHARED_SILERO_SESSION: Any = None
_SHARED_SMART_TURN_SESSION: Any = None


def _get_shared_smart_turn_session() -> Any:
    """Lazily load and cache the stateless Smart Turn V3 ONNX InferenceSession.

    Only called when ``ENABLE_SMART_TURN=true`` so disabled runs never load
    Smart Turn weights.
    """
    global _SHARED_SMART_TURN_SESSION
    if _SHARED_SMART_TURN_SESSION is not None:
        return _SHARED_SMART_TURN_SESSION

    import onnxruntime as ort
    from importlib import resources as impresources

    model_name = "smart-turn-v3.2-cpu.onnx"
    package_path = "pipecat.audio.turn.smart_turn.data"
    try:
        with impresources.path(package_path, model_name) as model_path:
            path_str = str(model_path)
    except Exception:
        path_str = str(impresources.files(package_path).joinpath(model_name))

    so = ort.SessionOptions()
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.inter_op_num_threads = 1
    so.intra_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    _SHARED_SMART_TURN_SESSION = ort.InferenceSession(path_str, sess_options=so)
    return _SHARED_SMART_TURN_SESSION


def create_session_smart_turn_analyzer(*, sample_rate: int = AUDIO_IN_SAMPLE_RATE) -> Any:
    """Create a per-session Smart Turn V3 analyzer sharing only the stateless ONNX session."""
    from pipecat.audio.turn.smart_turn.base_smart_turn import BaseSmartTurn
    from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3

    session = _get_shared_smart_turn_session()
    analyzer = LocalSmartTurnAnalyzerV3.__new__(LocalSmartTurnAnalyzerV3)
    BaseSmartTurn.__init__(analyzer, sample_rate=sample_rate)
    analyzer._log_data = False
    analyzer._resampler = None
    analyzer._session = session
    return analyzer


def _get_shared_silero_session() -> Any:
    """Lazily load and cache the stateless Silero ONNX InferenceSession.

    Only called when ``ENABLE_VAD=true`` so ``ENABLE_VAD=false`` never imports
    ONNX Runtime or loads model weights.
    """
    global _SHARED_SILERO_SESSION
    if _SHARED_SILERO_SESSION is not None:
        return _SHARED_SILERO_SESSION

    import onnxruntime
    from importlib import resources as impresources

    model_name = "silero_vad.onnx"
    package_path = "pipecat.audio.vad.data"
    try:
        with impresources.path(package_path, model_name) as model_path:
            path_str = str(model_path)
    except Exception:
        path_str = str(impresources.files(package_path).joinpath(model_name))

    opts = onnxruntime.SessionOptions()
    opts.inter_op_num_threads = 1
    opts.intra_op_num_threads = 1
    if "CPUExecutionProvider" in onnxruntime.get_available_providers():
        _SHARED_SILERO_SESSION = onnxruntime.InferenceSession(
            path_str, providers=["CPUExecutionProvider"], sess_options=opts
        )
    else:
        _SHARED_SILERO_SESSION = onnxruntime.InferenceSession(path_str, sess_options=opts)
    return _SHARED_SILERO_SESSION


def create_session_silero_vad_analyzer(*, sample_rate: int, params: Any) -> Any:
    """Create a per-session SileroVADAnalyzer sharing only the read-only ONNX session.

    Every mutable field (recurrent ``_state``, ``_context``, ``_vad_buffer``,
    ``_volume_tracker``, ``_prev_volume``, counters, and ``_vad_state``) is freshly
    allocated per session so speech state can never leak across callers.
    """
    from pipecat.audio.vad.silero import SileroOnnxModel, SileroVADAnalyzer
    from pipecat.audio.vad.vad_analyzer import VADAnalyzer

    session = _get_shared_silero_session()

    model = SileroOnnxModel.__new__(SileroOnnxModel)
    model.session = session
    model.sample_rates = [8000, 16000]
    model.reset_states()

    analyzer = SileroVADAnalyzer.__new__(SileroVADAnalyzer)
    VADAnalyzer.__init__(analyzer, sample_rate=sample_rate, params=params)
    analyzer._model = model
    analyzer._windows_since_reset = 0
    analyzer._low_confidence_windows = 0
    return analyzer


async def queue_greeting_speech(bundle: Any, greeting: str) -> int | None:
    """Speak a static agent greeting once via TTS without invoking the LLM.

    Uses an explicit generation record with ``turn_id=0`` so user barge-in,
    stale audio rejection, and playback completion work identically to replies.
    """
    text = greeting.strip()
    if not text:
        return None
    metrics = getattr(bundle, "metrics", None)
    context = getattr(bundle, "context", None)
    task = getattr(bundle, "task", None)
    session_id = getattr(bundle, "session_id", "")
    if metrics is None or task is None:
        return None

    rec = metrics.start_generation(turn_id=0, user_message_ref=None)
    metrics.enqueue_tts_generation(rec.generation_id)
    if context is not None:
        insert_assistant_reply_ordered(context, user_message_ref=None, content=text)

    await task.queue_frame(
        OutputTransportMessageUrgentFrame(
            message=make_control_event(
                "transcript",
                session_id=session_id,
                turn_id=rec.turn_id,
                generation_id=rec.generation_id,
                role="assistant",
                text=text,
                is_final=True,
            )
        )
    )
    speak_frame = TTSSpeakFrame(text=text, append_to_context=False)
    speak_frame.metadata = {
        "turn_id": rec.turn_id,
        "generation_id": rec.generation_id,
    }
    await task.queue_frame(speak_frame)
    return rec.generation_id


def build_voice_pipeline(
    *,
    websocket: Any,
    session_id: str,
    settings: Settings,
    agent_config: AgentConfig | None = None,
    metrics: SessionMetrics | None = None,
    services: tuple[Any, Any, Any] | None = None,
    on_serializer_error: Callable[[str, str], None] | None = None,
    on_end_session: Callable[[], None] | None = None,
    on_termination_requested: Callable[[int], None] | None = None,
    retriever: Any = None,
    user_id: uuid.UUID | None = None,
    has_ready_documents: bool = False,
    tool_executor: Any = None,
    enabled_tools: set[str] | None = None,
    idle_tracker: IdleSessionTracker | None = None,
) -> VoicePipelineBundle:
    """Build an isolated single-session Pipecat pipeline.

    Pass ``services=(stt, llm, tts)`` in tests to avoid live provider calls.
    """
    session_metrics = metrics or SessionMetrics(session_id=session_id)
    session_metrics.vad_enabled = bool(settings.enable_vad)
    session_metrics.diagnostic_logs = bool(settings.enable_diagnostic_logs)
    turnsense_state = TurnSenseSessionState(session_id=session_id)
    empty_recovery = EmptyTranscriptRecoveryState()

    def _on_stale_audio(gen_id: int | None, num_bytes: int, reason: str) -> None:
        session_metrics.record_stale_audio_discarded(gen_id, num_bytes=num_bytes, reason=reason)

    def _on_playback_paused(gen_id: int, cand_id: int | None) -> None:
        cand = turnsense_state.active_candidate
        now = time.perf_counter()
        if cand is not None and cand.generation_id == gen_id:
            if cand_id is None or cand.candidate_id == cand_id:
                cand.pause_confirmed_at = now
        session_metrics.log_event(
            "playback_pause_confirmed",
            generation_id=gen_id,
            candidate_id=cand_id,
        )

    def _on_playback_resumed(gen_id: int, cand_id: int | None) -> None:
        session_metrics.log_event(
            "playback_resumed",
            generation_id=gen_id,
            candidate_id=cand_id,
        )

    def _on_playback_cleared(gen_id: int, cand_id: int | None) -> None:
        session_metrics.log_event(
            "playback_cleared",
            generation_id=gen_id,
            candidate_id=cand_id,
        )

    def _on_server_tx_completed(gen_id: int) -> None:
        session_metrics.mark_server_tx_completed(gen_id)
        if tool_executor is not None:
            pending = tool_executor.memory.active_confirmation()
            if (
                pending is not None
                and pending.state == "awaiting_confirmation"
                and pending.summary_generation_id == gen_id
            ):
                pending.mark_summary_tx_completed(gen_id)
            pending_cancel = tool_executor.memory.active_cancellation()
            if (
                pending_cancel is not None
                and pending_cancel.state == "awaiting_confirmation"
                and pending_cancel.summary_generation_id == gen_id
            ):
                pending_cancel.mark_summary_tx_completed(gen_id)

    def _on_playback_completed(gen_id: int) -> None:
        cand = turnsense_state.active_candidate
        if cand is not None and cand.generation_id == gen_id and not cand.is_terminal:
            turnsense_state.record_terminal(
                cand,
                state="cancelled",
                reason="generation_completed",
                now=time.perf_counter(),
            )
        verified_gen = session_metrics.acknowledge_browser_playback_completed(gen_id)
        if verified_gen and tool_executor is not None:
            pending = tool_executor.memory.active_confirmation()
            if (
                pending is not None
                and pending.state == "awaiting_confirmation"
                and pending.summary_generation_id == gen_id
            ):
                ok, rej_reason = pending.mark_summary_playback_verified(
                    gen_id,
                    session_id=session_id,
                )
                if ok:
                    session_metrics.log_event(
                        "booking_summary_playback_verified",
                        generation_id=gen_id,
                        confirmation_id=pending.confirmation_id,
                        proposal_revision=pending.proposal_revision,
                    )
                else:
                    session_metrics.log_event(
                        "booking_approval_rejected",
                        generation_id=gen_id,
                        confirmation_id=pending.confirmation_id,
                        reason=rej_reason,
                    )
            pending_cancel = tool_executor.memory.active_cancellation()
            if (
                pending_cancel is not None
                and pending_cancel.state == "awaiting_confirmation"
                and pending_cancel.summary_generation_id == gen_id
            ):
                ok, rej_reason = pending_cancel.mark_summary_playback_verified(
                    gen_id,
                    session_id=session_id,
                )
                if ok:
                    session_metrics.log_event(
                        "cancellation_summary_playback_verified",
                        generation_id=gen_id,
                        confirmation_id=pending_cancel.confirmation_id,
                        proposal_revision=pending_cancel.proposal_revision,
                    )
                else:
                    session_metrics.log_event(
                        "cancellation_approval_rejected",
                        generation_id=gen_id,
                        confirmation_id=pending_cancel.confirmation_id,
                        reason=rej_reason,
                    )

    from app.voice.audio_diagnostics import AudioStreamDiagnostics

    audio_diagnostics = AudioStreamDiagnostics(
        input_sample_rate=AUDIO_IN_SAMPLE_RATE,
        output_sample_rate=AUDIO_OUT_SAMPLE_RATE,
        channel_count=AUDIO_CHANNELS,
        enabled=settings.enable_audio_diagnostics,
    )

    serializer = PCMWebSocketSerializer(
        session_id=session_id,
        max_message_bytes=settings.max_ws_message_bytes,
        audio_in_sample_rate=AUDIO_IN_SAMPLE_RATE,
        audio_out_sample_rate=AUDIO_OUT_SAMPLE_RATE,
        on_error=on_serializer_error,
        on_audio_serialized=session_metrics.record_audio_serialized,
        on_stale_audio=_on_stale_audio,
        is_generation_valid=session_metrics.is_generation_allowed_for_audio,
        on_end_session=on_end_session,
        on_playback_completed=_on_playback_completed,
        on_playback_paused=_on_playback_paused,
        on_playback_resumed=_on_playback_resumed,
        on_playback_cleared=_on_playback_cleared,
        audio_diagnostics=audio_diagnostics,
    )
    transport = GenerationOwnedWebsocketTransport(
        websocket=websocket,
        params=FastAPIWebsocketParams(
            audio_in_enabled=True,
            audio_in_sample_rate=AUDIO_IN_SAMPLE_RATE,
            audio_in_channels=AUDIO_CHANNELS,
            audio_out_enabled=True,
            audio_out_sample_rate=AUDIO_OUT_SAMPLE_RATE,
            audio_out_channels=AUDIO_CHANNELS,
            audio_out_auto_silence=False,
            add_wav_header=False,
            serializer=serializer,
            allowed_origins=settings.cors_origins,
            ws_close_timeout=0.5,
        ),
        is_generation_valid=session_metrics.is_generation_allowed_for_audio,
        on_audio_queued=lambda gid, pb, og: session_metrics.record_audio_queued(
            gid, pending_bytes=pb, oldest_queued_gen_id=og
        ),
        on_audio_dequeued=lambda gid, qw, cg: session_metrics.record_audio_dequeued(
            gid, queue_wait_ms=qw, current_tx_gen_id=cg
        ),
        on_audio_send_succeeded=session_metrics.record_audio_send_succeeded,
        on_server_tx_completed=_on_server_tx_completed,
        on_stale_audio=_on_stale_audio,
        on_flush_stale_summaries=session_metrics.flush_stale_audio_summaries,
    )

    selected_voice = agent_config.voice_id if agent_config is not None else settings.deepgram_tts_en_model
    active_tools_for_stt = set(enabled_tools) if (tool_executor is not None and enabled_tools) else None
    stt, llm, tts = (
        services
        if services is not None
        else create_default_services(
            settings,
            voice_id=selected_voice,
            session_id=session_id,
            session_metrics=session_metrics,
            agent_config=agent_config,
            enabled_tools=active_tools_for_stt,
        )
    )

    vad_analyzer: Any = None
    if settings.enable_vad:
        # Lazy import so ENABLE_VAD=false never imports ONNX Runtime or loads Silero weights.
        from pipecat.audio.vad.vad_analyzer import VADParams

        vad_init_start = time.perf_counter()
        vad_analyzer = create_session_silero_vad_analyzer(
            sample_rate=AUDIO_IN_SAMPLE_RATE,
            params=VADParams(
                confidence=settings.vad_confidence,
                start_secs=settings.vad_start_secs,
                stop_secs=settings.vad_stop_secs,
                min_volume=settings.vad_min_volume,
            ),
        )
        vad_init_ms = round((time.perf_counter() - vad_init_start) * 1000.0, 2)
        session_metrics.log_event(
            "vad_initialized",
            duration_ms=vad_init_ms,
            confidence=settings.vad_confidence,
            start_secs=settings.vad_start_secs,
            stop_secs=settings.vad_stop_secs,
            min_volume=settings.vad_min_volume,
        )

    smart_turn_analyzer: Any = None
    if settings.enable_smart_turn and settings.enable_vad:
        try:
            st_start = time.perf_counter()
            smart_turn_analyzer = create_session_smart_turn_analyzer(sample_rate=AUDIO_IN_SAMPLE_RATE)
            session_metrics.log_event(
                "smart_turn_initialized",
                duration_ms=round((time.perf_counter() - st_start) * 1000.0, 2),
            )
        except Exception as exc:
            smart_turn_analyzer = None
            session_metrics.log_event(
                "smart_turn_init_failed",
                exception_type=type(exc).__name__,
            )

    # Independent conversation context per session with dynamic agent prompt.
    active_tools = set(enabled_tools) if (tool_executor is not None and enabled_tools) else None
    tools_schema = None
    if active_tools:
        from app.tools.registry import build_pipecat_tools_schema

        tools_schema = build_pipecat_tools_schema(active_tools)
    system_prompt = compose_system_prompt(
        agent_config,
        enabled_tools=active_tools,
        timezone_name=getattr(settings, "business_timezone", "Asia/Kolkata"),
    )
    if tools_schema is not None:
        context = LLMContext(
            messages=[{"role": "system", "content": system_prompt}],
            tools=tools_schema,
        )
    else:
        context = LLMContext(messages=[{"role": "system", "content": system_prompt}])
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            user_turn_strategies=build_turn_strategies(
                enable_vad=settings.enable_vad,
                enable_turnsense=settings.enable_turnsense,
                turnsense_state=turnsense_state,
                smart_turn_analyzer=smart_turn_analyzer,
                session_metrics=session_metrics,
            ),
            vad_analyzer=vad_analyzer,
            user_turn_stop_timeout=3.0,
        ),
    )

    inbound_tap = _InboundEventProcessor(
        session_id=session_id,
        session_metrics=session_metrics,
        enable_interruption=settings.enable_interruption,
        enable_turnsense=settings.enable_turnsense,
        turnsense_state=turnsense_state,
        candidate_timeout_ms=settings.turnsense_candidate_timeout_ms,
        pause_delay_ms=settings.turnsense_pause_delay_ms,
        max_pause_ms=settings.turnsense_max_pause_ms,
        min_speech_ms=settings.turnsense_min_speech_ms,
        tool_executor=tool_executor,
        idle_tracker=idle_tracker,
        empty_recovery=empty_recovery,
        stt_service=stt,
    )
    pre_llm_tap = _PreLLMEventProcessor(
        session_id=session_id,
        session_metrics=session_metrics,
        context=context,
        enable_interruption=settings.enable_interruption,
        retriever=retriever,
        user_id=user_id,
        agent_config=agent_config,
        has_ready_documents=has_ready_documents,
        tool_executor=tool_executor,
        enabled_tools=active_tools,
        idle_tracker=idle_tracker,
        turnsense_state=turnsense_state,
        on_termination_requested=on_termination_requested,
        rag_ack_enabled=settings.rag_ack_enabled,
        rag_ack_delay_seconds=settings.rag_ack_delay_seconds,
        rag_ack_max_words=settings.rag_ack_max_words,
        rag_ack_cooldown_seconds=settings.rag_ack_cooldown_seconds,
    )
    outbound_tap = _OutboundEventProcessor(
        session_id=session_id,
        session_metrics=session_metrics,
        context=context,
        turnsense_state=turnsense_state,
        tool_executor=tool_executor,
        idle_tracker=idle_tracker,
    )
    async def _handle_zero_audio_recovery(rec: Any) -> None:
        # Bounded single-retry TTS recovery for substantive responses (M7.4.3.4).
        # Never repeats business tool execution or replays partially delivered audio.
        text_to_retry = (getattr(rec, "spoken_text", "") or getattr(rec, "assistant_text", "")).strip()
        latest_turn = session_metrics._latest_committed_turn_id or session_metrics._active_user_turn_id
        turn_still_current = (
            latest_turn is None
            or rec.turn_id == latest_turn
            or (rec.turn_id == 0 and latest_turn == 0)
        )
        flush_stats_fn = getattr(tts, "flush_stats", None)
        has_flush_budget = True
        if callable(flush_stats_fn):
            fs = flush_stats_fn()
            if isinstance(fs, dict):
                has_flush_budget = int(fs.get("in_window", 0)) < int(fs.get("max_per_window", 20))
        eligible = (
            bool(text_to_retry)
            and not rec.is_error_announcement
            and not rec.is_tool_acknowledgement
            and not rec.is_retrieval_acknowledgement
            and not rec.is_tts_retry
            and rec.tts_retry_count == 0
            and rec.audio_bytes_sent == 0
            and rec.tts_pcm_bytes_received == 0
            and not rec.is_cancelled_or_failed
            and turn_still_current
            and has_flush_budget
        )
        if eligible:
            retry_rec = session_metrics.start_tts_retry_generation(
                source_generation_id=rec.generation_id
            )
            if retry_rec is not None:
                if tool_executor is not None:
                    pending = tool_executor.memory.active_confirmation()
                    if (
                        pending is not None
                        and pending.state == "awaiting_confirmation"
                        and pending.summary_generation_id == rec.generation_id
                    ):
                        pending.mark_summary_queued(retry_rec.generation_id)
                    pending_cancel = tool_executor.memory.active_cancellation()
                    if (
                        pending_cancel is not None
                        and pending_cancel.state == "awaiting_confirmation"
                        and pending_cancel.summary_generation_id == rec.generation_id
                    ):
                        pending_cancel.mark_summary_queued(retry_rec.generation_id)
                await task.queue_frame(
                    OutputTransportMessageUrgentFrame(
                        message=make_control_event(
                            "transcript",
                            session_id=session_id,
                            turn_id=retry_rec.turn_id,
                            generation_id=retry_rec.generation_id,
                            role="assistant",
                            text=text_to_retry,
                            is_final=True,
                        )
                    )
                )
                retry_frame = TTSSpeakFrame(text=text_to_retry, append_to_context=False)
                if isinstance(retry_frame.metadata, dict):
                    retry_frame.metadata["turn_id"] = retry_rec.turn_id
                    retry_frame.metadata["generation_id"] = retry_rec.generation_id
                    retry_frame.metadata["tts_retry"] = True
                await task.queue_frame(retry_frame)
                return

        session_metrics.tts_retry_failed += 1
        session_metrics.log_event(
            "tts_retry_failed",
            turn_id=rec.turn_id,
            generation_id=rec.generation_id,
            reason=(
                "retry_already_attempted"
                if rec.is_tts_retry or rec.tts_retry_count >= 1
                else "not_eligible"
            ),
        )
        await task.queue_frame(
            OutputTransportMessageUrgentFrame(
                message=make_control_event(
                    "error",
                    session_id=session_id,
                    code="tts_audio_delivery_failed",
                    message="I couldn't deliver the spoken audio for that reply. Please check the transcript or repeat your request.",
                    fatal=False,
                )
            )
        )

    post_tts_tap = _PostTTSEventProcessor(
        session_id=session_id,
        session_metrics=session_metrics,
        tts_processor_name=getattr(tts, "name", None),
        idle_tracker=idle_tracker,
        on_zero_audio=_handle_zero_audio_recovery,
    )

    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            inbound_tap,
            user_aggregator,
            pre_llm_tap,
            llm,
            outbound_tap,
            tts,
            post_tts_tap,
            transport.output(),
            assistant_aggregator,
        ]
    )

    task = PipelineTask(
        pipeline,
        params=PipelineParams(
            audio_in_sample_rate=AUDIO_IN_SAMPLE_RATE,
            audio_out_sample_rate=AUDIO_OUT_SAMPLE_RATE,
            enable_metrics=True,
            enable_usage_metrics=False,
        ),
        processor_unusable_policy=ProcessorUnusablePolicy.CANCEL,
        idle_timeout_secs=None,
        check_dangling_tasks=True,
    )

    # Never install signal handlers inside FastAPI / Uvicorn.
    runner = PipelineRunner(
        handle_sigint=False,
        handle_sigterm=False,
        check_dangling_tasks=True,
    )

    # Register ONLY the agent's enabled LLM-callable business tools via native Pipecat API.
    if tool_executor is not None and active_tools and hasattr(llm, "register_function"):
        from pipecat.frames.frames import FunctionCallResultProperties
        from app.tools.registry import TOOL_REGISTRY

        async def _emit_tool_ws_event(payload: dict[str, Any]) -> None:
            await task.queue_frame(OutputTransportMessageUrgentFrame(message=payload))

        tool_executor._emit_event = _emit_tool_ws_event

        for t_name in sorted(active_tools):
            spec = TOOL_REGISTRY.get(t_name)
            if spec is None or not spec.llm_callable:
                continue

            def _make_handler(bound_name: str, bound_classification: str):
                async def _tool_handler(params: Any) -> None:
                    cur = session_metrics.current_turn
                    t_id = cur.turn_id if cur is not None else session_metrics.ensure_user_turn()
                    g_id = cur.generation_id if cur is not None else 0
                    tool_started_at = time.perf_counter()
                    ack_task: asyncio.Task[None] | None = None
                    ack_delay = getattr(settings, "tool_ack_delay_seconds", 0.9)

                    async def _delayed_ack() -> None:
                        try:
                            await asyncio.sleep(ack_delay)
                            if g_id and session_metrics.is_generation_terminal_or_stale(g_id):
                                return
                            # Skip duplicate acknowledgement if the LLM already spoke one inline
                            # alongside its tool call (e.g. Cloudflare PhoneLLM).
                            inline_fn = getattr(llm, "has_inline_tool_ack", None)
                            if callable(inline_fn) and inline_fn(g_id or None):
                                return
                            ack_fn = getattr(session_metrics, "start_tool_ack_generation", None)
                            if callable(ack_fn):
                                ack_rec = ack_fn(
                                    turn_id=t_id,
                                    source_generation_id=g_id or None,
                                )
                            else:
                                ack_rec = session_metrics.start_error_announcement_generation(
                                    turn_id=t_id,
                                    source_generation_id=g_id or None,
                                )
                                ack_rec.is_error_announcement = False
                            # Reserve a pending FIFO TTS slot so _PostTTSEventProcessor never
                            # drops the slow-tool ack audio as unattributed.
                            session_metrics.enqueue_tts_generation(ack_rec.generation_id)
                            ack_ms = round((time.perf_counter() - tool_started_at) * 1000.0, 2)
                            session_metrics.log_event(
                                "tool_ack_sent",
                                turn_id=t_id,
                                generation_id=ack_rec.generation_id,
                                tool_name=bound_name,
                                tool_ack_latency_ms=ack_ms,
                            )
                            sf = TTSSpeakFrame(text=TOOL_ACK_MESSAGE, append_to_context=False)
                            if isinstance(sf.metadata, dict):
                                sf.metadata["turn_id"] = t_id
                                sf.metadata["generation_id"] = ack_rec.generation_id
                                sf.metadata["tool_ack"] = True
                            await task.queue_frame(sf)
                        except asyncio.CancelledError:
                            return

                    if bound_classification == "read_only" and ack_delay > 0:
                        ack_task = asyncio.create_task(_delayed_ack())
                    if idle_tracker is not None:
                        idle_tracker.begin_hold("tool")
                    try:
                        last_user_msg = next(
                            (m for m in reversed(context.get_messages()) if m.get("role") == "user"),
                            None,
                        )
                        source_user_transcript = (
                            str(last_user_msg.get("content") or "").strip()
                            if isinstance(last_user_msg, dict)
                            else None
                        )
                        result = await tool_executor.execute_llm_tool(
                            tool_name=bound_name,
                            tool_call_id=params.tool_call_id,
                            raw_arguments=params.arguments,
                            turn_id=t_id,
                            generation_id=g_id,
                            source_user_transcript=source_user_transcript,
                            source_user_turn_id=t_id,
                        )
                    finally:
                        if ack_task is not None and not ack_task.done():
                            ack_task.cancel()
                            try:
                                await ack_task
                            except asyncio.CancelledError:
                                pass
                        if idle_tracker is not None:
                            idle_tracker.end_hold("tool")
                    tool_result_received_at = time.perf_counter()
                    session_metrics.log_event(
                        "tool_result_received",
                        turn_id=t_id,
                        generation_id=g_id,
                        tool_call_id=params.tool_call_id,
                        result_status=result.get("status") if isinstance(result, dict) else None,
                    )

                    # Deterministic spoken delivery for structured business tool results so
                    # the substantive answer is ALWAYS spoken automatically even when an inline
                    # or delayed acknowledgement already completed the originating generation.
                    from app.tools.spoken import render_spoken_tool_result

                    spoken_text = (
                        render_spoken_tool_result(
                            bound_name,
                            result,
                            timezone_name=getattr(settings, "business_timezone", "Asia/Kolkata"),
                        )
                        if isinstance(result, dict)
                        else None
                    )
                    if spoken_text:
                        session_metrics.log_event(
                            "tool_response_strategy_selected",
                            turn_id=t_id,
                            generation_id=g_id,
                            tool_call_id=params.tool_call_id,
                            strategy="deterministic_direct",
                        )
                        resp_rec = session_metrics.start_tool_response_generation(
                            turn_id=t_id,
                            source_generation_id=g_id or None,
                            tool_call_id=params.tool_call_id,
                            strategy="deterministic_direct",
                            tool_result_received_at=tool_result_received_at,
                        )
                        resp_rec.spoken_text = spoken_text
                        resp_rec.assistant_text = spoken_text
                        # Track confirmation summary delivery state.
                        mem = getattr(tool_executor, "memory", None)
                        if mem is not None:
                            should_queue_summary = not (
                                isinstance(result, dict)
                                and result.get("reused")
                                and result.get("already_delivered")
                                and not result.get("replayed")
                            )
                            if isinstance(result, dict) and result.get("status") == "confirmation_required":
                                pending = mem.active_confirmation()
                                if pending is not None and pending.state == "awaiting_confirmation" and should_queue_summary:
                                    pending.mark_summary_queued(resp_rec.generation_id, turn_id=t_id)
                                    session_metrics.log_event(
                                        "booking_summary_generation_created",
                                        turn_id=t_id,
                                        generation_id=resp_rec.generation_id,
                                        confirmation_id=pending.confirmation_id,
                                        proposal_revision=pending.proposal_revision,
                                    )
                            elif isinstance(result, dict) and result.get("status") == "cancellation_confirmation_required":
                                pending_cancel = mem.active_cancellation()
                                if pending_cancel is not None and pending_cancel.state == "awaiting_confirmation" and should_queue_summary:
                                    pending_cancel.mark_summary_queued(resp_rec.generation_id, turn_id=t_id)
                                    session_metrics.log_event(
                                        "cancellation_summary_generation_created",
                                        turn_id=t_id,
                                        generation_id=resp_rec.generation_id,
                                        confirmation_id=pending_cancel.confirmation_id,
                                        proposal_revision=pending_cancel.proposal_revision,
                                    )
                        if turnsense_state is not None:
                            turnsense_state.last_assistant_text = spoken_text
                            turnsense_state.last_assistant_asked_question = is_assistant_question(spoken_text)
                        # F-10: Append tool result BEFORE the deterministic assistant spoken reply
                        # so conversation history strictly maintains tool -> assistant order.
                        await params.result_callback(
                            result,
                            properties=FunctionCallResultProperties(run_llm=False),
                        )
                        insert_assistant_reply_ordered(context, user_message_ref=None, content=spoken_text)
                        # If the superseded inline generation never delivered audio to the browser,
                        # emit a superseded interruption event so the frontend removes/finalizes
                        # any dangling "live" interim assistant bubble (M7.4.3.5).
                        if g_id:
                            src_rec = session_metrics.get_generation(g_id)
                            if src_rec is not None and src_rec.audio_bytes_sent <= 0:
                                await task.queue_frame(
                                    OutputTransportMessageUrgentFrame(
                                        message=make_control_event(
                                            "interruption",
                                            session_id=session_id,
                                            turn_id=t_id,
                                            generation_id=g_id,
                                            reason="superseded",
                                        )
                                    )
                                )
                        session_metrics.log_event(
                            "tool_result_context_appended",
                            turn_id=t_id,
                            generation_id=resp_rec.generation_id,
                            tool_call_id=params.tool_call_id,
                            strategy="deterministic_direct",
                        )
                        # Emit transcript + TTSSpeakFrame through the single shared FIFO TTS path.
                        await _emit_transaction_speech(
                            session_id=session_id,
                            session_metrics=session_metrics,
                            context=context,
                            turn_id=t_id,
                            gen_id=resp_rec.generation_id,
                            text=spoken_text,
                            send_frame=task.queue_frame,
                            turnsense_state=turnsense_state,
                            extra_metadata={
                                "tool_response": True,
                                "tool_call_id": params.tool_call_id,
                            },
                            append_context=False,
                        )
                        session_metrics.log_event(
                            "tool_response_tts_submitted",
                            turn_id=t_id,
                            generation_id=resp_rec.generation_id,
                            tool_call_id=params.tool_call_id,
                            strategy="deterministic_direct",
                        )
                    else:
                        session_metrics.log_event(
                            "tool_response_strategy_selected",
                            turn_id=t_id,
                            generation_id=g_id,
                            tool_call_id=params.tool_call_id,
                            strategy="llm_continuation",
                        )
                        session_metrics.log_event(
                            "tool_continuation_requested",
                            turn_id=t_id,
                            generation_id=g_id,
                            tool_call_id=params.tool_call_id,
                        )
                        # Keep frontend knowledge_sources event intact, but omit duplicate
                        # `sources` metadata from the LLM-visible tool result payload.
                        llm_result = (
                            {k: v for k, v in result.items() if k != "sources"}
                            if bound_name == "search_knowledge" and isinstance(result, dict)
                            else result
                        )
                        await params.result_callback(
                            llm_result,
                            properties=FunctionCallResultProperties(run_llm=True),
                        )

                return _tool_handler

            llm.register_function(
                t_name,
                _make_handler(t_name, spec.classification),
                cancel_on_interruption=True,
                timeout_secs=spec.timeout_seconds,
            )

    @user_aggregator.event_handler("on_user_turn_started")
    async def _on_user_turn_started(_agg: Any, strategy: Any) -> None:
        if idle_tracker is not None:
            idle_tracker.record_user_activity()
        turn_id = session_metrics.ensure_user_turn()
        if isinstance(strategy, VADUserTurnStartStrategy):
            session_metrics.log_event("vad_speech_started", turn_id=turn_id)
            if settings.enable_interruption:
                if settings.enable_turnsense:
                    await inbound_tap.start_interruption_candidate(source="vad_speech_onset")
                else:
                    await inbound_tap.trigger_interruption(
                        source="vad_speech_onset",
                        reason="vad_speech_onset",
                    )
        await task.queue_frame(
            OutputTransportMessageUrgentFrame(
                message=make_control_event(
                    "turn_started",
                    session_id=session_id,
                    turn_id=turn_id,
                )
            )
        )

    @user_aggregator.event_handler("on_user_turn_stopped")
    async def _on_user_turn_stopped(_agg: Any, _strategy: Any, message: Any) -> None:
        turn_id = session_metrics.ensure_user_turn()
        if settings.enable_vad:
            session_metrics.mark_vad_speech_stopped(turn_id)
        if settings.enable_turnsense:
            await inbound_tap.notify_vad_stopped()
        content = getattr(message, "content", None)
        if not isinstance(content, str) or not content.strip():
            session_metrics.abandon_turn(turn_id, reason="empty_transcript")
            if empty_recovery.should_prompt_recovery(abandon_reason="empty_transcript"):
                empty_recovery.mark_prompt_sent()
                session_metrics.log_event(
                    "empty_transcript_recovery_prompted",
                    turn_id=turn_id,
                )
                rec = session_metrics.start_generation(turn_id=turn_id, user_message_ref=None)
                session_metrics.enqueue_tts_generation(rec.generation_id)
                await task.queue_frame(
                    OutputTransportMessageUrgentFrame(
                        message=make_control_event(
                            "transcript",
                            session_id=session_id,
                            turn_id=rec.turn_id,
                            generation_id=rec.generation_id,
                            role="assistant",
                            text=EMPTY_TRANSCRIPT_RECOVERY_MESSAGE,
                            is_final=True,
                        )
                    )
                )
                speak_frame = TTSSpeakFrame(
                    text=EMPTY_TRANSCRIPT_RECOVERY_MESSAGE,
                    append_to_context=False,
                )
                speak_frame.metadata = {
                    "turn_id": rec.turn_id,
                    "generation_id": rec.generation_id,
                    "empty_transcript_recovery": True,
                }
                await task.queue_frame(speak_frame)
            return
        empty_recovery.record_valid_transcript()
        # Bind explicitly to the newest user message dict added to context by user_aggregator.
        messages = context.get_messages()
        user_ref = next(
            (m for m in reversed(messages) if m.get("role") == "user"), None
        )
        session_metrics.mark_turn_committed(
            turn_id,
            user_message_ref=user_ref,
            transcript_text=content.strip(),
        )

    return VoicePipelineBundle(
        session_id=session_id,
        pipeline=pipeline,
        task=task,
        runner=runner,
        context=context,
        metrics=session_metrics,
        serializer=serializer,
        transport=transport,
        stt=stt,
        llm=llm,
        tts=tts,
        turnsense=turnsense_state,
        tool_memory=tool_executor.memory if tool_executor is not None else None,
        tool_executor=tool_executor,
        audio_diagnostics=audio_diagnostics,
    )
