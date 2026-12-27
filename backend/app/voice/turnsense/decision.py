"""Pure context-aware interruption decision logic for TurnSense.

Zero Pipecat, transport, or external LLM dependencies so production code,
unit tests, and the evaluation harness execute identical decision rules.
"""

import re
from dataclasses import dataclass
from typing import Literal

from app.voice.turnsense.state import InterruptionCandidate

InterruptionIntent = Literal["ignore", "stop_only", "interrupt_and_continue"]
CandidateAction = Literal[
    "wait",
    "confirm_interrupt",
    "confirm_stop_only",
    "reject_resume",
]

_STRIP_NON_WORDS_RE = re.compile(r"[^a-z0-9'\s]+")
_COLLAPSE_REPEATS_RE = re.compile(r"(.)\1{2,}")

# English acknowledgements (matched after punctuation stripping + repeated-letter collapse).
_BACKCHANNEL_PHRASES = frozenset(
    {
        "hmm",
        "hm",
        "mhm",
        "mm",
        "mm hmm",
        "uh huh",
        "ah",
        "oh",
        "ok",
        "okay",
        "right",
        "yeah",
        "yep",
        "yes",
        "i see",
        "got it",
        "understood",
        "sure",
        "alright",
    }
)

# Short affirmative answers that are meaningful when the assistant just asked a question.
_QUESTION_ANSWER_PHRASES = frozenset(
    {
        "yeah",
        "yep",
        "yes",
        "ok",
        "okay",
        "right",
        "sure",
        "alright",
        "understood",
        "got it",
        "no",
        "nope",
    }
)

# Standalone explicit pause/stop commands (must not trigger an LLM response).
_STOP_COMMAND_PHRASES = frozenset(
    {
        "stop",
        "wait",
        "pause",
        "wait please",
        "please stop",
        "hold on",
        "one second",
        "give me a second",
        "let me finish",
        "stop talking",
    }
)

_COMPOUND_INTERRUPTION_PREFIXES = (
    "hold on ",
    "one second ",
    "give me a second ",
    "wait please ",
    "please stop ",
    "stop talking ",
    "let me finish ",
    "stop ",
    "wait ",
    "pause ",
    "no ",
    "actually ",
    "sorry ",
    "okay but ",
    "ok but ",
    "yeah but ",
    "right but ",
    "i see but ",
)

# Polite / bare fillers that alone don't confirm interruption on an unstable interim.
_SINGLE_UNSTABLE_BACKCHANNEL_WORDS = frozenset(
    {
        "hmm",
        "hm",
        "mhm",
        "mm",
        "uh",
        "huh",
        "ah",
        "oh",
        "ok",
        "okay",
        "right",
        "yeah",
        "yep",
        "yes",
        "alright",
        "sure",
    }
)

_SINGLE_UNSTABLE_FRAGMENT_WORDS = frozenset(
    {
        "i",
        "i'm",
        "im",
        "um",
        "er",
        "erm",
        "well",
    }
)


def normalize_utterance(text: str) -> str:
    """Lowercase, strip punctuation, normalize whitespace, and collapse 3+ repeated letters."""
    normalized = _STRIP_NON_WORDS_RE.sub(" ", text.lower()).strip()
    normalized = " ".join(normalized.split())
    # Collapse elongations like "hmmmm" -> "hmm", "oookay" -> "ookay" -> handled below.
    collapsed = _COLLAPSE_REPEATS_RE.sub(r"\1\1", normalized)
    return collapsed


def is_assistant_question(text: str) -> bool:
    """Return True when the assistant's latest message ends with or contains a direct question."""
    stripped = text.strip()
    if not stripped:
        return False
    if stripped.endswith("?"):
        return True
    lowered = stripped.lower()
    return any(
        cue in lowered
        for cue in (
            "would you like",
            "do you want",
            "can i help you with",
            "should i ",
            "shall i ",
            "is there anything else",
        )
    )


def is_backchannel_phrase(normalized: str) -> bool:
    """Return True for recognized English backchannel acknowledgements."""
    if not normalized:
        return False
    if normalized in _BACKCHANNEL_PHRASES:
        return True
    # Handle repeated acknowledgements like "yeah yeah", "okay okay", "hmm hmm".
    parts = normalized.split()
    if len(parts) <= 3 and all(p in _SINGLE_UNSTABLE_BACKCHANNEL_WORDS for p in parts):
        return True
    return False


def is_explicit_pause_command(normalized: str) -> bool:
    """Return True for standalone high-confidence stop/pause commands only."""
    return normalized in _STOP_COMMAND_PHRASES


def classify_interruption_detailed(
    text: str,
    *,
    is_final: bool,
    assistant_asked_question: bool = False,
) -> tuple[InterruptionIntent, str]:
    """Return ``(intent, diagnostic_tag)`` without exposing conversation text.

    Diagnostic tags:
    - ``empty_interim``
    - ``insufficient_evidence``
    - ``backchannel``
    - ``question_answer``
    - ``explicit_pause``
    - ``meaningful_speech``
    - ``unstable_interim``
    """
    normalized = normalize_utterance(text)
    if not normalized:
        return "ignore", "empty_interim" if not is_final else "insufficient_evidence"

    # Standalone explicit stop/pause commands take priority.
    if is_explicit_pause_command(normalized):
        return "stop_only", "explicit_pause"

    # Short affirmative/negative answers are meaningful when the assistant asked a question.
    if assistant_asked_question and normalized in _QUESTION_ANSWER_PHRASES:
        return "interrupt_and_continue", "question_answer"

    if is_backchannel_phrase(normalized):
        return "ignore", "backchannel"

    # Compound utterances ("Wait, I meant tomorrow.", "Okay, but what is the price?")
    # and normal questions containing keywords ("How do I stop my subscription?").
    if any(normalized.startswith(prefix) for prefix in _COMPOUND_INTERRUPTION_PREFIXES):
        return "interrupt_and_continue", "meaningful_speech"

    # Single bare unstable hesitation/pronoun fragments (e.g. "I'm...", "uh", "well")
    # wait briefly for continuation instead of causing an irreversible interruption.
    # Full phrases ("I'm looking for...", "I'm sorry, I meant...") always interrupt.
    if not is_final and len(normalized.split()) == 1 and normalized in _SINGLE_UNSTABLE_FRAGMENT_WORDS:
        return "ignore", "unstable_interim"

    if is_final:
        return "interrupt_and_continue", "meaningful_speech"

    words = normalized.split()
    meaningful = [w for w in words if w not in _SINGLE_UNSTABLE_BACKCHANNEL_WORDS]
    if len(meaningful) >= 2:
        return "interrupt_and_continue", "meaningful_speech"
    return "ignore", "unstable_interim"


def classify_interruption(
    text: str,
    *,
    is_final: bool,
    assistant_asked_question: bool = False,
) -> InterruptionIntent:
    """Classify a user transcript for barge-in handling."""
    intent, _ = classify_interruption_detailed(
        text,
        is_final=is_final,
        assistant_asked_question=assistant_asked_question,
    )
    return intent


@dataclass(slots=True, frozen=True)
class CandidateDecision:
    """Deterministic action returned by ``evaluate_candidate()``."""

    action: CandidateAction
    reason: str
    tag: str


def evaluate_candidate(
    candidate: InterruptionCandidate,
    *,
    now: float,
    candidate_timeout_ms: int = 350,
    max_pause_ms: int = 750,
    min_speech_ms: int = 150,
) -> CandidateDecision:
    """Decide whether a speculative interruption candidate should wait, confirm, or resume."""
    elapsed_ms = max(0.0, (now - candidate.vad_onset_at) * 1000.0)
    normalized = normalize_utterance(candidate.transcript)

    # 1. Transcript evidence takes priority over raw VAD timing.
    if normalized:
        intent, tag = classify_interruption_detailed(
            candidate.transcript,
            is_final=candidate.is_final,
            assistant_asked_question=candidate.assistant_asked_question,
        )
        if intent == "stop_only":
            return CandidateDecision(
                action="confirm_stop_only",
                reason="stop_command",
                tag=tag,
            )
        if intent == "interrupt_and_continue":
            return CandidateDecision(
                action="confirm_interrupt",
                reason="user_speech",
                tag=tag,
            )
        # Backchannel on final transcript -> reject and resume immediately.
        if candidate.is_final and tag == "backchannel":
            return CandidateDecision(
                action="reject_resume",
                reason="backchannel",
                tag=tag,
            )
        # Unstable interim or interim backchannel: keep paused briefly so an
        # evolving compound phrase ("Okay, but how much...") is not discarded.
        if candidate.vad_stopped and elapsed_ms >= min_speech_ms:
            if tag == "backchannel":
                return CandidateDecision(
                    action="reject_resume",
                    reason="backchannel",
                    tag=tag,
                )
            if elapsed_ms >= candidate_timeout_ms:
                return CandidateDecision(
                    action="reject_resume",
                    reason="insufficient_evidence",
                    tag="insufficient_evidence",
                )
        if elapsed_ms >= max_pause_ms:
            if tag == "backchannel":
                return CandidateDecision(
                    action="reject_resume",
                    reason="backchannel",
                    tag=tag,
                )
            # If VAD is still active beyond max_pause_ms without a backchannel,
            # sustained speech is ongoing — confirm rather than resuming mid-utterance.
            if not candidate.vad_stopped:
                return CandidateDecision(
                    action="confirm_interrupt",
                    reason="sustained_speech",
                    tag=tag,
                )
            return CandidateDecision(
                action="reject_resume",
                reason="max_pause_timeout",
                tag=tag,
            )
        return CandidateDecision(action="wait", reason="awaiting_evidence", tag=tag)

    # 2. No transcript yet.
    if candidate.vad_stopped:
        # VAD stopped cleanly without any transcript -> noise/cough/false activation.
        if elapsed_ms >= min_speech_ms or candidate.vad_stopped_at is not None:
            return CandidateDecision(
                action="reject_resume",
                reason="vad_stop_no_transcript",
                tag="noise_or_empty",
            )

    if elapsed_ms >= max_pause_ms:
        # Sustained active VAD speech without transcript past max_pause_ms (e.g. slow STT)
        # confirms interruption instead of prematurely resuming while the user is speaking.
        if not candidate.vad_stopped:
            return CandidateDecision(
                action="confirm_interrupt",
                reason="sustained_speech_no_transcript",
                tag="sustained_speech",
            )
        # Max speculative pause expired after VAD stopped without STT -> resume safely.
        return CandidateDecision(
            action="reject_resume",
            reason="max_pause_timeout",
            tag="no_transcript_timeout",
        )

    if elapsed_ms >= candidate_timeout_ms:
        return CandidateDecision(
            action="wait",
            reason="awaiting_stt_before_max_pause",
            tag="no_transcript_yet",
        )

    return CandidateDecision(
        action="wait",
        reason="awaiting_evidence",
        tag="pending_vad_window",
    )
