"""Per-session TurnSense interruption state machine and candidate records."""

import asyncio
from collections import deque
from dataclasses import dataclass, field
from typing import Literal

TurnSenseState = Literal[
    "idle",
    "assistant_active",
    "interruption_candidate",
    "playback_paused",
    "interruption_confirmed",
    "interruption_rejected",
    "resuming",
    "cancelled",
]

MAX_CANDIDATE_HISTORY = 50


@dataclass(slots=True)
class InterruptionCandidate:
    """Isolated state for one speculative interruption evaluation window."""

    session_id: str
    candidate_id: int
    generation_id: int
    turn_id: int | None
    vad_onset_at: float
    deadline_at: float
    assistant_speaking: bool = True
    assistant_asked_question: bool = False
    state: TurnSenseState = "interruption_candidate"
    transcript: str = ""
    is_final: bool = False
    transcript_revision_count: int = 0
    vad_stopped: bool = False
    vad_stopped_at: float | None = None
    pause_sent: bool = False
    pause_requested_at: float | None = None
    pause_confirmed_at: float | None = None
    decision_at: float | None = None
    resumed_at: float | None = None
    reason: str | None = None
    classification_tag: str | None = None

    @property
    def is_terminal(self) -> bool:
        return self.state in (
            "interruption_confirmed",
            "interruption_rejected",
            "cancelled",
        )


@dataclass(slots=True)
class TurnSenseSessionState:
    """Mutable TurnSense state isolated strictly to a single voice session."""

    session_id: str
    _candidate_counter: int = 0
    active_candidate: InterruptionCandidate | None = None
    _timer_task: asyncio.Task[None] | None = None
    last_assistant_text: str = ""
    last_assistant_asked_question: bool = False
    candidates_started: int = 0
    pauses_requested: int = 0
    interruptions_confirmed: int = 0
    interruptions_rejected: int = 0
    resumes_requested: int = 0
    history: deque[dict[str, object]] = field(
        default_factory=lambda: deque(maxlen=MAX_CANDIDATE_HISTORY)
    )

    def next_candidate(
        self,
        *,
        generation_id: int,
        turn_id: int | None,
        vad_onset_at: float,
        deadline_at: float,
        assistant_speaking: bool = True,
    ) -> InterruptionCandidate:
        self._candidate_counter += 1
        self.candidates_started += 1
        candidate = InterruptionCandidate(
            session_id=self.session_id,
            candidate_id=self._candidate_counter,
            generation_id=generation_id,
            turn_id=turn_id,
            vad_onset_at=vad_onset_at,
            deadline_at=deadline_at,
            assistant_speaking=assistant_speaking,
            assistant_asked_question=self.last_assistant_asked_question,
        )
        self.active_candidate = candidate
        return candidate

    def cancel_timer(self) -> None:
        task = self._timer_task
        self._timer_task = None
        if task is not None and not task.done():
            task.cancel()

    def set_timer(self, task: asyncio.Task[None]) -> None:
        self.cancel_timer()
        self._timer_task = task

    def record_terminal(
        self,
        candidate: InterruptionCandidate,
        *,
        state: TurnSenseState,
        reason: str,
        now: float,
        tag: str | None = None,
    ) -> bool:
        """Finalize a candidate exactly once (idempotent)."""
        if candidate.is_terminal:
            return False
        candidate.state = state
        candidate.reason = reason
        candidate.decision_at = now
        if tag is not None:
            candidate.classification_tag = tag
        if state == "interruption_confirmed":
            self.interruptions_confirmed += 1
        elif state == "interruption_rejected":
            self.interruptions_rejected += 1
        self.history.append(
            {
                "candidate_id": candidate.candidate_id,
                "generation_id": candidate.generation_id,
                "turn_id": candidate.turn_id,
                "state": candidate.state,
                "reason": candidate.reason,
                "classification_tag": candidate.classification_tag,
                "vad_stopped": candidate.vad_stopped,
                "is_final": candidate.is_final,
                "revisions": candidate.transcript_revision_count,
                "decision_ms": round(max(0.0, (now - candidate.vad_onset_at) * 1000.0), 2),
            }
        )
        if self.active_candidate is candidate:
            self.active_candidate = None
        self.cancel_timer()
        return True

    def reset(self) -> None:
        self.cancel_timer()
        self.active_candidate = None
        self.last_assistant_text = ""
        self.last_assistant_asked_question = False
