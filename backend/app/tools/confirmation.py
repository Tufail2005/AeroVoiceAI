"""Server-owned booking confirmation state machine and session tool memory."""

import hashlib
import json
import re
import secrets
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

ConfirmationState = Literal[
    "collecting_details",
    "awaiting_confirmation",
    "confirmed",
    "executing",
    "completed",
    "declined",
    "expired",
    "failed",
    "outcome_unknown",
]

CancellationState = Literal[
    "cancellation_requested",
    "awaiting_confirmation",
    "executing",
    "completed",
    "declined",
    "expired",
    "failed",
    "outcome_unknown",
    "already_cancelled",
]

SummaryPlaybackState = Literal[
    "not_started",
    "queued",
    "transmitting",
    "sent",
    "playback_verified",
    "interrupted",
    "failed",
]

WorkflowType = Literal["none", "appointment_booking", "property_search"]
WorkflowField = Literal[
    "date",
    "availability",
    "slot",
    "slot_clarification",
    "customer_name",
    "beneficiary",
    "service_clarification",
    "phone",
    "confirmation",
]
WorkflowState = Literal[
    "idle",
    "awaiting_date",
    "awaiting_availability",
    "awaiting_slot",
    "awaiting_slot_clarification",
    "awaiting_service_clarification",
    "awaiting_beneficiary",
    "awaiting_customer_name",
    "awaiting_phone",
    "awaiting_booking_approval",
    "executing_booking",
    "booking_confirmed",
    "awaiting_cancellation_approval",
    "executing_cancellation",
    "cancelled",
]
DateSource = Literal["none", "user_explicit", "slot_derived", "session_preserved"]
PatientIdentitySource = Literal[
    "current_session_explicit_introduction",
    "current_session_patient_statement",
    "current_session_spelled_name",
    "current_session_explicit_correction",
    "verified_customer_identity",
    "unknown",
]
AUTHORITATIVE_IDENTITY_SOURCES: frozenset[str] = frozenset(
    {
        "current_session_explicit_introduction",
        "current_session_patient_statement",
        "current_session_spelled_name",
        "current_session_explicit_correction",
        "verified_customer_identity",
    }
)

_WORKFLOW_TO_AWAITING_FIELD: dict[WorkflowState, WorkflowField | None] = {
    "idle": None,
    "awaiting_date": "date",
    "awaiting_availability": "availability",
    "awaiting_slot": "slot",
    "awaiting_slot_clarification": "slot_clarification",
    "awaiting_service_clarification": "service_clarification",
    "awaiting_beneficiary": "beneficiary",
    "awaiting_customer_name": "customer_name",
    "awaiting_phone": "phone",
    "awaiting_booking_approval": "confirmation",
    "executing_booking": None,
    "booking_confirmed": None,
    "awaiting_cancellation_approval": "confirmation",
    "executing_cancellation": None,
    "cancelled": None,
}


@dataclass(frozen=True, slots=True)
class SlotResolutionResult:
    """Deterministic result of matching a user utterance against presented slots."""

    status: Literal["resolved", "ambiguous", "not_found", "interrupted_partial", "none"]
    slot: "OfferedSlot | None" = None
    candidates: tuple["OfferedSlot", ...] = ()
    source: str = "none"

UserConfirmationIntent = Literal["confirm", "decline", "change_details", "ambiguous", "none"]
ApprovalAction = Literal["book_appointment", "cancel_appointment"]
ApprovalIntent = Literal[
    "APPROVE",
    "DECLINE",
    "CORRECTION",
    "AMBIGUOUS",
    "INFORMATION_REQUEST",
    "UNRELATED",
]


@dataclass(frozen=True, slots=True)
class ApprovalClassification:
    """Action-aware typed decision for a pending booking or cancellation approval."""

    action: ApprovalAction
    intent: ApprovalIntent
    reason: str


MAX_SUMMARY_REPLAYS = 2
MAX_APPROVAL_CLARIFICATIONS = 2

_DECLINE_PATTERNS = (
    re.compile(
        r"\b(no|nope|nah|don't book|do not book|cancel|never mind|nevermind|not now|forget it|leave it|changed my mind)\b"
    ),
)

# Explicit refusal of a booking proposal/preparation (never triggered by bare "no" alone).
_EXPLICIT_BOOKING_DECLINE_RE = re.compile(
    r"\b(?:"
    r"don'?t\s+want\s+to\s+book(?:\s+(?:it|that|this|an?\s+appointment))?|"
    r"do\s+not\s+want\s+to\s+book(?:\s+(?:it|that|this|an?\s+appointment))?|"
    r"don'?t\s+book(?:\s+(?:it|that|this|an?\s+appointment))?|"
    r"do\s+not\s+book(?:\s+(?:it|that|this|an?\s+appointment))?|"
    r"won'?t\s+book(?:\s+(?:it|that|this))?|"
    r"not\s+booking(?:\s+(?:it|that|this|today|now))?|"
    r"no\s+thanks?,?\s*(?:i\s+)?(?:don'?t|do\s+not)\s+(?:want\s+to\s+)?book|"
    r"no,?\s*(?:please\s+)?(?:don'?t|do\s+not)\s+book|"
    r"no,?\s*i\s+don'?t\s+want\s+(?:it|that|the\s+appointment)|"
    r"never\s*mind(?:\s+(?:the\s+)?(?:booking|appointment|it|that))?|"
    r"leave\s+it|"
    r"i(?:'ve|\s+have)?\s+changed\s+my\s+mind|"
    r"cancel\s+(?:it|that|this|the\s+(?:booking|appointment|proposal))|"
    r"skip\s+(?:the\s+)?(?:booking|appointment)|"
    r"forget\s+(?:the\s+)?(?:booking|appointment|it|that)"
    r")\b",
    re.IGNORECASE,
)

# Negations and policy/meta questions must NEVER invalidate a proposal or trigger refusal.
_CANCELLATION_NEGATION_OR_POLICY_RE = re.compile(
    r"\b(?:"
    r"don'?t\s+cancel|do\s+not\s+cancel|not\s+cancel(?:l?ing)?|never\s+cancel|"
    r"don'?t\s+want\s+to\s+cancel|do\s+not\s+want\s+to\s+cancel|"
    r"no,?\s*keep\s+(?:it|that|this|the\s+appointment|my\s+appointment)|"
    r"keep\s+(?:it|that|this|the\s+appointment|my\s+appointment)(?:\s+confirmed|\s+as\s+is)?|"
    r"stop\s+talking\s+about\s+cancel(?:lation)?|"
    r"cancellation\s+(?:policy|policies|fee|fees|charge|charges|rules?|terms|window)|"
    r"cancel\s+(?:policy|fee|charge)|"
    r"can\s+i\s+cancel\s+(?:tomorrow|later|online|before|if|my\s+appointment\s+(?:later|tomorrow))|"
    r"how\s+(?:do|can)\s+i\s+cancel|"
    r"what(?:'s|\s+is)\s+(?:your|the)\s+cancellation"
    r")\b",
    re.IGNORECASE,
)

_COMMITTED_CANCEL_RE = re.compile(
    r"\b(?:(?:cancel|delete|remove)\s+(?:my|the|that|this)\s+"
    r"(?:confirmed\s+|existing\s+|booked\s+|previous\s+|earlier\s+|last\s+|same\s+)?"
    r"(?:appointment|booking|reservation|one(?:\s+(?:we|i)(?:\s+just)?\s+booked)?)"
    r"|(?:don'?t|do\s+not)\s+(?:want|need)\s+(?:this|that|the|my)\s+"
    r"(?:previous\s+|earlier\s+|last\s+)?(?:appointment|booking|reservation)(?:\s+anymore)?)\b",
    re.IGNORECASE,
)

_COMMITTED_CANCEL_PRONOUN_RE = re.compile(
    r"^(?:(?:please|okay|ok|actually|can\s+you|could\s+you)[,\s]+)?"
    r"(?:cancel|delete|remove)\s+"
    r"(?:it|that|this|"
    r"(?:my|the|that|this)\s+(?:previous\s+|earlier\s+|last\s+|confirmed\s+|existing\s+|booked\s+)?"
    r"(?:appointment|booking|reservation|one)(?:\s+(?:we|i|you)(?:\s+just)?\s+booked)?)"
    r"(?:\s+please)?[.!?,\s]*$",
    re.IGNORECASE,
)

_POST_CANCEL_SLOT_RECHECK_RE = re.compile(
    r"\b(?:"
    r"(?:is|are)\s+(?:that|the\s+(?:same|cancell?ed|previous|earlier|last|\d{1,2}(?::\d{2})?\s*(?:am|pm)?))\s+"
    r"(?:slot|time|appointment|booking)(?:\s+is)?\s+(?:still\s+)?(?:available|free|open)(?:\s+again|\s+now)?|"
    r"can\s+i\s+(?:get|book|take|have)\s+(?:that(?:\s+same)?|the\s+same|the\s+cancell?ed|the\s+previous|the\s+earlier)\s+(?:slot|time|appointment)(?:\s+again|\s+now)?|"
    r"what\s+about\s+(?:the\s+)?(?:appointment|slot|booking)\s+i\s+(?:just\s+)?cancel(?:l)?ed|"
    r"(?:cancell?ed|previous|last)\s+(?:slot|appointment|time)\s+(?:still\s+)?(?:available|free|open)"
    r")\b",
    re.IGNORECASE,
)

_UNCLEAR_POST_CANCEL_AVAIL_RE = re.compile(
    r"^\s*(?:is|are)\s+(?:that|the)\s+([a-z][a-z0-9'\-]{2,20})\s+"
    r"(?:still\s+)?(?:available|free|open)(?:\s+again|\s+now)?\s*[.?!]*\s*$",
    re.IGNORECASE,
)
_KNOWN_AVAIL_NOUNS = frozenset(
    {"slot", "time", "appointment", "booking", "reservation", "doctor", "dentist", "date", "day", "hour", "one"}
)

_PATIENT_RELATIONSHIP_RE = re.compile(
    r"\b(friend|mother|mom|father|dad|brother|sister|wife|husband|son|daughter|colleague|partner|relative|parent|cousin|child|kid)s?\b",
    re.IGNORECASE,
)


def extract_patient_relationship(text: str) -> str | None:
    """Return a normalized third-party relationship label if clearly stated."""
    m = _PATIENT_RELATIONSHIP_RE.search(text or "")
    return m.group(1).lower() if m else None


_CANCELLATION_DECLINE_RE = re.compile(
    r"\b(?:"
    r"don'?t\s+cancel(?:\s+(?:it|that|this|the\s+appointment|my\s+appointment))?|"
    r"do\s+not\s+cancel(?:\s+(?:it|that|this|the\s+appointment|my\s+appointment))?|"
    r"cancel\s+the\s+cancellation|"
    r"(?:i\s+want\s+to\s+|please\s+|no[,.\s]+)?keep\s+(?:it|that|this|the\s+appointment|my\s+appointment)|"
    r"leave\s+(?:it|the\s+appointment)(?:\s+(?:confirmed|as\s+it\s+is|as\s+is|booked))?|"
    r"i(?:'ve|\s+have)?\s+changed\s+my\s+mind|"
    r"never\s*mind|"
    r"no,?\s*(?:please\s+)?(?:keep|don'?t\s+cancel)|"
    r"no|nope|nah"
    r")\b",
    re.IGNORECASE,
)

# Dedicated action-aware cancellation approval patterns.
# Fillers (bro/buddy/mate/sir/ma'am/please/kindly/actually/okay/ok) are stripped only
# between clause boundaries, NEVER via a generic "contains 'yes'" rule.
_CXL_FILLERS_RE = re.compile(
    r"\b(?:bro|brother|buddy|mate|dude|friend|sir|ma'?am|ji|boss|please|kindly)\b",
    re.IGNORECASE,
)
_CXL_INFO_REQUEST_RE = re.compile(
    r"^(?:what|how|why|when|where|who|is|are|does|do|will|would|could|can)\b|"
    r"\b(?:what\s+happens\s+if|is\s+cancellation\s+free|cancellation\s+(?:policy|fee|fees|charge|charges|rules?|terms|window)|"
    r"refund|refundable|repeat\s+that|say\s+that\s+again|didn'?t\s+hear)\b",
    re.IGNORECASE,
)
_CXL_UNCERTAINTY_RE = re.compile(
    r"\b(?:maybe|perhaps|possibly|not\s+sure|unsure|i\s+suppose|i\s+guess|let\s+me\s+think|"
    r"wait|hold\s+on|pause|hmm+|uh+|um+)\b",
    re.IGNORECASE,
)
_CXL_CORRECTION_RE = re.compile(
    r"\b(?:change\s+(?:the\s+)?(?:date|time|slot|doctor|service|patient|name)|"
    r"reschedule|move\s+it|different\s+(?:one|date|time|slot|appointment)|"
    r"not\s+that\s+one|wrong\s+one|other\s+one|instead|but\b)\b",
    re.IGNORECASE,
)
_CXL_APPROVE_SIGNAL_RE = re.compile(
    r"\b(?:cancel(?:\s+(?:it|that|this|the\s+appointment|my\s+appointment))?|confirm\s+(?:the\s+)?cancellation|"
    r"go\s+ahead|proceed)\b",
    re.IGNORECASE,
)
_CXL_DECLINE_EXPLICIT_RE = re.compile(
    r"\b(?:don'?t\s+cancel|do\s+not\s+cancel|cancel\s+the\s+cancellation|"
    r"keep\s+(?:it|that|this|the\s+appointment|my\s+appointment)|"
    r"leave\s+(?:it|the\s+appointment)(?:\s+(?:confirmed|as\s+it\s+is|as\s+is|booked))?|"
    r"never\s*mind|i(?:'ve|\s+have)?\s+changed\s+my\s+mind)\b",
    re.IGNORECASE,
)
_CXL_APPROVE_EXACT_RE = re.compile(
    r"^(?:"
    r"(?:yes|yeah|yep|yup|sure|okay|ok|alright|right|that'?s\s+right|correct|confirmed?)"
    r"(?:\s+(?:go\s+ahead(?:\s+and\s+(?:cancel(?:\s+(?:it|that|this|the\s+appointment|my\s+appointment))?))?"
    r"|cancel(?:\s+(?:it|that|this|the\s+appointment|my\s+appointment|the\s+booking))?"
    r"|confirm(?:\s+(?:the\s+)?cancellation|\s+it)?"
    r"|proceed(?:\s+with\s+(?:the\s+)?cancellation)?"
    r"|do\s+it))?"
    r"|go\s+ahead(?:\s+and\s+cancel(?:\s+(?:it|that|this|the\s+appointment|my\s+appointment))?)?"
    r"|confirm(?:\s+(?:the\s+)?cancellation|\s+it)?"
    r"|cancel(?:\s+(?:it|that|this|the\s+appointment|my\s+appointment|the\s+booking))"
    r"|proceed(?:\s+with\s+(?:the\s+)?cancellation)?"
    r")$",
    re.IGNORECASE,
)
_CXL_DECLINE_EXACT_RE = re.compile(
    r"^(?:"
    r"(?:no|nope|nah)(?:\s+(?:thanks|thank\s+you))?"
    r"(?:\s+(?:keep(?:\s+(?:it|that|this|the\s+appointment|my\s+appointment))?"
    r"|don'?t\s+cancel(?:\s+(?:it|that|this|the\s+appointment|my\s+appointment))?"
    r"|do\s+not\s+cancel(?:\s+(?:it|that|this|the\s+appointment|my\s+appointment))?"
    r"|leave\s+(?:it|the\s+appointment)(?:\s+(?:confirmed|as\s+it\s+is|as\s+is|booked))?"
    r"|never\s*mind))?"
    r"|(?:actually\s+)?(?:don'?t|do\s+not)\s+cancel(?:\s+(?:it|that|this|the\s+appointment|my\s+appointment))?"
    r"|(?:i\s+want\s+to\s+|actually\s+)?keep\s+(?:it|that|this|the\s+appointment|my\s+appointment)"
    r"|leave\s+(?:it|the\s+appointment)(?:\s+(?:confirmed|as\s+it\s+is|as\s+is|booked))?"
    r"|cancel\s+the\s+cancellation"
    r"|never\s*mind(?:\s+keep\s+(?:it|that|this|the\s+appointment|my\s+appointment))?"
    r"|i(?:'ve|\s+have)?\s+changed\s+my\s+mind"
    r")$",
    re.IGNORECASE,
)


def classify_cancellation_approval(text: str, *, is_final: bool = True) -> ApprovalClassification:
    """Dedicated conservative classifier for responses to a pending cancellation proposal.

    Never delegates to the booking decline classifier (where 'cancel' means decline).
    """
    if not is_final:
        return ApprovalClassification("cancel_appointment", "AMBIGUOUS", "not_final")
    raw = (text or "").strip()
    if not raw:
        return ApprovalClassification("cancel_appointment", "AMBIGUOUS", "empty")
    cleaned = re.sub(r"\s+", " ", raw.lower()).strip()

    # 1. Information / policy / repeat questions must never cancel or decline.
    if cleaned.endswith("?") or _CXL_INFO_REQUEST_RE.search(cleaned):
        return ApprovalClassification("cancel_appointment", "INFORMATION_REQUEST", "question_or_policy")

    # 2. Detect contradictory polarity across clauses ("Cancel it. No, keep it." / "No, actually cancel it.").
    has_no = bool(re.search(r"\b(?:no|nope|nah|don'?t\s+cancel|do\s+not\s+cancel|keep\s+it|leave\s+it)\b", cleaned))
    has_approve_word = bool(re.search(r"\b(?:yes|yeah|yep|go\s+ahead|confirm\s+(?:the\s+)?cancellation)\b", cleaned))
    has_cancel_imperative = bool(re.search(r"\bcancel\s+(?:it|that|this|the\s+appointment|my\s+appointment)\b", cleaned))
    has_negated_cancel = bool(re.search(r"\b(?:don'?t|do\s+not)\s+cancel\b", cleaned))
    has_keep = bool(re.search(r"\b(?:keep\s+(?:it|that|this|the\s+appointment|my\s+appointment)|leave\s+(?:it|the\s+appointment)|cancel\s+the\s+cancellation)\b", cleaned))
    has_positive_cancel = has_cancel_imperative and not has_negated_cancel and not has_keep
    if (has_no and (has_approve_word or has_positive_cancel)) or (has_keep and has_positive_cancel):
        return ApprovalClassification("cancel_appointment", "AMBIGUOUS", "contradictory_polarity")

    # 3. Corrections / conditional clauses ("Yes, but change the date.", "Yes, but not that one.").
    if _CXL_CORRECTION_RE.search(cleaned):
        if _CXL_UNCERTAINTY_RE.search(cleaned):
            return ApprovalClassification("cancel_appointment", "AMBIGUOUS", "conditional_uncertainty")
        return ApprovalClassification("cancel_appointment", "CORRECTION", "conditional_or_correction")

    # 4. Uncertainty ("Maybe.", "I am not sure.", "Wait").
    if _CXL_UNCERTAINTY_RE.search(cleaned):
        return ApprovalClassification("cancel_appointment", "AMBIGUOUS", "uncertain_language")

    # Normalize punctuation and safe conversational fillers for exact approval/decline matching.
    normalized = re.sub(r"[.,!;:\"']+", " ", cleaned)
    normalized = normalized.replace("that s right", "thats right").replace("don t ", "don't ")
    normalized = _CXL_FILLERS_RE.sub(" ", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    # Re-normalize "don't" / "i've" / "that's" variants cleanly without apostrophes for exact match.
    norm_match = normalized.replace("don't", "dont").replace("that's", "thats").replace("i've", "ive")
    norm_match_clean = re.sub(r"'", "", norm_match)

    # 5. Unambiguous decline.
    if _CXL_DECLINE_EXACT_RE.match(normalized) or _CXL_DECLINE_EXACT_RE.match(norm_match_clean):
        return ApprovalClassification("cancel_appointment", "DECLINE", "explicit_cancellation_decline")

    # 6. Unambiguous approval (strict anchored match — never substring "yes").
    if _CXL_APPROVE_EXACT_RE.match(normalized) or _CXL_APPROVE_EXACT_RE.match(norm_match_clean):
        return ApprovalClassification("cancel_appointment", "APPROVE", "explicit_cancellation_approval")

    # 7. Unrelated vs ambiguous.
    if re.search(r"\b(?:yes|yeah|yep|sure|ok|okay|cancel|keep|no|nope)\b", cleaned):
        return ApprovalClassification("cancel_appointment", "AMBIGUOUS", "unrecognized_approval_phrasing")
    return ApprovalClassification("cancel_appointment", "AMBIGUOUS", "unrecognized_response")


def classify_approval_intent(
    text: str,
    *,
    action: ApprovalAction,
    is_final: bool = True,
) -> ApprovalClassification:
    """Action-aware confirmation classifier for both booking and cancellation proposals."""
    if action == "cancel_appointment":
        return classify_cancellation_approval(text, is_final=is_final)

    if not is_final:
        return ApprovalClassification(action, "AMBIGUOUS", "not_final")
    raw = (text or "").strip()
    if not raw:
        return ApprovalClassification(action, "AMBIGUOUS", "empty")
    cleaned = re.sub(r"\s+", " ", raw.lower()).strip()
    if cleaned.endswith("?") or _CXL_INFO_REQUEST_RE.search(cleaned):
        return ApprovalClassification(action, "INFORMATION_REQUEST", "question_or_policy")
    legacy = classify_confirmation_intent(raw, is_final=True)
    if legacy == "confirm":
        return ApprovalClassification(action, "APPROVE", "explicit_booking_approval")
    if legacy == "decline":
        return ApprovalClassification(action, "DECLINE", "explicit_booking_decline")
    if legacy == "change_details":
        return ApprovalClassification(action, "CORRECTION", "booking_details_changed")
    return ApprovalClassification(action, "AMBIGUOUS", "booking_ambiguous")


def is_unambiguous_cancellation_decline(text: str, *, is_final: bool = True) -> bool:
    """Return True when the caller clearly declines a pending cancellation proposal."""
    return classify_cancellation_approval(text, is_final=is_final).intent == "DECLINE"


def is_cancellation_negation_or_policy(text: str) -> bool:
    """Return True for negated cancellations or policy/meta questions about cancellation."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip().lower())
    if not cleaned:
        return False
    return bool(_CANCELLATION_NEGATION_OR_POLICY_RE.search(cleaned))


def is_unambiguous_booking_decline(
    text: str,
    *,
    is_final: bool = True,
    has_active_proposal: bool = False,
    has_delivered_confirmation: bool = False,
) -> bool:
    """Return True only for unambiguous declines of an uncommitted booking proposal.

    Never treats a bare standalone ``"no"`` as a booking refusal unless a
    confirmation summary has actually been delivered to the user, and never
    invalidates on negations or cancellation policy questions.
    """
    if not is_final or not has_active_proposal:
        return False
    cleaned = re.sub(r"\s+", " ", (text or "").strip().lower())
    if not cleaned:
        return False
    if is_cancellation_negation_or_policy(cleaned):
        return False
    if cleaned.endswith("?"):
        return False
    for pat in _QUESTION_OR_REPORTED_PATTERNS:
        if pat.search(cleaned):
            return False
    if _EXPLICIT_BOOKING_DECLINE_RE.search(cleaned):
        return True
    if has_delivered_confirmation:
        return classify_confirmation_intent(cleaned, is_final=True) == "decline"
    return False


def is_committed_cancellation_request(
    text: str,
    *,
    is_final: bool = True,
    has_committed_booking: bool = False,
) -> bool:
    """Return True when the user asks to cancel an already-committed appointment.

    Accepts pronoun forms (e.g. ``"Cancel it."``, ``"Cancel that."``) ONLY when
    ``has_committed_booking`` is True. Rejects negations and policy questions.
    """
    if not is_final:
        return False
    cleaned = re.sub(r"\s+", " ", (text or "").strip().lower())
    if not cleaned or is_cancellation_negation_or_policy(cleaned):
        return False
    # Allow polite request questions like "Can you cancel the appointment you just booked?"
    if has_committed_booking and _COMMITTED_CANCEL_PRONOUN_RE.match(cleaned):
        return True
    if cleaned.endswith("?"):
        return False
    return bool(_COMMITTED_CANCEL_RE.search(cleaned))


def is_post_cancellation_slot_recheck(
    text: str,
    *,
    has_cancelled_booking: bool = False,
) -> bool:
    """Return True when the user asks if a recently cancelled slot is available again."""
    if not has_cancelled_booking:
        return False
    cleaned = re.sub(r"\s+", " ", (text or "").strip().lower())
    if not cleaned:
        return False
    return bool(_POST_CANCEL_SLOT_RECHECK_RE.search(cleaned))


def is_unclear_post_cancellation_availability_question(
    text: str,
    *,
    has_cancelled_booking: bool = False,
    is_dental_only: bool = False,
) -> bool:
    """Detect STT-garbled 'Is that <unknown> available again?' right after cancellation.

    Never hardcodes specific STT misrecognitions; uses workflow context and
    active agent capabilities to ask a safe clarification instead of guessing
    a cross-domain entity.
    """
    if not has_cancelled_booking or not is_dental_only:
        return False
    cleaned = re.sub(r"\s+", " ", (text or "").strip().lower())
    m = _UNCLEAR_POST_CANCEL_AVAIL_RE.match(cleaned)
    if not m:
        return False
    noun = m.group(1).lower()
    return noun not in _KNOWN_AVAIL_NOUNS

_QUESTION_OR_REPORTED_PATTERNS = (
    re.compile(r"\?$"),
    re.compile(r"^(what|how|why|when|where|who|would|could|should|does|do|is|are|can|will|if)\b"),
    re.compile(r"\b(i said|said yes|said no|told you|yesterday|earlier|last time|if i say|what happens if|hypothetically)\b"),
)

_CHANGE_PATTERNS = (
    re.compile(
        r"\b(but|instead|actually|make it|change|move|reschedule|different|earlier|later|not today|tomorrow|monday|tuesday|wednesday|thursday|friday|saturday|sunday|am|pm)\b"
    ),
    re.compile(
        r"\b(cleaning|root canal|consultation|name is|my name|spell it|incorrect|wrong name|spelled wrong|spelt wrong|"
        r"not for me|not for myself|someone else|another person|different person|different patient|"
        r"for him|for her|for them|put it under|change (?:the )?(?:patient|name)|"
        r"friend|father|dad|mother|mom|brother|sister|wife|husband|son|daughter|colleague|partner|relative|parent|cousin)\b"
    ),
    re.compile(
        r"\b(?:book\s+(?:it|that|this)|confirm\s+(?:it|that|this)|appointment(?:\s+is)?)\s+for\s+[a-z]\w*\b"
    ),
)

_AMBIGUOUS_PATTERNS = (
    re.compile(r"^(hmm+|uh[- ]?huh|mm[- ]?hmm|maybe|perhaps|let me think|i suppose|i guess|possibly|not sure|wait|hold on|pause|okay|ok|alright|uh|um)[.!?,\s]*$"),
)

_CONFIRM_PATTERNS = (
    re.compile(
        r"^(?:yes|yeah|yep|sure|okay|ok|alright)?[.,\s]*(?:please\s+)?(?:confirm(?:\s+it|\s+the\s+appointment|\s+that)?|go\s+ahead(?:\s+and\s+book(?:\s+it)?)?|go\s+for\s+it|book\s+it|yes\s*,?\s*please|that\s+works[.,\s]*book(?:\s+it)?)[.!,\s]*$"
    ),
    re.compile(r"^(?:yes|yeah|yep)[.!,\s]*$"),
)


def is_spelled_name_utterance(text: str) -> bool:
    """Return True if ``text`` consists mostly of individually spelled ASCII letters."""
    cleaned = re.sub(r"[.,\-]+", " ", (text or "").strip())
    tokens = [tok for tok in cleaned.split() if tok]
    if len(tokens) < 2:
        return False
    # Strip optional intro phrases like "it is spelled", "my name is".
    prefix_words = {"it", "is", "it's", "its", "spelled", "spelt", "no", "yes", "name", "my", "the", "letter", "letters"}
    while tokens and tokens[0].lower() in prefix_words and len(tokens[0]) > 1:
        tokens.pop(0)
    if len(tokens) < 2:
        return False
    return all(len(t) == 1 and t.isalpha() for t in tokens)


def assemble_spelled_name(fragments: list[str]) -> str | None:
    """Assemble spelled letters across one or more utterances into a capitalized name.

    Returns ``None`` when fewer than 2 letters are recovered. Never guesses missing letters.
    """
    letters: list[str] = []
    prefix_words = {"it", "is", "it's", "its", "spelled", "spelt", "no", "yes", "name", "my", "the", "letter", "letters"}
    for frag in fragments:
        cleaned = re.sub(r"[.,\-]+", " ", (frag or "").strip())
        tokens = [tok for tok in cleaned.split() if tok]
        for tok in tokens:
            if len(tok) == 1 and tok.isalpha():
                letters.append(tok.upper())
            elif tok.lower() in prefix_words:
                continue
            else:
                # Non-letter word inside fragment; stop assembling safely.
                return None
    if len(letters) < 2:
        return None
    return "".join(letters).capitalize()


def classify_confirmation_intent(text: str, *, is_final: bool = True) -> UserConfirmationIntent:
    """Conservatively classify user intent while a booking confirmation is pending.

    Never authorizes writes from interim transcripts, backchannels, questions,
    quoted/past statements, or modified requests.
    """
    if not is_final:
        return "none"
    cleaned = re.sub(r"\s+", " ", (text or "").strip().lower())
    if not cleaned:
        return "none"
    stripped = re.sub(r"[.!?,;:]+", "", cleaned).strip()

    for pat in _AMBIGUOUS_PATTERNS:
        if pat.match(cleaned) or pat.match(stripped):
            return "ambiguous"

    # Negations and policy questions (e.g. "Don't cancel it.", "What's your cancellation policy?")
    # must never be treated as a decline.
    if is_cancellation_negation_or_policy(cleaned):
        return "ambiguous"

    # Explicit booking refusal (e.g. "Actually, I don't want to book it.") MUST take
    # precedence over _CHANGE_PATTERNS matching "actually".
    if _EXPLICIT_BOOKING_DECLINE_RE.search(cleaned):
        for qpat in _QUESTION_OR_REPORTED_PATTERNS:
            if qpat.search(cleaned):
                return "ambiguous"
        return "decline"

    for pat in _DECLINE_PATTERNS:
        if pat.search(cleaned):
            return "decline"

    # A phrase like "yes, but make it 4 PM instead" MUST invalidate the old summary.
    for pat in _CHANGE_PATTERNS:
        if pat.search(cleaned):
            return "change_details"

    # Questions and reported/past statements (e.g. "I said yes yesterday",
    # "What happens if I say yes?") must NEVER authorize a write.
    for pat in _QUESTION_OR_REPORTED_PATTERNS:
        if pat.search(cleaned):
            return "ambiguous"

    for pat in _CONFIRM_PATTERNS:
        if pat.match(cleaned) or pat.match(stripped):
            return "confirm"

    return "ambiguous"


def compute_request_fingerprint(
    *,
    organization_id: str,
    agent_id: str,
    slot_id: str,
    service_name: str,
    customer_name: str,
) -> str:
    """SHA-256 fingerprint of the canonical booking payload for idempotency checks."""
    canonical = json.dumps(
        {
            "organization_id": organization_id,
            "agent_id": agent_id,
            "slot_id": slot_id,
            "service_name": service_name.strip().lower(),
            "customer_name": re.sub(r"\s+", " ", customer_name.strip().lower()),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def generate_booking_reference() -> str:
    """Generate a compact human-readable unique booking reference (e.g. AV-7K3M9P)."""
    alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
    suffix = "".join(secrets.choice(alphabet) for _ in range(6))
    return f"AV-{suffix}"


@dataclass(slots=True)
class OfferedSlot:
    option: int
    slot_id: str
    provider_name: str
    service_name: str
    starts_at: datetime
    ends_at: datetime
    local_date: str
    local_time: str
    provider_id: str | None = None
    business_local_date: str | None = None
    snapshot_revision: int = 0
    timezone_name: str | None = None


@dataclass(slots=True)
class OfferedProperty:
    option: int
    property_id: str
    listing_reference: str
    title: str
    city: str
    location: str
    bedrooms: int
    price_inr: int
    availability_status: str


@dataclass(slots=True)
class PendingBookingConfirmation:
    confirmation_id: str
    session_id: str
    user_id: str
    organization_id: str
    agent_id: str
    originating_turn_id: int
    selected_slot_id: str
    provider_name: str
    service_name: str
    customer_name: str
    customer_phone: str | None
    local_date: str
    local_time: str
    starts_at_iso: str
    idempotency_key: str
    request_fingerprint: str
    created_at: float
    expires_at: float
    proposal_revision: int = 1
    action_type: Literal["book_appointment"] = "book_appointment"
    timezone_name: str = "Asia/Kolkata"
    summary_delivered: bool = False
    summary_generation_id: int | None = None
    summary_playback_state: SummaryPlaybackState = "not_started"
    summary_tx_completed_at: float | None = None
    summary_playback_completed_at: float | None = None
    summary_replay_count: int = 0
    state: ConfirmationState = "awaiting_confirmation"
    booking_reference: str | None = None
    last_error: str | None = None
    patient_identity_source: PatientIdentitySource = "unknown"
    patient_identity_verified: bool = False

    def is_expired(self, now: float | None = None) -> bool:
        return (now if now is not None else time.monotonic()) >= self.expires_at

    def mark_summary_queued(self, generation_id: int) -> None:
        """Bind a new summary generation to this proposal revision (not yet delivered)."""
        self.summary_generation_id = generation_id
        self.summary_delivered = False
        self.summary_playback_state = "queued"
        self.summary_tx_completed_at = None
        self.summary_playback_completed_at = None

    def mark_summary_tx_completed(self, generation_id: int, *, now: float | None = None) -> bool:
        """Record server WebSocket transmission completion (does NOT authorize booking)."""
        if (
            self.state != "awaiting_confirmation"
            or self.summary_generation_id != generation_id
            or self.summary_playback_state in ("interrupted", "failed")
        ):
            return False
        self.summary_tx_completed_at = now if now is not None else time.monotonic()
        self.summary_playback_state = "sent"
        # Explicitly keep summary_delivered False until browser playback completes.
        return True

    def mark_summary_playback_verified(
        self,
        generation_id: int,
        *,
        session_id: str | None = None,
        now: float | None = None,
    ) -> tuple[bool, str | None]:
        """Authorize booking confirmation ONLY when the matching summary playback finished."""
        if session_id is not None and session_id != self.session_id:
            return False, "session_mismatch"
        if self.state != "awaiting_confirmation":
            return False, f"invalid_state_{self.state}"
        if self.is_expired(now):
            self.state = "expired"
            self.summary_delivered = False
            return False, "proposal_expired"
        if self.summary_generation_id is None or generation_id != self.summary_generation_id:
            return False, "generation_mismatch"
        if self.summary_playback_state in ("interrupted", "failed"):
            return False, f"summary_{self.summary_playback_state}"
        if self.summary_playback_state not in ("sent", "transmitting"):
            return False, "summary_not_transmitted"
        self.summary_playback_completed_at = now if now is not None else time.monotonic()
        self.summary_playback_state = "playback_verified"
        self.summary_delivered = True
        return True, None

    def mark_summary_interrupted(
        self, generation_id: int | None = None, *, failed: bool = False
    ) -> bool:
        """Invalidate delivery eligibility when summary generation/playback is interrupted or fails."""
        if generation_id is not None and self.summary_generation_id != generation_id:
            return False
        if self.state != "awaiting_confirmation":
            return False
        self.summary_delivered = False
        self.summary_generation_id = None
        self.summary_playback_state = "failed" if failed else "interrupted"
        self.summary_tx_completed_at = None
        self.summary_playback_completed_at = None
        return True

    def can_confirm(
        self,
        *,
        expected_revision: int | None = None,
        now: float | None = None,
    ) -> tuple[bool, str | None]:
        """Return ``(eligible, rejection_reason)`` for executing this booking proposal."""
        if self.state == "executing":
            return False, "already_executing"
        if self.state != "awaiting_confirmation":
            return False, f"invalid_state_{self.state}"
        if expected_revision is not None and self.proposal_revision != expected_revision:
            return False, "stale_proposal_revision"
        if self.is_expired(now):
            self.state = "expired"
            self.summary_delivered = False
            return False, "proposal_expired"
        if self.summary_generation_id is None:
            return False, "summary_generation_missing"
        if self.summary_playback_state != "playback_verified" or not self.summary_delivered:
            return False, f"summary_not_verified_{self.summary_playback_state}"
        if not self.customer_name or not self.customer_name.strip():
            return False, "unresolved_patient"
        return True, None

    def summary_sentence(self) -> str:
        return (
            f"Shall I book {self.service_name.lower()} for {self.customer_name} "
            f"with {self.provider_name} on {self.local_date} at {self.local_time}?"
        )

    def to_event_payload(self) -> dict[str, Any]:
        return {
            "confirmation_id": self.confirmation_id,
            "action_type": self.action_type,
            "proposal_revision": self.proposal_revision,
            "confirmation_state": self.state,
            "summary_playback_state": self.summary_playback_state,
            "service_name": self.service_name,
            "provider_name": self.provider_name,
            "local_date": self.local_date,
            "local_time": self.local_time,
            "booking_reference": self.booking_reference,
        }


@dataclass(slots=True)
class PendingCancellationConfirmation:
    """Server-owned, capability-bound approval record for cancelling ONE session-authorized booking."""

    confirmation_id: str
    session_id: str
    user_id: str
    organization_id: str
    agent_id: str
    originating_turn_id: int
    appointment_id: str
    booking_reference: str
    slot_id: str
    provider_name: str
    service_name: str
    customer_name: str
    local_date: str
    local_time: str
    starts_at_iso: str
    idempotency_key: str
    created_at: float
    expires_at: float
    timezone_name: str = "Asia/Kolkata"
    reason: str | None = None
    proposal_revision: int = 1
    action_type: Literal["cancel_appointment"] = "cancel_appointment"
    summary_delivered: bool = False
    summary_generation_id: int | None = None
    summary_playback_state: SummaryPlaybackState = "not_started"
    summary_tx_completed_at: float | None = None
    summary_playback_completed_at: float | None = None
    summary_replay_count: int = 0
    clarification_attempts: int = 0
    state: CancellationState = "awaiting_confirmation"
    last_error: str | None = None

    def is_expired(self, now: float | None = None) -> bool:
        return (now if now is not None else time.monotonic()) >= self.expires_at

    def mark_summary_queued(self, generation_id: int) -> None:
        self.summary_generation_id = generation_id
        self.summary_delivered = False
        self.summary_playback_state = "queued"
        self.summary_tx_completed_at = None
        self.summary_playback_completed_at = None

    def mark_summary_tx_completed(self, generation_id: int, *, now: float | None = None) -> bool:
        if (
            self.state != "awaiting_confirmation"
            or self.summary_generation_id != generation_id
            or self.summary_playback_state in ("interrupted", "failed")
        ):
            return False
        self.summary_tx_completed_at = now if now is not None else time.monotonic()
        self.summary_playback_state = "sent"
        return True

    def mark_summary_playback_verified(
        self,
        generation_id: int,
        *,
        session_id: str | None = None,
        now: float | None = None,
    ) -> tuple[bool, str | None]:
        if session_id is not None and session_id != self.session_id:
            return False, "session_mismatch"
        if self.state != "awaiting_confirmation":
            return False, f"invalid_state_{self.state}"
        if self.is_expired(now):
            self.state = "expired"
            self.summary_delivered = False
            return False, "proposal_expired"
        if self.summary_generation_id is None or generation_id != self.summary_generation_id:
            return False, "generation_mismatch"
        if self.summary_playback_state in ("interrupted", "failed"):
            return False, f"summary_{self.summary_playback_state}"
        if self.summary_playback_state not in ("sent", "transmitting"):
            return False, "summary_not_transmitted"
        self.summary_playback_completed_at = now if now is not None else time.monotonic()
        self.summary_playback_state = "playback_verified"
        self.summary_delivered = True
        return True, None

    def mark_summary_interrupted(
        self, generation_id: int | None = None, *, failed: bool = False
    ) -> bool:
        if generation_id is not None and self.summary_generation_id != generation_id:
            return False
        if self.state != "awaiting_confirmation":
            return False
        self.summary_delivered = False
        self.summary_generation_id = None
        self.summary_playback_state = "failed" if failed else "interrupted"
        self.summary_tx_completed_at = None
        self.summary_playback_completed_at = None
        return True

    def can_confirm(
        self,
        *,
        expected_revision: int | None = None,
        now: float | None = None,
    ) -> tuple[bool, str | None]:
        if self.state == "executing":
            return False, "already_executing"
        if self.state != "awaiting_confirmation":
            return False, f"invalid_state_{self.state}"
        if expected_revision is not None and self.proposal_revision != expected_revision:
            return False, "stale_proposal_revision"
        if self.is_expired(now):
            self.state = "expired"
            self.summary_delivered = False
            return False, "proposal_expired"
        if self.summary_generation_id is None:
            return False, "summary_generation_missing"
        if self.summary_playback_state != "playback_verified" or not self.summary_delivered:
            return False, f"summary_not_verified_{self.summary_playback_state}"
        return True, None

    def summary_sentence(self) -> str:
        return (
            f"Shall I cancel {self.customer_name}'s {self.service_name.lower()} "
            f"with {self.provider_name} on {self.local_date} at {self.local_time}?"
        )

    def to_event_payload(self) -> dict[str, Any]:
        return {
            "confirmation_id": self.confirmation_id,
            "action_type": self.action_type,
            "proposal_revision": self.proposal_revision,
            "confirmation_state": self.state,
            "summary_playback_state": self.summary_playback_state,
            "service_name": self.service_name,
            "provider_name": self.provider_name,
            "local_date": self.local_date,
            "local_time": self.local_time,
            "booking_reference": self.booking_reference,
        }


@dataclass(slots=True)
class SessionToolMemory:
    """Bounded per-session workflow state for slots, properties, names, and one pending booking."""

    session_id: str
    user_id: str
    organization_id: str
    agent_id: str
    confirmation_ttl_seconds: int = 120
    # Raw tool result ordering (never assumed to equal spoken order).
    recent_slots: list[OfferedSlot] = field(default_factory=list)
    recent_properties: list[OfferedProperty] = field(default_factory=list)
    # Ordered options intentionally included in authoritative speech vs verified/partial.
    intended_spoken_slots: list[OfferedSlot] = field(default_factory=list)
    presented_slots: list[OfferedSlot] = field(default_factory=list)
    partially_presented_slots: list[OfferedSlot] = field(default_factory=list)
    presented_properties: list[OfferedProperty] = field(default_factory=list)
    last_offered_slot_id: str | None = None
    clarification_candidate_slot_id: str | None = None
    clarification_reason: str | None = None
    clarification_attempts: int = 0
    slot_presentation_complete: bool = True
    property_presentation_complete: bool = True
    # Structured booking workflow state (survives rolling LLM history window).
    active_workflow: WorkflowType = "none"
    workflow_state: WorkflowState = "idle"
    selected_slot_id: str | None = None
    selected_provider_id: str | None = None
    selected_service_name: str | None = None
    selected_provider_name: str | None = None
    selected_start_at: str | None = None
    selected_end_at: str | None = None
    selected_timezone: str | None = None
    requested_date: str | None = None
    requested_date_source: DateSource = "none"
    requested_date_text: str | None = None
    requested_period: Literal["morning", "afternoon", "evening", "any"] = "any"
    requested_service: str | None = None
    preferred_provider: str | None = None
    preferred_time: str | None = None
    requested_time_text: str | None = None
    availability_snapshot_revision: int = 0
    # M7.4.3.6 authoritative snapshot integrity metadata:
    snapshot_requested_date: str | None = None
    snapshot_search_days: int = 1
    snapshot_timezone: str | None = None
    snapshot_service: str | None = None
    snapshot_provider: str | None = None
    snapshot_period: str = "any"
    snapshot_searched_at: str | None = None
    snapshot_organization_id: str | None = None
    snapshot_agent_id: str | None = None
    default_timezone: str = "Asia/Kolkata"
    # Active per-turn tool execution policy enforced at the ToolExecutor boundary:
    active_tool_policy: str | None = None
    active_allowed_tools: tuple[str, ...] | None = None
    clarification_candidate_slot_ids: list[str] = field(default_factory=list)
    last_clarification_subject: str | None = None
    pending_availability_offer: dict[str, Any] | None = None
    service_clarification_accepted: bool = False
    awaiting_field: WorkflowField | None = None
    caller_name: str | None = None
    caller_name_source: PatientIdentitySource = "unknown"
    patient_name: str | None = None
    patient_name_source: PatientIdentitySource = "unknown"
    patient_name_verified: bool = False
    patient_candidate: str | None = None
    beneficiary: Literal["self", "other", "unknown"] = "unknown"
    beneficiary_candidate: Literal["self", "other", "unknown"] = "unknown"
    patient_relationship: str | None = None
    patient_unresolved: bool = False
    caller_mentioned_symptom: bool = False
    validated_phone: str | None = None
    phone_digit_buffer: str = ""
    phone_required: bool = False
    last_knowledge_subject: str | None = None
    workflow_resolution_source: str | None = None
    pending_approval_revision: int | None = None
    last_transition: tuple[WorkflowState, WorkflowState, str] | None = None
    name_clarification_attempts: int = 0
    last_question_type: str | None = None
    last_assistant_question: str | None = None
    proposal_revision_counter: int = 0
    cancellation_proposal_revision_counter: int = 0
    pending_booking: PendingBookingConfirmation | None = None
    pending_booking_early_speech_at: float | None = None
    pending_cancellation: PendingCancellationConfirmation | None = None
    pending_cancellation_early_speech_at: float | None = None
    # Confirmation-specific speech-segment guard against committing an earlier affirmative
    # while a resumed speech segment is still awaiting final transcription.
    confirmation_pending_speech_segment: bool = False
    last_vad_start_at: float | None = None
    last_final_transcript_at: float | None = None
    last_committed_booking: dict[str, Any] | None = None
    last_cancelled_booking: dict[str, Any] | None = None
    committed_bookings: list[dict[str, Any]] = field(default_factory=list)

    def transition_workflow(
        self,
        next_state: WorkflowState,
        *,
        reason: str = "",
    ) -> tuple[WorkflowState, WorkflowState]:
        """Transition ``workflow_state`` and ``awaiting_field`` atomically to a valid pair."""
        prev = self.workflow_state
        self.workflow_state = next_state
        self.awaiting_field = _WORKFLOW_TO_AWAITING_FIELD[next_state]
        if next_state != "idle":
            if next_state in (
                "awaiting_date",
                "awaiting_availability",
                "awaiting_slot",
                "awaiting_slot_clarification",
                "awaiting_service_clarification",
                "awaiting_beneficiary",
                "awaiting_customer_name",
                "awaiting_phone",
                "awaiting_booking_approval",
                "executing_booking",
                "booking_confirmed",
            ):
                self.active_workflow = "appointment_booking"
        else:
            if not self.recent_properties and not self.presented_properties:
                self.active_workflow = "none"
        self.last_transition = (prev, next_state, reason)
        return prev, next_state

    def update_constraints(
        self,
        *,
        requested_date: str | None = None,
        requested_date_source: DateSource | None = None,
        requested_date_text: str | None = None,
        requested_period: Literal["morning", "afternoon", "evening", "any"] | None = None,
        requested_service: str | None = None,
        preferred_provider: str | None = None,
        preferred_time: str | None = None,
        invalidate_approval: bool = True,
    ) -> tuple[list[str], int]:
        """Field-level constraint update preserving all unrelated booking constraints.

        Returns ``(changed_fields, preserved_count)``.
        """
        changed: list[str] = []
        preserved = 0

        def _apply(attr: str, val: Any) -> None:
            nonlocal preserved
            if val is None:
                if getattr(self, attr) is not None and getattr(self, attr) not in ("", "any", "none"):
                    preserved += 1
                return
            if getattr(self, attr) != val:
                setattr(self, attr, val)
                changed.append(attr)
            elif val not in ("", "any", "none"):
                preserved += 1

        _apply("requested_date", requested_date)
        if requested_date_source is not None and requested_date is not None:
            self.requested_date_source = requested_date_source
        _apply("requested_date_text", requested_date_text)
        _apply("requested_period", requested_period)
        _apply("requested_service", requested_service)
        _apply("preferred_provider", preferred_provider)
        _apply("preferred_time", preferred_time)

        if invalidate_approval and changed:
            if self.pending_booking is not None and self.pending_booking.state in (
                "awaiting_confirmation",
                "confirmed",
            ):
                self.invalidate_pending("declined")
                self.pending_approval_revision = None
            if any(
                f in changed
                for f in ("requested_date", "requested_service", "preferred_provider", "preferred_time", "requested_period")
            ):
                self.service_clarification_accepted = False
        return changed, preserved

    def missing_required_fields(self) -> list[str]:
        """Return ordered missing mandatory fields for booking approval."""
        missing: list[str] = []
        if not self.selected_slot_id:
            missing.append("slot")
        if self.beneficiary == "other" and not self.patient_name:
            missing.append("patient_name")
        elif self.beneficiary == "unknown" and self.beneficiary_candidate == "other" and not self.patient_name:
            missing.append("beneficiary")
        elif not self.patient_name:
            missing.append("customer_name")
        if self.phone_required and not self.validated_phone:
            missing.append("phone")
        return missing

    def set_pending_availability_offer(
        self,
        *,
        service_name: str | None = None,
        provider_name: str | None = None,
        date_text: str | None = None,
        period: Literal["morning", "afternoon", "evening", "any"] | None = None,
        subject: str | None = None,
    ) -> None:
        """Record a single explicit outstanding read-only availability offer."""
        self.pending_availability_offer = {
            "service_name": service_name or self.requested_service,
            "provider_name": provider_name or self.preferred_provider,
            "date_text": date_text or self.requested_date or self.requested_date_text,
            "period": period or self.requested_period,
            "subject": subject or service_name or self.requested_service or "appointments",
        }
        self.last_clarification_subject = self.pending_availability_offer["subject"]

    def clear_pending_availability_offer(self) -> None:
        self.pending_availability_offer = None

    def append_phone_digits(self, text: str) -> tuple[str, bool]:
        """Accumulate spoken or numeric phone digits strictly in order.

        Does NOT assume country codes or invent digits. Returns ``(digit_count_status_only, is_complete)``
        where the first value is the masked length descriptor or the buffered digits strictly for internal validation.
        Never log raw returned digits.
        """
        word_map = {
            "zero": "0", "oh": "0", "o": "0",
            "one": "1", "two": "2", "three": "3", "four": "4",
            "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
        }
        tokens = re.findall(r"\d+|[a-zA-Z]+", (text or "").lower())
        added: list[str] = []
        for tok in tokens:
            if tok.isdigit():
                added.extend(list(tok))
            elif tok in word_map:
                added.append(word_map[tok])
        if added:
            self.phone_digit_buffer = (self.phone_digit_buffer + "".join(added))[:15]
        # Minimum 10 digits only when no country-specific rule is configured,
        # and only when phone_required is explicitly enabled by business config.
        is_complete = len(self.phone_digit_buffer) >= 10 and self.phone_digit_buffer.isdigit()
        if is_complete:
            self.validated_phone = self.phone_digit_buffer
        else:
            self.validated_phone = None
        return self.phone_digit_buffer, is_complete

    def clear_phone_buffer(self) -> None:
        self.phone_digit_buffer = ""
        self.validated_phone = None

    def start_independent_booking(self) -> None:
        """Reset stale booking constraints when starting an explicitly independent new booking."""
        self.invalidate_pending("declined")
        self.recent_slots.clear()
        self.intended_spoken_slots.clear()
        self.presented_slots.clear()
        self.partially_presented_slots.clear()
        self.last_offered_slot_id = None
        self.clarification_candidate_slot_id = None
        self.clarification_candidate_slot_ids.clear()
        self.clarification_reason = None
        self.clarification_attempts = 0
        self.last_clarification_subject = None
        self.pending_availability_offer = None
        self.selected_slot_id = None
        self.selected_provider_id = None
        self.selected_service_name = None
        self.selected_provider_name = None
        self.selected_start_at = None
        self.selected_end_at = None
        self.selected_timezone = None
        self.requested_date = None
        self.requested_date_source = "none"
        self.requested_date_text = None
        self.requested_period = "any"
        self.requested_service = None
        self.preferred_provider = None
        self.preferred_time = None
        self.requested_time_text = None
        self.snapshot_requested_date = None
        self.snapshot_search_days = 1
        self.snapshot_timezone = None
        self.snapshot_service = None
        self.snapshot_provider = None
        self.snapshot_period = "any"
        self.snapshot_searched_at = None
        self.snapshot_organization_id = None
        self.snapshot_agent_id = None
        self.service_clarification_accepted = False
        self.patient_name = None
        self.patient_name_source = "unknown"
        self.patient_name_verified = False
        self.patient_candidate = None
        self.beneficiary = "unknown"
        self.beneficiary_candidate = "unknown"
        self.patient_relationship = None
        self.patient_unresolved = False
        self.caller_mentioned_symptom = False
        self.validated_phone = None
        self.phone_digit_buffer = ""
        self.pending_approval_revision = None
        self.transition_workflow("awaiting_date", reason="independent_new_booking")

    def is_snapshot_compatible(
        self,
        *,
        requested_date: str | None = None,
        requested_service: str | None = None,
        requested_provider: str | None = None,
        timezone_name: str | None = None,
    ) -> tuple[bool, str | None]:
        """Verify current availability snapshot satisfies explicit constraints."""
        if not self.recent_slots and not self.presented_slots:
            return False, "no_snapshot"
        eff_org = self.snapshot_organization_id
        eff_agent = self.snapshot_agent_id
        if eff_org and eff_org != self.organization_id:
            return False, "organization_mismatch"
        if eff_agent and eff_agent != self.agent_id:
            return False, "agent_mismatch"
        eff_tz = timezone_name or self.snapshot_timezone
        if self.snapshot_timezone and eff_tz and self.snapshot_timezone != eff_tz:
            return False, "timezone_mismatch"
        req_date = requested_date if requested_date is not None else self.requested_date
        if req_date:
            if self.snapshot_search_days == 1 and self.snapshot_requested_date and self.snapshot_requested_date != req_date:
                return False, "snapshot_date_mismatch"
            pool = self.presented_slots or self.recent_slots
            if self.snapshot_search_days == 1 and any(
                s.business_local_date and s.business_local_date != req_date for s in pool
            ):
                return False, "slot_date_mismatch"
        if requested_service and self.snapshot_service:
            if self.snapshot_service.strip().lower() != requested_service.strip().lower():
                return False, "snapshot_service_mismatch"
        if requested_provider and self.snapshot_provider:
            if requested_provider.strip().lower() not in self.snapshot_provider.strip().lower():
                return False, "snapshot_provider_mismatch"
        return True, None

    def invalidate_incompatible_selection(self, *, reason: str = "constraint_changed") -> None:
        """Invalidate slot selection and pending proposal while preserving patient details."""
        if self.pending_booking is not None and self.pending_booking.state in (
            "awaiting_confirmation",
            "confirmed",
        ):
            self.invalidate_pending("declined")
            self.pending_approval_revision = None
        self.selected_slot_id = None
        self.selected_provider_id = None
        self.selected_service_name = None
        self.selected_provider_name = None
        self.selected_start_at = None
        self.selected_end_at = None
        self.recent_slots = []
        self.intended_spoken_slots = []
        self.presented_slots = []
        self.partially_presented_slots = []
        self.last_offered_slot_id = None
        self.clarification_candidate_slot_id = None
        self.clarification_candidate_slot_ids = []
        self.slot_presentation_complete = False
        self.service_clarification_accepted = False
        if self.workflow_state in (
            "awaiting_slot",
            "awaiting_slot_clarification",
            "awaiting_service_clarification",
            "awaiting_booking_approval",
            "awaiting_customer_name",
            "awaiting_beneficiary",
            "awaiting_phone",
        ):
            self.transition_workflow("awaiting_availability", reason=reason)

    def set_recent_slots(
        self,
        slots: list[OfferedSlot],
        *,
        preserve_selection: bool = False,
        requested_date: str | None = None,
        search_days: int = 1,
        timezone_name: str | None = None,
        service_name: str | None = None,
        provider_name: str | None = None,
        period: str = "any",
        searched_at: str | None = None,
    ) -> None:
        self.availability_snapshot_revision += 1
        rev = self.availability_snapshot_revision
        eff_tz_name = timezone_name or self.default_timezone
        from app.tools.schemas import get_business_tz

        tz_obj = get_business_tz(eff_tz_name)
        tagged: list[OfferedSlot] = []
        for s in slots[:5]:
            if not s.business_local_date and s.starts_at is not None:
                s.business_local_date = s.starts_at.astimezone(tz_obj).date().isoformat()
            s.snapshot_revision = rev
            if not s.timezone_name:
                s.timezone_name = eff_tz_name
            tagged.append(s)
        self.recent_slots = tagged
        self.snapshot_requested_date = requested_date
        self.snapshot_search_days = search_days
        self.snapshot_timezone = eff_tz_name
        self.snapshot_service = service_name
        self.snapshot_provider = provider_name
        self.snapshot_period = period
        self.snapshot_searched_at = searched_at
        self.snapshot_organization_id = self.organization_id
        self.snapshot_agent_id = self.agent_id
        # Reset presented mapping until the assistant actually speaks options.
        self.intended_spoken_slots = []
        self.presented_slots = []
        self.partially_presented_slots = []
        self.last_offered_slot_id = None
        self.clarification_candidate_slot_id = None
        self.clarification_candidate_slot_ids = []
        self.clarification_reason = None
        self.clarification_attempts = 0
        self.slot_presentation_complete = False
        if not preserve_selection:
            self.selected_slot_id = None
            self.selected_provider_id = None
            self.selected_service_name = None
            self.selected_provider_name = None
            if slots:
                self.active_workflow = "appointment_booking"
                self.transition_workflow("awaiting_slot", reason="availability_loaded")

    def record_clarification(self, reason: str, candidate: OfferedSlot | None = None) -> int:
        """Track clarification reason & consecutive attempts to prevent infinite loops."""
        if self.clarification_reason == reason:
            self.clarification_attempts += 1
        else:
            self.clarification_reason = reason
            self.clarification_attempts = 1
        if candidate is not None:
            self.clarification_candidate_slot_id = candidate.slot_id
        return self.clarification_attempts

    def reset_clarification(self) -> None:
        self.clarification_reason = None
        self.clarification_attempts = 0
        self.clarification_candidate_slot_id = None
        self.clarification_candidate_slot_ids = []

    def get_single_candidate_slot(self) -> OfferedSlot | None:
        """Return the single validated candidate slot if unambiguously identifiable."""
        pool = self.presented_slots or self.recent_slots
        if len(self.clarification_candidate_slot_ids) == 1:
            target = self.clarification_candidate_slot_ids[0]
            found = next((s for s in pool if s.slot_id == target), None)
            if found is not None:
                return found
        if self.clarification_candidate_slot_id:
            found = next((s for s in pool if s.slot_id == self.clarification_candidate_slot_id), None)
            if found is not None:
                return found
        if self.last_offered_slot_id:
            found = next((s for s in pool if s.slot_id == self.last_offered_slot_id), None)
            if found is not None:
                return found
        if len(self.presented_slots) == 1:
            return self.presented_slots[0]
        if len(self.recent_slots) == 1:
            return self.recent_slots[0]
        return None

    def select_slot(
        self,
        slot: OfferedSlot,
        *,
        service_name: str | None = None,
        timezone_name: str | None = None,
    ) -> None:
        """Persist the caller's chosen stable slot across missing/failed name turns."""
        prev_slot_id = self.selected_slot_id
        self.active_workflow = "appointment_booking"
        self.selected_slot_id = slot.slot_id
        self.selected_provider_id = getattr(slot, "provider_id", None)
        self.selected_service_name = service_name or slot.service_name
        self.selected_provider_name = slot.provider_name
        self.selected_start_at = slot.starts_at.isoformat()
        self.selected_end_at = slot.ends_at.isoformat()
        eff_tz_name = timezone_name or self.selected_timezone or getattr(slot, "timezone_name", None) or self.snapshot_timezone or self.default_timezone
        self.selected_timezone = eff_tz_name
        # Derive ISO date using configured business timezone (NEVER raw UTC date).
        from app.tools.schemas import get_business_tz

        slot_local_date_iso = getattr(slot, "business_local_date", None)
        if not slot_local_date_iso and slot.starts_at is not None:
            tz_obj = get_business_tz(eff_tz_name)
            slot_local_date_iso = slot.starts_at.astimezone(tz_obj).date().isoformat()
            if hasattr(slot, "business_local_date"):
                slot.business_local_date = slot_local_date_iso
        if not self.requested_date and slot_local_date_iso:
            self.requested_date = slot_local_date_iso
            self.requested_date_source = "slot_derived"
        if not self.requested_date_text:
            self.requested_date_text = slot.local_date
        self.requested_time_text = slot.local_time
        self.preferred_time = slot.local_time
        if prev_slot_id and prev_slot_id != slot.slot_id:
            self.service_clarification_accepted = False
        self.reset_clarification()
        # Advance workflow state out of awaiting_slot when a concrete slot is selected.
        if self.workflow_state in ("idle", "awaiting_slot", "awaiting_slot_clarification", "awaiting_availability"):
            if self.beneficiary == "other" and not self.patient_name:
                self.transition_workflow("awaiting_customer_name", reason="slot_selected_need_patient_name")
            elif self.beneficiary == "unknown" and self.beneficiary_candidate == "other" and not self.patient_name:
                self.transition_workflow("awaiting_beneficiary", reason="slot_selected_need_beneficiary")
            elif not self.patient_name:
                self.transition_workflow("awaiting_customer_name", reason="slot_selected_need_customer_name")
            elif self.phone_required and not self.validated_phone:
                self.transition_workflow("awaiting_phone", reason="slot_selected_need_phone")
            else:
                self.transition_workflow("awaiting_booking_approval", reason="slot_selected_ready_for_approval")

    def clear_selected_slot(self) -> None:
        self.selected_slot_id = None
        self.selected_provider_id = None
        self.selected_service_name = None
        self.selected_provider_name = None
        self.selected_start_at = None
        self.selected_end_at = None
        self.selected_timezone = None
        self.service_clarification_accepted = False
        if self.workflow_state in (
            "awaiting_customer_name",
            "awaiting_service_clarification",
            "awaiting_beneficiary",
            "awaiting_phone",
            "awaiting_booking_approval",
        ):
            self.transition_workflow("awaiting_slot" if (self.presented_slots or self.recent_slots) else "idle", reason="selected_slot_cleared")

    def get_selected_slot(self) -> OfferedSlot | None:
        if not self.selected_slot_id:
            return None
        for pool in (self.presented_slots, self.recent_slots):
            found = next((s for s in pool if s.slot_id == self.selected_slot_id), None)
            if found is not None:
                return found
        return None

    def record_caller_name(
        self,
        name: str,
        *,
        source: PatientIdentitySource = "current_session_explicit_introduction",
    ) -> None:
        cleaned = re.sub(r"\s+", " ", (name or "").strip())
        if cleaned and not is_generic_affirmative(cleaned):
            self.caller_name = cleaned
            self.caller_name_source = source

    def record_patient_name(
        self,
        name: str,
        *,
        source: PatientIdentitySource,
        verified: bool = True,
    ) -> bool:
        cleaned = re.sub(r"\s+", " ", (name or "").strip())
        if not cleaned or is_generic_affirmative(cleaned):
            return False
        if source not in AUTHORITATIVE_IDENTITY_SOURCES:
            return False
        self.patient_name = cleaned
        self.patient_name_source = source
        self.patient_name_verified = bool(verified)
        self.patient_unresolved = False
        self.reset_name_attempts()
        return True

    def clear_patient_identity(self) -> None:
        self.patient_name = None
        self.patient_name_source = "unknown"
        self.patient_name_verified = False

    def has_verified_patient_identity(self) -> bool:
        return bool(
            self.patient_name
            and self.patient_name.strip()
            and self.patient_name_verified
            and self.patient_name_source in AUTHORITATIVE_IDENTITY_SOURCES
            and not self.patient_unresolved
        )

    def missing_patient_name_prompt(self) -> str:
        if self.beneficiary == "other":
            rel = (self.patient_relationship or "").strip().lower()
            if rel:
                return f"What is your {rel}'s full name?"
            return "What is the patient's full name?"
        return "What full name should I use for the appointment?"

    def resolve_authoritative_patient_name(
        self,
        llm_customer_name: str | None = None,
    ) -> tuple[str | None, PatientIdentitySource, bool, str | None]:
        """Resolve authoritative patient name strictly from verified current-session provenance.

        Returns ``(resolved_name, source, verified, rejection_reason)``.
        An unsupported LLM-generated ``customer_name`` never establishes patient identity.
        """
        raw_llm = re.sub(r"\s+", " ", (llm_customer_name or "").strip())
        if raw_llm and is_generic_affirmative(raw_llm):
            return None, "unknown", False, "generic_affirmative"

        if self.has_verified_patient_identity():
            assert self.patient_name is not None
            return self.patient_name.strip(), self.patient_name_source, True, None

        # When the caller explicitly introduced themselves and beneficiary is self,
        # reuse caller_name without unnecessary repetition.
        if (
            self.beneficiary == "self"
            and self.caller_name
            and self.caller_name_source in AUTHORITATIVE_IDENTITY_SOURCES
            and not self.patient_unresolved
        ):
            self.patient_name = self.caller_name.strip()
            self.patient_name_source = self.caller_name_source
            self.patient_name_verified = True
            return self.patient_name, self.patient_name_source, True, None

        if raw_llm:
            return None, "unknown", False, "unverified_llm_customer_name"

        return None, "unknown", False, "missing_patient_name"

    def record_name_clarification_attempt(self) -> bool:
        """Increment failed/uncertain name capture counter; return True to ask for spelling."""
        self.name_clarification_attempts += 1
        return self.should_request_name_spelling()

    def should_request_name_spelling(self) -> bool:
        return self.name_clarification_attempts >= 2

    def reset_name_attempts(self) -> None:
        self.name_clarification_attempts = 0

    def has_distinct_services_in_slots(self, slots: list[OfferedSlot] | None = None) -> bool:
        pool = slots if slots is not None else (self.presented_slots or self.recent_slots)
        return len({s.service_name.strip().lower() for s in pool if s.service_name}) > 1

    def set_presented_slots(
        self,
        slots: list[OfferedSlot],
        *,
        complete: bool = True,
        intended: bool = False,
    ) -> None:
        """Store options in the exact 1-based order presented to the user."""
        normalized = [
            OfferedSlot(
                option=idx,
                slot_id=s.slot_id,
                provider_name=s.provider_name,
                service_name=s.service_name,
                starts_at=s.starts_at,
                ends_at=s.ends_at,
                local_date=s.local_date,
                local_time=s.local_time,
                provider_id=s.provider_id,
                business_local_date=s.business_local_date,
                snapshot_revision=s.snapshot_revision,
                timezone_name=s.timezone_name,
            )
            for idx, s in enumerate(slots[:5], start=1)
        ]
        if intended:
            self.intended_spoken_slots = list(normalized)
        self.presented_slots = normalized
        if not complete:
            self.partially_presented_slots = list(normalized)
        else:
            self.partially_presented_slots = []
        self.slot_presentation_complete = complete
        self.last_offered_slot_id = self.presented_slots[0].slot_id if len(self.presented_slots) == 1 else None

    def resolve_slot_selection(
        self,
        text: str,
        *,
        allow_recent_fallback: bool = True,
    ) -> SlotResolutionResult:
        """Deterministically resolve user selection against the authoritative presented snapshot.

        Handles provider, service, time, combinations, ordinals, clarification affirmatives,
        and demonstratives. Never defaults to the first raw slot when resolution fails.
        """
        norm = re.sub(r"\s+", " ", (text or "").strip().lower())
        if not norm:
            return SlotResolutionResult(status="none", source="none")
        pool = list(self.presented_slots if self.presented_slots else self.recent_slots)
        if not pool:
            return SlotResolutionResult(status="none", source="none")

        # M7.4.3.6: Verify snapshot compatibility with active explicit constraints.
        compat, _compat_reason = self.is_snapshot_compatible()
        if not compat:
            return SlotResolutionResult(status="none", source="snapshot_incompatible")

        # When clarifying a narrowed subset of candidates, search within those first.
        candidate_pool = pool
        if self.clarification_candidate_slot_ids:
            narrowed = [s for s in pool if s.slot_id in set(self.clarification_candidate_slot_ids)]
            if narrowed:
                candidate_pool = narrowed

        # 1. Explicit ordinal reference ("first", "second doctor", "third one", "last one", "later one").
        from app.tools.schemas import parse_ordinal_reference

        ord_idx = parse_ordinal_reference(norm)
        # Do not interpret phone-like digit sequences as slot ordinals.
        if re.fullmatch(r"[\d\s\-+()]{4,}", norm):
            return SlotResolutionResult(status="none", source="phone_digits_ignored")
        if ord_idx is not None:
            if ord_idx == -1 and self.presented_slots and not self.slot_presentation_complete:
                return SlotResolutionResult(status="interrupted_partial", source="ordinal")
            # For "later one", resolve chronologically latest within pool when presented is complete.
            if ord_idx == -1 and re.search(r"\b(?:later|latest)\b", norm):
                target = max(candidate_pool, key=lambda s: s.starts_at)
                return SlotResolutionResult(status="resolved", slot=target, candidates=(target,), source="ordinal")
            resolved = self.resolve_slot_option(ord_idx)
            if resolved is not None:
                return SlotResolutionResult(status="resolved", slot=resolved, candidates=(resolved,), source="ordinal")
            return SlotResolutionResult(status="not_found", source="ordinal")

        # 2. Match provider, time, and service independently against candidate_pool.
        def _intersect_matches(active_pool: list[OfferedSlot]) -> SlotResolutionResult | None:
            t_matches = _match_slots_by_time(norm, active_pool)
            p_matches = _match_slots_by_provider(norm, active_pool)
            s_matches = _match_slots_by_service(norm, active_pool)

            has_t = bool(t_matches)
            has_p = bool(p_matches)
            has_s = bool(s_matches)
            if not (has_t or has_p or has_s):
                return None

            # Combine all matched dimensions via slot_id intersection.
            sets: list[set[str]] = []
            parts: list[str] = []
            if has_p:
                sets.append({s.slot_id for s in p_matches})
                parts.append("provider")
            if has_s:
                sets.append({s.slot_id for s in s_matches})
                parts.append("service")
            if has_t:
                sets.append({s.slot_id for s in t_matches})
                parts.append("time")
            common_ids = set.intersection(*sets)
            common = [s for s in active_pool if s.slot_id in common_ids]
            source = "_".join(parts)

            if len(common) == 1:
                return SlotResolutionResult(
                    status="resolved",
                    slot=common[0],
                    candidates=(common[0],),
                    source=source,
                )
            if len(common) > 1:
                return SlotResolutionResult(
                    status="ambiguous",
                    candidates=tuple(common),
                    source=source,
                )
            # Multiple dimensions were mentioned but their intersection is empty (conflict).
            if len(sets) > 1:
                return SlotResolutionResult(status="not_found", source=source)
            return None

        res = _intersect_matches(candidate_pool)
        if res is not None:
            return res

        # If narrowed clarification pool didn't match, try full presented pool (user may switch doctor/time).
        if candidate_pool is not pool:
            res = _intersect_matches(pool)
            if res is not None:
                return res

        # Explicit time fallback against recent_slots if presentation was interrupted.
        if (
            allow_recent_fallback
            and self.presented_slots
            and len(self.recent_slots) > len(self.presented_slots)
        ):
            t_recent = _match_slots_by_time(norm, self.recent_slots)
            if t_recent:
                p_narrow = _match_slots_by_provider(norm, t_recent) or t_recent
                if len(p_narrow) == 1:
                    return SlotResolutionResult(
                        status="resolved",
                        slot=p_narrow[0],
                        candidates=(p_narrow[0],),
                        source="time_recent_fallback",
                    )
                return SlotResolutionResult(
                    status="ambiguous",
                    candidates=tuple(p_narrow),
                    source="time_recent_fallback",
                )

        # 3. "the previous one" refers to selected or single clarification candidate.
        if re.search(r"\b(?:previous one|earlier one|one you (?:mentioned|said|offered))\b", norm):
            if self.selected_slot_id:
                found = next((s for s in pool if s.slot_id == self.selected_slot_id), None)
                if found is not None:
                    return SlotResolutionResult(status="resolved", slot=found, candidates=(found,), source="selected_slot")
            single = self.get_single_candidate_slot()
            if single is not None:
                return SlotResolutionResult(status="resolved", slot=single, candidates=(single,), source="clarification_candidate")

        # 4. Demonstrative single-offer reference ("book it", "that one", "this one", "yes, that slot").
        if re.search(
            r"\b(?:book it|book that|book this|that one|this one|that slot|this slot|"
            r"prefer this(?: one)?|prefer that(?: one)?|go with (?:it|this|that)(?: one)?|"
            r"take (?:it|this|that)(?: one)?|that works|yes[, ]+(?:that|this))\b",
            norm,
        ):
            if self.selected_slot_id:
                found = next((s for s in pool if s.slot_id == self.selected_slot_id), None)
                if found is not None:
                    return SlotResolutionResult(status="resolved", slot=found, candidates=(found,), source="selected_slot")
            single = self.get_single_candidate_slot()
            if single is not None:
                return SlotResolutionResult(status="resolved", slot=single, candidates=(single,), source="demonstrative")

        # 5. Bare affirmative following an unambiguous clarification candidate.
        if (
            self.workflow_state == "awaiting_slot_clarification"
            or self.clarification_candidate_slot_id is not None
            or len(self.clarification_candidate_slot_ids) == 1
        ) and re.fullmatch(r"(?:yes|yeah|yep|yup|sure|okay|ok|correct|right|please|that's right)[.!?\s]*", norm):
            single = self.get_single_candidate_slot()
            if single is not None:
                return SlotResolutionResult(
                    status="resolved",
                    slot=single,
                    candidates=(single,),
                    source="clarification_affirmative",
                )

        return SlotResolutionResult(status="none", source="none")

    def resolve_contextual_slot(self, text: str) -> OfferedSlot | None:
        """Resolve contextual references against presented slots.

        Returns ``None`` when no slot or multiple ambiguous candidates match.
        """
        res = self.resolve_slot_selection(text)
        return res.slot if res.status == "resolved" else None

    def record_presented_slots_from_speech(
        self,
        spoken_text: str,
        *,
        complete: bool = True,
        authoritative: bool = False,
    ) -> list[OfferedSlot]:
        """Infer the exact spoken order of recently fetched slots from assistant text.

        Ordinary LLM acknowledgements/clarifications (``authoritative=False``) must NEVER
        overwrite an already-populated authoritative ``presented_slots`` list.
        """
        if not self.recent_slots or not spoken_text or not spoken_text.strip():
            return self.presented_slots
        if not authoritative and self.presented_slots:
            return self.presented_slots
        text_norm = re.sub(r"\s+", " ", spoken_text.lower())
        text_compact = text_norm.replace(".", "")

        matches: list[tuple[int, OfferedSlot]] = []
        for slot in self.recent_slots:
            pos = _find_slot_position(text_norm, text_compact, slot)
            if pos is not None:
                matches.append((pos, slot))

        if not matches:
            return self.presented_slots

        matches.sort(key=lambda item: item[0])
        ordered = [slot for _, slot in matches]
        self.set_presented_slots(ordered, complete=complete, intended=authoritative)
        return self.presented_slots

    def resolve_slot_option(self, option: int) -> OfferedSlot | None:
        """Resolve a 1-based ordinal (or -1 for last) against presented order first."""
        pool = self.presented_slots if self.presented_slots else self.recent_slots
        if not pool:
            return None
        if option == -1:
            if self.presented_slots and not self.slot_presentation_complete:
                return None
            return pool[-1]
        if 1 <= option <= len(pool):
            return pool[option - 1]
        # Never fall back to raw tool order when presented_slots is active.
        return None

    def set_recent_properties(self, properties: list[OfferedProperty]) -> None:
        self.recent_properties = properties[:5]
        self.presented_properties = []
        self.property_presentation_complete = False

    def set_presented_properties(
        self, properties: list[OfferedProperty], *, complete: bool = True
    ) -> None:
        """Store properties in the exact 1-based order presented to the user."""
        self.presented_properties = [
            OfferedProperty(
                option=idx,
                property_id=p.property_id,
                listing_reference=p.listing_reference,
                title=p.title,
                city=p.city,
                location=p.location,
                bedrooms=p.bedrooms,
                price_inr=p.price_inr,
                availability_status=p.availability_status,
            )
            for idx, p in enumerate(properties[:5], start=1)
        ]
        self.property_presentation_complete = complete

    def record_presented_properties_from_speech(
        self, spoken_text: str, *, complete: bool = True
    ) -> list[OfferedProperty]:
        """Infer the exact spoken order of recently fetched properties from assistant text."""
        if not self.recent_properties or not spoken_text or not spoken_text.strip():
            return self.presented_properties
        text_norm = re.sub(r"\s+", " ", spoken_text.lower())

        matches: list[tuple[int, OfferedProperty]] = []
        for prop in self.recent_properties:
            pos = _find_property_position(text_norm, prop)
            if pos is not None:
                matches.append((pos, prop))

        if not matches:
            return self.presented_properties

        matches.sort(key=lambda item: item[0])
        ordered = [prop for _, prop in matches]
        self.set_presented_properties(ordered, complete=complete)
        return self.presented_properties

    def resolve_property_option(self, option: int) -> OfferedProperty | None:
        pool = self.presented_properties if self.presented_properties else self.recent_properties
        if not pool:
            return None
        if option == -1:
            if self.presented_properties and not self.property_presentation_complete:
                return None
            return pool[-1]
        if 1 <= option <= len(pool):
            return pool[option - 1]
        return None

    def active_confirmation(self, now: float | None = None) -> PendingBookingConfirmation | None:
        pending = self.pending_booking
        if pending is None:
            return None
        if pending.state in ("awaiting_confirmation", "confirmed") and pending.is_expired(now):
            pending.state = "expired"
            return None
        if pending.state not in ("awaiting_confirmation", "confirmed", "executing"):
            return None
        return pending

    def create_pending_confirmation(
        self,
        *,
        originating_turn_id: int,
        slot: OfferedSlot,
        service_name: str,
        customer_name: str,
        customer_phone: str | None = None,
        timezone_name: str = "Asia/Kolkata",
    ) -> PendingBookingConfirmation:
        """Replace any prior pending confirmation (and conflicting cancellation) with a fresh server-owned intent."""
        # A new booking proposal invalidates any unresolved cancellation approval.
        self.invalidate_pending_cancellation("declined")
        now = time.monotonic()
        self.proposal_revision_counter += 1
        fingerprint = compute_request_fingerprint(
            organization_id=self.organization_id,
            agent_id=self.agent_id,
            slot_id=slot.slot_id,
            service_name=service_name,
            customer_name=customer_name,
        )
        confirmation = PendingBookingConfirmation(
            confirmation_id=f"cfm_{secrets.token_urlsafe(12)}",
            session_id=self.session_id,
            user_id=self.user_id,
            organization_id=self.organization_id,
            agent_id=self.agent_id,
            originating_turn_id=originating_turn_id,
            selected_slot_id=slot.slot_id,
            provider_name=slot.provider_name,
            service_name=service_name,
            customer_name=customer_name.strip(),
            customer_phone=customer_phone.strip() if customer_phone else None,
            local_date=slot.local_date,
            local_time=slot.local_time,
            starts_at_iso=slot.starts_at.isoformat(),
            idempotency_key=f"bk_{uuid.uuid4().hex}",
            request_fingerprint=fingerprint,
            created_at=now,
            expires_at=now + self.confirmation_ttl_seconds,
            proposal_revision=self.proposal_revision_counter,
            timezone_name=timezone_name,
            summary_delivered=False,
            summary_playback_state="not_started",
            state="awaiting_confirmation",
        )
        self.pending_booking = confirmation
        self.pending_booking_early_speech_at = None
        self.pending_approval_revision = confirmation.proposal_revision
        self.select_slot(slot, service_name=service_name, timezone_name=timezone_name)
        confirmation.patient_identity_source = self.patient_name_source
        confirmation.patient_identity_verified = self.patient_name_verified
        self.patient_name = customer_name.strip()
        self.transition_workflow("awaiting_booking_approval", reason="booking_proposal_created")
        return confirmation

    def record_committed_booking(self, booking: dict[str, Any]) -> None:
        """Store a session-scoped reference to a committed appointment for eligible cancellation."""
        record = dict(booking)
        if record.get("status") in (None, "booked"):
            record["status"] = "confirmed"
        self.last_committed_booking = record
        appt_id = record.get("appointment_id")
        ref = record.get("booking_reference")
        for idx, existing in enumerate(self.committed_bookings):
            if (appt_id and existing.get("appointment_id") == appt_id) or (
                ref and existing.get("booking_reference") == ref
            ):
                self.committed_bookings[idx] = record
                return
        self.committed_bookings.append(record)

    def active_committed_bookings(self) -> list[dict[str, Any]]:
        """Return confirmed (non-cancelled) bookings created within this session."""
        return [
            b for b in self.committed_bookings if b.get("status", "confirmed") == "confirmed"
        ]

    def resolve_committed_booking_target(
        self,
        *,
        booking_reference: str | None = None,
    ) -> tuple[dict[str, Any] | None, str | None]:
        """Resolve a cancellation target STRICTLY within this session's confirmed bookings."""
        active = self.active_committed_bookings()
        if booking_reference and booking_reference.strip():
            target_ref = booking_reference.strip().upper()
            for b in self.committed_bookings:
                if str(b.get("booking_reference") or "").strip().upper() == target_ref:
                    if b.get("status") == "cancelled":
                        return b, "already_cancelled"
                    return b, None
            return None, "not_in_session"
        if not active:
            if any(b.get("status") == "cancelled" for b in self.committed_bookings):
                return self.committed_bookings[-1], "already_cancelled"
            return None, "no_committed_booking"
        if len(active) == 1:
            return active[0], None
        return None, "ambiguous_target"

    def mark_committed_booking_cancelled(self, booking_reference: str) -> None:
        target_ref = (booking_reference or "").strip().upper()
        cancelled_snapshot: dict[str, Any] | None = None
        for b in self.committed_bookings:
            if str(b.get("booking_reference") or "").strip().upper() == target_ref:
                b["status"] = "cancelled"
                cancelled_snapshot = dict(b)
        if (
            self.last_committed_booking is not None
            and str(self.last_committed_booking.get("booking_reference") or "").strip().upper()
            == target_ref
        ):
            self.last_committed_booking["status"] = "cancelled"
            if cancelled_snapshot is None:
                cancelled_snapshot = dict(self.last_committed_booking)
        if cancelled_snapshot is not None:
            # Keep bounded session-local memory of the most recently cancelled slot
            # strictly separate from active bookings (M7.4.3.4).
            self.last_cancelled_booking = {
                "slot_id": cancelled_snapshot.get("slot_id"),
                "provider_name": cancelled_snapshot.get("provider_name"),
                "service_name": cancelled_snapshot.get("service_name"),
                "local_date": cancelled_snapshot.get("local_date") or cancelled_snapshot.get("date"),
                "local_time": cancelled_snapshot.get("local_time"),
                "starts_at_iso": cancelled_snapshot.get("starts_at_iso"),
                "timezone_name": cancelled_snapshot.get("timezone_name"),
                "booking_reference": cancelled_snapshot.get("booking_reference"),
                "status": "cancelled",
            }
            # A cancelled booking must never remain represented as an active committed booking.
            self.last_committed_booking = None
            self.transition_workflow("cancelled", reason="cancellation_committed")

    def active_cancellation(self, now: float | None = None) -> PendingCancellationConfirmation | None:
        pending = self.pending_cancellation
        if pending is None:
            return None
        if pending.state == "awaiting_confirmation" and pending.is_expired(now):
            pending.state = "expired"
            return None
        if pending.state not in ("awaiting_confirmation", "executing"):
            return None
        return pending

    def create_pending_cancellation(
        self,
        *,
        originating_turn_id: int,
        appointment_id: str,
        booking_reference: str,
        slot_id: str,
        provider_name: str,
        service_name: str,
        customer_name: str,
        local_date: str,
        local_time: str,
        starts_at_iso: str,
        timezone_name: str = "Asia/Kolkata",
        reason: str | None = None,
    ) -> PendingCancellationConfirmation:
        """Create a capability-bound cancellation proposal, invalidating any pending booking."""
        if self.pending_booking is not None and self.pending_booking.state != "executing":
            self.invalidate_pending("declined")
        now = time.monotonic()
        self.cancellation_proposal_revision_counter += 1
        proposal = PendingCancellationConfirmation(
            confirmation_id=f"cxl_{secrets.token_urlsafe(12)}",
            session_id=self.session_id,
            user_id=self.user_id,
            organization_id=self.organization_id,
            agent_id=self.agent_id,
            originating_turn_id=originating_turn_id,
            appointment_id=appointment_id,
            booking_reference=booking_reference,
            slot_id=slot_id,
            provider_name=provider_name,
            service_name=service_name,
            customer_name=customer_name.strip(),
            local_date=local_date,
            local_time=local_time,
            starts_at_iso=starts_at_iso,
            timezone_name=timezone_name,
            reason=reason.strip() if reason else None,
            idempotency_key=f"cx_{uuid.uuid4().hex}",
            created_at=now,
            expires_at=now + self.confirmation_ttl_seconds,
            proposal_revision=self.cancellation_proposal_revision_counter,
            summary_delivered=False,
            summary_playback_state="not_started",
            state="awaiting_confirmation",
        )
        self.pending_cancellation = proposal
        self.pending_cancellation_early_speech_at = None
        self.pending_approval_revision = proposal.proposal_revision
        self.transition_workflow("awaiting_cancellation_approval", reason="cancellation_proposal_created")
        return proposal

    def invalidate_pending_cancellation(
        self, new_state: CancellationState = "declined"
    ) -> PendingCancellationConfirmation | None:
        pending = self.pending_cancellation
        if pending is None:
            return None
        if pending.state in ("awaiting_confirmation", "cancellation_requested"):
            pending.state = new_state
            pending.summary_delivered = False
            pending.summary_generation_id = None
            pending.summary_tx_completed_at = None
            pending.summary_playback_completed_at = None
            if new_state in ("declined", "expired", "failed"):
                pending.summary_playback_state = "interrupted"
        self.pending_cancellation_early_speech_at = None
        return pending

    def invalidate_pending(self, new_state: ConfirmationState = "declined") -> PendingBookingConfirmation | None:
        pending = self.pending_booking
        if pending is None:
            return None
        if pending.state in ("awaiting_confirmation", "confirmed", "collecting_details"):
            pending.state = new_state
            pending.summary_delivered = False
            pending.summary_generation_id = None
            pending.summary_tx_completed_at = None
            pending.summary_playback_completed_at = None
            if new_state in ("declined", "expired", "failed"):
                pending.summary_playback_state = "interrupted"
                if self.awaiting_field == "confirmation":
                    self.awaiting_field = None
        self.pending_booking_early_speech_at = None
        self.confirmation_pending_speech_segment = False
        return pending

    def invalidate_for_correction(
        self,
        *,
        clear_patient: bool = False,
    ) -> PendingBookingConfirmation | None:
        """Immediately invalidate any active confirmation while preserving compatible slot selection."""
        invalidated = self.invalidate_pending("declined")
        if clear_patient:
            self.clear_patient_identity()
            self.patient_unresolved = True
        return invalidated

    def has_unresolved_subsequent_speech(self) -> bool:
        """Return True if a subsequent VAD speech segment has not yet yielded its final transcript."""
        if self.confirmation_pending_speech_segment:
            return True
        if self.last_vad_start_at is not None and self.last_final_transcript_at is not None:
            return self.last_vad_start_at > self.last_final_transcript_at
        return False

    def clear(self) -> None:
        """Release all session-local references and pending confirmation state."""
        self.recent_slots.clear()
        self.recent_properties.clear()
        self.intended_spoken_slots.clear()
        self.presented_slots.clear()
        self.partially_presented_slots.clear()
        self.presented_properties.clear()
        self.last_offered_slot_id = None
        self.clarification_candidate_slot_id = None
        self.clarification_reason = None
        self.clarification_attempts = 0
        self.slot_presentation_complete = True
        self.property_presentation_complete = True
        self.active_workflow = "none"
        self.workflow_state = "idle"
        self.selected_slot_id = None
        self.selected_provider_id = None
        self.selected_service_name = None
        self.selected_provider_name = None
        self.selected_start_at = None
        self.selected_end_at = None
        self.selected_timezone = None
        self.requested_date = None
        self.requested_date_source = "none"
        self.requested_date_text = None
        self.requested_period = "any"
        self.requested_service = None
        self.preferred_provider = None
        self.preferred_time = None
        self.requested_time_text = None
        self.availability_snapshot_revision = 0
        self.snapshot_requested_date = None
        self.snapshot_search_days = 1
        self.snapshot_timezone = None
        self.snapshot_service = None
        self.snapshot_provider = None
        self.snapshot_period = "any"
        self.snapshot_searched_at = None
        self.snapshot_organization_id = None
        self.snapshot_agent_id = None
        self.active_tool_policy = None
        self.active_allowed_tools = None
        self.clarification_candidate_slot_ids.clear()
        self.last_clarification_subject = None
        self.pending_availability_offer = None
        self.service_clarification_accepted = False
        self.awaiting_field = None
        self.caller_name = None
        self.caller_name_source = "unknown"
        self.patient_name = None
        self.patient_name_source = "unknown"
        self.patient_name_verified = False
        self.patient_candidate = None
        self.beneficiary = "unknown"
        self.beneficiary_candidate = "unknown"
        self.patient_relationship = None
        self.patient_unresolved = False
        self.caller_mentioned_symptom = False
        self.validated_phone = None
        self.phone_digit_buffer = ""
        self.pending_approval_revision = None
        self.last_transition = None
        self.last_knowledge_subject = None
        self.workflow_resolution_source = None
        self.name_clarification_attempts = 0
        self.last_question_type = None
        self.last_assistant_question = None
        self.pending_booking = None
        self.pending_booking_early_speech_at = None
        self.pending_cancellation = None
        self.pending_cancellation_early_speech_at = None
        self.confirmation_pending_speech_segment = False
        self.last_vad_start_at = None
        self.last_final_transcript_at = None
        self.last_committed_booking = None
        self.last_cancelled_booking = None
        self.committed_bookings.clear()


def _find_slot_position(text_norm: str, text_compact: str, slot: OfferedSlot) -> int | None:
    """Locate earliest spoken mention of ``slot`` by time (optionally paired with provider)."""
    t_lower = slot.local_time.lower().strip()
    t_compact = t_lower.replace(".", "")
    candidates = [t_lower, t_compact]
    # Also match "2 pm" when local_time is "2:00 PM".
    if t_lower.endswith(":00 am") or t_lower.endswith(":00 pm"):
        short_t = t_lower.replace(":00 ", " ")
        candidates.append(short_t)
        candidates.append(short_t.replace(" ", ""))
    candidates.append(t_lower.replace(" ", ""))

    provider_tokens = [
        tok
        for tok in re.split(r"[\s.]+", slot.provider_name.lower().strip())
        if len(tok) >= 3 and tok not in ("dr", "mr", "ms", "mrs")
    ]
    time_positions: list[int] = []
    for cand in dict.fromkeys(candidates):
        pattern = rf"(?<!\d){re.escape(cand)}(?!\d)"
        for m in re.finditer(pattern, text_compact if "." not in cand else text_norm):
            time_positions.append(m.start())
    if not time_positions:
        return None
    if provider_tokens:
        # Prefer a time occurrence near the slot's provider name when multiple slots share a time.
        for pos in sorted(set(time_positions)):
            window = text_norm[max(0, pos - 30) : pos + 60]
            if any(tok in window for tok in provider_tokens):
                return pos
    return min(time_positions)


def _find_property_position(text_norm: str, prop: OfferedProperty) -> int | None:
    """Locate earliest spoken mention of ``prop`` by listing reference, title, or location."""
    for needle in (
        prop.listing_reference.lower().strip(),
        prop.title.lower().strip(),
        prop.location.lower().strip(),
    ):
        if needle and len(needle) >= 3:
            idx = text_norm.find(needle)
            if idx >= 0:
                return idx
    return None


_SPOKEN_HOUR_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
}
_SPOKEN_MINUTE_WORDS = {
    "o'clock": 0,
    "oclock": 0,
    "fifteen": 15,
    "thirty": 30,
    "half": 30,
    "forty five": 45,
    "forty-five": 45,
    "fortyfive": 45,
}


def _match_slots_by_provider(norm: str, pool: list[OfferedSlot]) -> list[OfferedSlot]:
    matched: list[OfferedSlot] = []
    for slot in pool:
        tokens = [
            tok
            for tok in re.split(r"[\s.]+", slot.provider_name.lower().strip())
            if len(tok) >= 3 and tok not in ("dr", "mr", "ms", "mrs", "doctor")
        ]
        if tokens and any(re.search(rf"\b{re.escape(tok)}\b", norm) for tok in tokens):
            matched.append(slot)
    return matched


def _match_slots_by_service(norm: str, pool: list[OfferedSlot]) -> list[OfferedSlot]:
    """Match slots whose canonical service name is referenced in ``norm``."""
    from app.tools.schemas import normalize_service_name

    # Only match when a recognizable service keyword actually appears in norm.
    if not re.search(
        r"\b(?:general|consultation|checkup|cleaning|scaling|root\s+canal|rct)\b",
        norm,
    ):
        return []
    requested = normalize_service_name(norm)
    if not requested:
        return []
    return [s for s in pool if s.service_name.strip().lower() == requested.strip().lower()]


def _extract_time_hm(norm: str) -> tuple[int, int] | None:
    """Extract (hour_12, minute) from numeric or spoken English time phrases."""
    m = re.search(r"\b(\d{1,2}):(\d{2})(?:\s*(?:am|pm|a\.m\.|p\.m\.))?\b", norm)
    if m:
        h = int(m.group(1))
        mn = int(m.group(2))
        if 1 <= h <= 23 and 0 <= mn < 60:
            return (h % 12 or 12, mn)
    m_hr = re.search(r"\b(\d{1,2})\s*(am|pm|a\.m\.|p\.m\.|o'?clock)(?![a-z])", norm)
    if m_hr:
        h = int(m_hr.group(1))
        if 1 <= h <= 12:
            return (h, 0)
    # Spoken word times like "four thirty", "ten fifteen", "two o'clock", "eleven in the morning".
    for h_word, h_val in _SPOKEN_HOUR_WORDS.items():
        if re.search(rf"\b{h_word}\s+(?:thirty|30)\b", norm):
            return (h_val, 30)
        if re.search(rf"\b{h_word}\s+(?:fifteen|15)\b", norm):
            return (h_val, 15)
        if re.search(rf"\b{h_word}\s+(?:forty[\s-]?five|45)\b", norm):
            return (h_val, 45)
        if re.search(rf"\b{h_word}\s+(?:o'?clock|am|pm|a\.m\.|p\.m\.|in the morning|in the afternoon|in the evening)\b", norm):
            return (h_val, 0)
    # Bare spoken hour word ("eleven", "ten", "two") when clearly answering a slot time prompt.
    stripped = re.sub(r"[.,!?;:]+", "", norm).strip()
    if stripped in _SPOKEN_HOUR_WORDS:
        return (_SPOKEN_HOUR_WORDS[stripped], 0)
    m_at = re.search(r"\bat\s+(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\b", norm)
    if m_at:
        return (_SPOKEN_HOUR_WORDS[m_at.group(1)], 0)
    return None


def _match_slots_by_time(norm: str, pool: list[OfferedSlot]) -> list[OfferedSlot]:
    parsed = _extract_time_hm(norm)
    if parsed is None:
        return []
    target_h12, target_min = parsed
    want_am = bool(re.search(r"\b(?:am|a\.m\.|morning)(?![a-z])", norm))
    want_pm = bool(re.search(r"\b(?:pm|p\.m\.|afternoon|evening)(?![a-z])", norm))
    matched: list[OfferedSlot] = []
    for slot in pool:
        s_time = slot.local_time.lower().strip()
        s_parsed = _extract_time_hm(s_time)
        if s_parsed != (target_h12, target_min):
            continue
        if want_am and "am" not in s_time:
            continue
        if want_pm and "pm" not in s_time:
            continue
        matched.append(slot)
    return matched


_INTRO_NAME_RE = re.compile(
    r"^(?:(?:hi|hello|hey|actually|sorry|no|oh)[,.\s]+)*"
    r"(?:my name is|my full name is|i go by|you can call me|call me|this is|i'm|i am)"
    r"\s+([a-z][a-z'\-]*(?:\s+[a-z][a-z'\-]*){0,2})[.!?,\s]*$",
    re.IGNORECASE,
)

_NON_NAME_WORDS = frozenset(
    {
        "good",
        "fine",
        "great",
        "well",
        "okay",
        "ok",
        "sorry",
        "ready",
        "done",
        "here",
        "calling",
        "looking",
        "experiencing",
        "having",
        "facing",
        "interested",
        "from",
        "living",
        "based",
        "not",
        "very",
        "sure",
        "free",
        "busy",
        "pain",
        "tooth",
        "teeth",
        "dentist",
        "clinic",
    }
)


_INTRO_PREFIX_RE = re.compile(
    r"^(?:(?:hi|hello|hey|good morning|good afternoon|good evening|namaste|actually|sorry|no|oh|well|ok|okay|thanks|thank you)"
    r"(?:\s+there)?(?:\s+[a-z][a-z'\-]*)?[,.\s]+)+",
    re.IGNORECASE,
)


def extract_caller_intro_name(text: str) -> str | None:
    """Extract a caller's self-introduced name generically (zero hardcoded names)."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if not cleaned or cleaned.endswith("?"):
        return None
    m = _INTRO_NAME_RE.match(cleaned)
    if not m:
        # Handle compound greeting + optional agent name + intro (e.g. "Hello Sarah, my name is Tufail Ahmed.").
        m_sub = re.search(
            r"\b(?:my name is|i go by|you can call me|call me|this is|myself|my full name is)\s+"
            r"([a-z][a-z'\-]*(?:\s+[a-z][a-z'\-]*){0,2})(?=\s*(?:[,.;!?]|$|\band\b|\bfrom\b|\bi\s+need\b|\bi'm\b|\bdo\s+you\b|\bhow\b|\bwhat\b))",
            cleaned,
            re.IGNORECASE,
        )
        m = m_sub
    if not m:
        return None
    candidate = m.group(1).strip(" .,!?")
    parts = [p for p in candidate.split() if p]
    if not parts or len(parts) > 3:
        return None
    if any(p.lower() in _NON_NAME_WORDS for p in parts):
        return None
    return " ".join(p[:1].upper() + p[1:] for p in parts)


_PHONETIC_LETTER_RE = re.compile(r"\b([a-z])\s+as\s+in\s+[a-z]+\b", re.IGNORECASE)
_SPELLED_LETTERS_RE = re.compile(
    r"^(?:(?:it(?:'s|\s+is)\s+spelled|spelled|spell\s+it|that(?:'s|\s+is)|no|yes)[,.\s]+)*"
    r"([a-z](?:[\s,\-]+[a-z]){1,14})[.!?,\s]*$",
    re.IGNORECASE,
)


def extract_spelled_name(text: str) -> str | None:
    """Reassemble explicitly spelled-out names ('T U F A I L' or 'T as in Tiger')."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if not cleaned:
        return None
    phonetic = _PHONETIC_LETTER_RE.findall(cleaned)
    if len(phonetic) >= 2:
        joined = "".join(ch.lower() for ch in phonetic)
        return joined.capitalize()
    m = _SPELLED_LETTERS_RE.match(cleaned)
    if m:
        letters = re.findall(r"[a-zA-Z]", m.group(1))
        if 2 <= len(letters) <= 15:
            return "".join(ch.lower() for ch in letters).capitalize()
    return None


_NAME_CORRECTION_RE = re.compile(
    r"\b(?:"
    r"that(?:'s|\s+is)\s+(?:incorrect|wrong|not\s+(?:my\s+)?name)|"
    r"wrong\s+name|"
    r"spelled\s+(?:it\s+)?wrong|spelt\s+(?:it\s+)?wrong|"
    r"change\s+(?:the\s+|my\s+)?name\s+to|"
    r"put\s+it\s+(?:as|under)|"
    r"let\s+me\s+spell\s+it|"
    r"actually[,.\s]+it(?:'s|\s+is)"
    r")\b",
    re.IGNORECASE,
)


def is_name_correction_or_rejection(text: str) -> bool:
    """Return True when the caller rejects or corrects a previously captured name."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    return bool(cleaned and _NAME_CORRECTION_RE.search(cleaned))


_BENEFICIARY_RELATIONS = (
    r"friend|brother|sister|wife|husband|mother|mom|father|dad|son|daughter|"
    r"kid|child|colleague|partner|relative|cousin|uncle|aunt|parent|grandmother|grandfather"
)

_NON_PATIENT_NAME_WORDS = _NON_NAME_WORDS | frozenset(
    {
        "me",
        "myself",
        "my",
        "his",
        "her",
        "their",
        "our",
        "your",
        "the",
        "us",
        "him",
        "them",
        "you",
        "someone",
        "else",
        "another",
        "person",
        "patient",
        "appointment",
        "booking",
        "slot",
        "consultation",
        "cleaning",
        "general",
        "checkup",
        "today",
        "tomorrow",
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
        "morning",
        "afternoon",
        "evening",
        "now",
        "later",
        "that",
        "this",
        "it",
        "one",
        "two",
        "three",
        "four",
        "five",
        "ten",
        "eleven",
        "twelve",
        "am",
        "pm",
        "please",
        "confirm",
        "check",
        "question",
        "friend",
        "brother",
        "sister",
        "wife",
        "husband",
        "mother",
        "mom",
        "father",
        "dad",
        "son",
        "daughter",
        "kid",
        "child",
        "colleague",
        "partner",
        "relative",
        "cousin",
        "uncle",
        "aunt",
        "parent",
    }
)

_NEGATED_SELF_RE = re.compile(
    r"\b(?:not\s+for\s+me|not\s+for\s+myself|isn'?t\s+for\s+me|is\s+not\s+for\s+me|not\s+me)\b",
    re.IGNORECASE,
)

# Grammatical verbs/auxiliaries/function words that can immediately follow a relationship
# noun ("My friend is experiencing...", "My father was having...", "My friend will come...")
# and must NEVER be captured as a patient name by the relationship-clause extractor.
# NOTE: Applied ONLY in the ambiguous post-relationship slot (never as a global name blacklist
# for explicit introductions like "His name is ...").
_CLAUSE_AUX_OR_NON_NAME_WORDS = frozenset(
    {
        "is", "was", "were", "are", "am", "be", "been", "being",
        "has", "have", "had", "having",
        "will", "would", "shall", "should", "can", "could", "may", "might", "must",
        "do", "does", "did", "done",
        "got", "get", "gets", "getting",
        "need", "needs", "needed", "want", "wants", "wanted",
        "feel", "feels", "feeling", "face", "faces", "facing",
        "say", "says", "said", "tell", "tells", "told", "ask", "asks", "asked",
        "come", "comes", "coming", "go", "goes", "going", "stay", "stays", "staying",
        "experiencing", "expecting", "suffering", "complaining", "hurting", "aching", "paining",
        "bleeding", "swollen", "unable", "hurt", "hurts", "ache", "aches", "broke", "chipped",
        "also", "just", "only", "still", "already", "really", "very", "too", "maybe", "actually",
        "not", "no", "in", "at", "on", "to", "for", "with", "from", "of", "by", "about",
        "and", "or", "but", "so", "then", "because", "if", "when", "while", "who", "that", "which",
        "he", "she", "they", "we", "i", "it", "uh", "um", "like", "here", "there", "tomorrow", "today",
    }
)

_OTHER_BENEFICIARY_RELATION_RE = re.compile(
    rf"\b(?:one\s+of\s+my\s+(?:{_BENEFICIARY_RELATIONS})s?|my\s+(?:{_BENEFICIARY_RELATIONS}))\b",
    re.IGNORECASE,
)

# Explicit named patient after relationship noun:
#   "My friend Ashis is experiencing pain."
#   "My friend Mustaq Ahmed needs a consultation."
#   "It's for my friend Ashis."
# Captures 1-3 name tokens only when followed by a verb/predicate or end-of-clause,
# and rejects auxiliary/verb tokens in the first position.
_OTHER_BENEFICIARY_WITH_NAME_RE = re.compile(
    rf"\b(?:one\s+of\s+my\s+(?:{_BENEFICIARY_RELATIONS})s?|my\s+(?:{_BENEFICIARY_RELATIONS}))"
    r"\s+(?:(?:uh|um|like)\s+)?"
    r"([a-z][a-z'\-]{1,24}(?:\s+[a-z][a-z'\-]{1,24}){0,2})"
    r"(?:\s+(?:he|she|they))?\s+"
    r"(?:needs?|wants?|has|have|had|got|been\s+having|will\s+\w+|"
    r"(?:is|was|has\s+been)\s+(?:having|experiencing|expecting|feeling|facing|suffering|getting|complaining|in\s+pain|hurting|aching|paining|swollen|bleeding|unable\s+to)|"
    r"having|experiencing|expecting|feeling|facing|suffering|getting|complaining|"
    r"hurts?|aches?|paining|broke|chipped|bleeds?|unable\s+to|can'?t|cannot|couldn'?t|says?)\b",
    re.IGNORECASE,
)

_EXPLICIT_NAME_INTRO_RE = re.compile(
    r"\b(?:his|her|their|the\s+patient'?s?|my\s+(?:" + _BENEFICIARY_RELATIONS + r")'?s?)\s+name\s+is\s+"
    r"([a-z][a-z'\-]{1,24}(?:\s+[a-z][a-z'\-]{1,24}){0,2})\b",
    re.IGNORECASE,
)

_CALLING_FOR_OTHER_RE = re.compile(
    rf"\b(?:calling|asking|booking|checking|calling\s+in)\s+(?:for|on\s+behalf\s+of|regarding|about)\s+my\s+(?:{_BENEFICIARY_RELATIONS})(?:'s)?\b",
    re.IGNORECASE,
)

_FOR_NAMED_OTHER_RE = re.compile(
    r"\b(?:(?:book|confirm|make|put)\s+(?:it|that|this|a\s+book|a\s+slot|a\s+booking|an?\s+appointment|the\s+appointment)|"
    r"appointment(?:\s+is)?|it\s+is|it'?s|it)\s+"
    r"(?:for|under)\s+(?:my\s+(?:" + _BENEFICIARY_RELATIONS + r")\s+)?"
    r"([a-z][a-z'\-]{1,24}(?:\s+[a-z][a-z'\-]{1,24}){0,2})(?=\s*(?:[,.;!?]|$|\band\b|\btomorrow\b|\btoday\b|\bon\b|\bat\b|\bwith\b|\bplease\b|\bnot\b))",
    re.IGNORECASE,
)

_FOR_MY_REL_NAME_RE = re.compile(
    r"\bfor\s+my\s+(?:" + _BENEFICIARY_RELATIONS + r")\s+"
    r"([a-z][a-z'\-]{1,24}(?:\s+[a-z][a-z'\-]{1,24}){0,2})(?=\s*(?:[,.;!?]|$|\band\b|\btomorrow\b|\btoday\b|\bon\b|\bat\b|\bwith\b|\bplease\b|\bnot\b))",
    re.IGNORECASE,
)

_SELF_BENEFICIARY_RE = re.compile(
    r"\b(?:for\s+me|for\s+myself|it(?:'s|\s+is)\s+for\s+me|myself)\b",
    re.IGNORECASE,
)

_OTHER_BENEFICIARY_SIMPLE_RE = re.compile(
    rf"\b(?:someone\s+else|another\s+person|different\s+person|different\s+patient|"
    rf"(?:for|under)\s+(?:him|her|them)|for\s+my\s+(?:{_BENEFICIARY_RELATIONS}))\b",
    re.IGNORECASE,
)

_PATIENT_CORRECTION_RE = re.compile(
    rf"\b(?:"
    rf"not\s+for\s+me|not\s+for\s+myself|isn'?t\s+for\s+me|is\s+not\s+for\s+me|"
    rf"someone\s+else|another\s+person|different\s+person|different\s+patient|"
    rf"change\s+(?:the\s+)?patient(?:'s\s+name)?|change\s+(?:the\s+)?name|"
    rf"for\s+him|for\s+her|for\s+them|for\s+my\s+(?:{_BENEFICIARY_RELATIONS})|"
    rf"(?:book|confirm|make|put)\s+(?:it|that|this)\s+(?:for|under)\s+[a-z][a-z'\-]+"
    rf")\b",
    re.IGNORECASE,
)


_GENERIC_AFFIRMATIVE_RE = re.compile(
    r"^(?:yes|yeah|yep|yup|okay|ok|sure|alright|fine|right|correct|confirmed?|"
    r"go ahead|book it|confirm it|please|sounds good|that works|proceed|do it|"
    r"yes please|okay sure|sure go ahead|yes go ahead|yes book it|okay book it)"
    r"(?:\s+(?:please|thanks|thank you))?[.!?,;\s]*$",
    re.IGNORECASE,
)

_EXPLICIT_NAME_REPLY_PREFIX_RE = re.compile(
    r"^(?:(?:it(?:'s|\s+is)|that(?:'s|\s+is)|my\s+name(?:\s+is)?|name(?:\s+is)?|"
    r"full\s+name(?:\s+is)?|his\s+name(?:\s+is)?|her\s+name(?:\s+is)?|"
    r"their\s+name(?:\s+is)?|the\s+patient(?:'s)?\s+name(?:\s+is)?|"
    r"put\s+it\s+(?:under|as)|book\s+(?:it\s+)?(?:for|under)|use|under|for|"
    r"actually|no|sorry|change\s+(?:the\s+|my\s+)?name\s+to)[,.\s]+)+",
    re.IGNORECASE,
)


def is_generic_affirmative(text: str) -> bool:
    """Return True for generic affirmatives that must never be treated as a person's name."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if not cleaned:
        return False
    return bool(_GENERIC_AFFIRMATIVE_RE.fullmatch(cleaned))


def extract_explicit_name_reply(text: str) -> str | None:
    """Extract a caller/patient name strictly from an explicit name-capture turn.

    Rejects generic affirmatives, questions, filler/non-name words, and booking/time phrases.
    Never uses a global personal-name blacklist.
    """
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if not cleaned or cleaned.endswith("?"):
        return None
    if is_generic_affirmative(cleaned):
        return None
    # Reject explicit negative/decline replies while awaiting name.
    if re.fullmatch(r"(?:no|nope|nah|never\s*mind|cancel|skip|wait|hold\s+on)[.!?,\s]*", cleaned, re.IGNORECASE):
        return None
    # Strip optional intro phrase such as "It's ", "My name is ", "Put it under ".
    body = _EXPLICIT_NAME_REPLY_PREFIX_RE.sub("", cleaned).strip(" .,!?;:")
    if not body or is_generic_affirmative(body):
        return None
    parts = [p.strip(" .,!?;:") for p in body.split() if p.strip(" .,!?;:")]
    if not parts or len(parts) > 3:
        return None
    for p in parts:
        pl = p.lower()
        if not re.fullmatch(r"[a-z][a-z'\-]{1,24}", pl):
            return None
        if pl in _NON_PATIENT_NAME_WORDS or pl in _CLAUSE_AUX_OR_NON_NAME_WORDS:
            return None
    return " ".join(p[:1].upper() + p[1:] for p in parts)


def is_patient_or_beneficiary_correction(text: str) -> bool:
    """Return True when the utterance expresses a change to patient or beneficiary."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if not cleaned:
        return False
    return bool(_PATIENT_CORRECTION_RE.search(cleaned))


def _clean_patient_candidate(raw: str | None, *, strict_post_relation: bool = False) -> str | None:
    if not raw:
        return None
    parts = [p.strip(" .,!?;:") for p in raw.strip().split() if p.strip(" .,!?;:")]
    # Drop trailing filler/pronoun words if captured greedily.
    while parts and parts[-1].lower() in ("please", "today", "tomorrow", "he", "she", "they", "is", "was"):
        parts.pop()
    if not parts or len(parts) > 3:
        return None
    if strict_post_relation:
        if parts[0].lower() in _CLAUSE_AUX_OR_NON_NAME_WORDS:
            return None
        if any(p.lower() in _CLAUSE_AUX_OR_NON_NAME_WORDS for p in parts):
            return None
    if any(len(p) < 2 or p.lower() in _NON_PATIENT_NAME_WORDS for p in parts):
        return None
    return " ".join(p[:1].upper() + p[1:] for p in parts)


def detect_beneficiary_from_utterance(text: str) -> tuple[Literal["self", "other", "unknown"], str | None]:
    """Detect whether the caller says the appointment is for themselves or someone else.

    Separates relationship detection from explicit name detection so auxiliary verbs
    ('My friend is experiencing tooth pain.') NEVER become patient names.
    Handles negated self ('not for me') BEFORE self phrases.
    Never hardcodes specific personal names.
    """
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if not cleaned:
        return "unknown", None

    # 1. Explicit name introduction ("His name is Mustaq Ahmed.", "My friend's name is Priya Sharma.").
    m_intro = _EXPLICIT_NAME_INTRO_RE.search(cleaned)
    if m_intro:
        cand = _clean_patient_candidate(m_intro.group(1), strict_post_relation=False)
        if cand is not None:
            return "other", cand

    # 2. Explicit third-party statement WITH a valid name before the predicate
    #    ("My friend Ashis is experiencing pain.", "My friend Mustaq Ahmed needs a consultation.").
    m_named = _OTHER_BENEFICIARY_WITH_NAME_RE.search(cleaned)
    if m_named:
        cand = _clean_patient_candidate(m_named.group(1), strict_post_relation=True)
        if cand is not None:
            return "other", cand

    # 3. Negated self MUST take precedence over bare "for me" (e.g. "for X, not for me").
    if _NEGATED_SELF_RE.search(cleaned):
        for m in _FOR_NAMED_OTHER_RE.finditer(cleaned):
            cand = _clean_patient_candidate(m.group(1), strict_post_relation=True)
            if cand is not None:
                return "other", cand
        return "other", None

    # 4. Explicit "book it for <Name>" / "It's for my friend Ashis" / "for my friend Ashis Dutta".
    for m in _FOR_NAMED_OTHER_RE.finditer(cleaned):
        raw_tok = m.group(1).strip(" .,!?;:").lower()
        if raw_tok in ("me", "myself"):
            return "self", None
        cand = _clean_patient_candidate(m.group(1), strict_post_relation=True)
        if cand is not None:
            return "other", cand
    m_rel = _FOR_MY_REL_NAME_RE.search(cleaned)
    if m_rel:
        cand = _clean_patient_candidate(m_rel.group(1), strict_post_relation=True)
        if cand is not None:
            return "other", cand

    # 5. Relationship mention without an explicit name ("My friend is experiencing tooth pain.",
    #    "My friend will come tomorrow.", "One of my friends needs help.").
    if _OTHER_BENEFICIARY_RELATION_RE.search(cleaned):
        # Never guess a patient name; retain relationship only.
        return "other", None

    # 6. General third-party phrases ("someone else", "for him", "for her", "calling for my friend").
    if _OTHER_BENEFICIARY_SIMPLE_RE.search(cleaned) or _CALLING_FOR_OTHER_RE.search(cleaned):
        return "other", None

    # 7. Unnegated self phrase ("actually, it is for me").
    if _SELF_BENEFICIARY_RE.search(cleaned):
        return "self", None

    return "unknown", None
