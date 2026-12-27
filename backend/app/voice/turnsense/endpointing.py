"""Adaptive English endpointing heuristics for TurnSense.

Uses bounded, deterministic lexical rules with zero external LLM calls.
Maximum wait caps apply strictly to inactivity on an incomplete phrase —
never to total continuous speaking duration.
"""

import re
from typing import Literal

EndpointCategory = Literal[
    "complete_short_question",
    "short_answer",
    "complete_statement",
    "incomplete_phrase",
    "continuation_number_or_address",
    "hesitation",
    "default",
]

_STRIP_NON_WORDS_RE = re.compile(r"[^a-z0-9'\s]+")

_INCOMPLETE_EXACT_STEMS = frozenset(
    {
        "i want to know",
        "i would like to",
        "i would like to book",
        "can you tell me about",
        "can you explain",
        "could you explain",
        "tell me about",
        "the price of",
        "my phone number is",
        "the appointment should be on",
        "i was wondering if",
        "actually i wanted to ask",
        "actually i meant",
        "sorry i meant",
        "let me think",
        "hold on",
        "wait",
        "wait please",
    }
)

_INCOMPLETE_TRAILING_WORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "to",
        "of",
        "in",
        "on",
        "at",
        "for",
        "with",
        "about",
        "into",
        "from",
        "and",
        "or",
        "but",
        "because",
        "if",
        "that",
        "which",
        "is",
        "are",
        "was",
        "were",
        "would",
        "could",
        "should",
        "like",
        "meant",
        "explain",
        "know",
        "ask",
        "book",
    }
)

_HESITATION_TRAILING_WORDS = frozenset({"um", "uh", "er", "erm", "hmm", "hm"})

_SHORT_COMPLETE_ANSWERS = frozenset(
    {
        "yes",
        "no",
        "yeah",
        "yep",
        "nope",
        "sure",
        "okay",
        "ok",
        "tomorrow",
        "tomorrow morning",
        "tomorrow afternoon",
        "today",
        "this afternoon",
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
        "thank you",
        "thanks",
    }
)

_COMPLETE_QUESTION_STARTERS = (
    "how much",
    "what are",
    "what is",
    "what's",
    "when are",
    "when is",
    "where are",
    "where is",
    "do you",
    "can you",
    "could you",
    "is there",
    "are there",
    "how long",
)

_NUMBER_CONTINUATION_RE = re.compile(r"(?:\bphone number is|\bnumber is|\bcall me at|\baddress is)\s+[\d\s\-()+]*$", re.I)


def _normalize(text: str) -> str:
    return " ".join(_STRIP_NON_WORDS_RE.sub(" ", text.lower()).strip().split())


def is_likely_incomplete_utterance(text: str) -> bool:
    """Return True for high-confidence incomplete English speech fragments."""
    category, _ = classify_endpoint(text)
    return category in ("incomplete_phrase", "continuation_number_or_address", "hesitation")


def classify_endpoint(
    text: str,
    *,
    assistant_asked_question: bool = False,
) -> tuple[EndpointCategory, str]:
    """Classify the end-of-utterance state deterministically."""
    stripped = text.strip()
    if not stripped:
        return "default", "empty"

    # Explicit trailing ellipsis, comma, or dash strongly signals unfinished speech.
    if stripped.endswith(("...", "…", ",", "-", "—")):
        return "incomplete_phrase", "trailing_continuation_punct"

    normalized = _normalize(stripped)
    if not normalized:
        return "default", "empty"

    words = normalized.split()
    last_word = words[-1]

    if last_word in _HESITATION_TRAILING_WORDS:
        return "hesitation", "trailing_hesitation"

    # Numbers/phone/address dictation with trailing digits (e.g., "My phone number is 555 01").
    if _NUMBER_CONTINUATION_RE.search(stripped) and not stripped.endswith("."):
        return "continuation_number_or_address", "partial_number_or_address"

    if normalized in _INCOMPLETE_EXACT_STEMS:
        return "incomplete_phrase", "incomplete_exact_stem"

    # Explicit question mark with enough words or complete starter.
    if stripped.endswith("?"):
        if len(words) <= 10:
            return "complete_short_question", "short_question_mark"
        return "complete_statement", "long_question_mark"

    if stripped.endswith("!"):
        return "complete_statement", "exclamation"

    if normalized in _SHORT_COMPLETE_ANSWERS:
        if assistant_asked_question:
            return "short_answer", "answer_to_question"
        return "complete_statement", "short_polite_or_confirm"

    if last_word in _INCOMPLETE_TRAILING_WORDS:
        return "incomplete_phrase", "trailing_incomplete_word"

    if stripped.endswith("."):
        return "complete_statement", "sentence_period"

    # Question-shaped utterance even before final punctuation arrives.
    if any(normalized.startswith(prefix) for prefix in _COMPLETE_QUESTION_STARTERS) and len(words) >= 4:
        return "complete_short_question", "question_prefix"

    return "default", "unclassified_complete"


def compute_adaptive_endpoint_timeout(
    text: str,
    *,
    base_timeout: float = 0.6,
    incomplete_extra_timeout: float = 0.9,
    max_inactivity_wait: float = 2.5,
    assistant_asked_question: bool = False,
    elapsed_hold: float = 0.0,
) -> tuple[float, EndpointCategory]:
    """Compute bounded post-transcript wait duration for the detected endpoint category."""
    category, _ = classify_endpoint(text, assistant_asked_question=assistant_asked_question)

    if category == "short_answer":
        return min(base_timeout, 0.30), category
    if category == "complete_short_question":
        return min(base_timeout, 0.35), category
    if category in ("incomplete_phrase", "continuation_number_or_address", "hesitation"):
        remaining_cap = max(0.0, max_inactivity_wait - max(0.0, elapsed_hold))
        desired = base_timeout + incomplete_extra_timeout
        return min(desired, max(base_timeout, remaining_cap)), category
    return base_timeout, category
