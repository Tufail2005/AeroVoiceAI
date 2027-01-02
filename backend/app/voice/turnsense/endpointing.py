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
        "and this",
        "and this conversation",
        "conversation",
        "end this",
        "i want to",
        "can you",
        "actually",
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
        "have",
        "has",
        "had",
        "haven't",
        "hasn't",
        "didn't",
        "don't",
        "can't",
        "won't",
        "wouldn't",
        "couldn't",
        "shouldn't",
        "his",
        "her",
        "their",
        "my",
        "your",
        "our",
        "its",
        "some",
        "any",
        "this",
        "these",
        "those",
        "want",
        "need",
        "been",
        "like",
        "meant",
        "explain",
        "know",
        "ask",
        "book",
        "spelled",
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
_SPELLED_SEQ_RE = re.compile(r"^(?:[a-z]\s+){1,12}[a-z]$")
_SPELLED_PROMPT_RE = re.compile(r"\b(?:spelled|spell(?:ing)?(?:\s+it)?)\s+(?:[a-z]\s*)+$")
_STANDALONE_TIME_RE = re.compile(
    r"^(?:at\s+)?\d{1,2}(?::\d{2}(?:\s*(?:a\.?m\.?|p\.?m\.?))?|\s*(?:a\.?m\.?|p\.?m\.?))\.?$",
    re.I,
)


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

    # Partial spelled-name sequences without terminal punctuation (e.g., "My name is spelled T U F").
    if not stripped.endswith((".", "!", "?")) and (
        _SPELLED_SEQ_RE.match(normalized) or _SPELLED_PROMPT_RE.search(normalized)
    ):
        return "incomplete_phrase", "partial_spelled_name"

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

    # Standalone time selections (e.g. "2:00 p.m.", "9 AM", "at 10:30").
    if _STANDALONE_TIME_RE.match(stripped):
        if assistant_asked_question:
            return "short_answer", "standalone_time_selection"
        return "complete_statement", "standalone_time_selection"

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
    after_vad_stop: bool = False,
) -> tuple[float, EndpointCategory]:
    """Compute bounded post-transcript wait duration for the detected endpoint category.

    When ``after_vad_stop=True``, Silero VAD has already elapsed ``vad_stop_secs``
    (typically 0.60 s) of silence, so complete utterances use a tighter floor
    instead of stacking a duplicate full silence wait.
    """
    category, _ = classify_endpoint(text, assistant_asked_question=assistant_asked_question)

    if category == "short_answer":
        return min(base_timeout, 0.12 if after_vad_stop else 0.30), category
    if category == "complete_short_question":
        return min(base_timeout, 0.15 if after_vad_stop else 0.35), category
    if category == "complete_statement" and after_vad_stop:
        return min(base_timeout, 0.20), category
    if category in ("incomplete_phrase", "continuation_number_or_address", "hesitation"):
        remaining_cap = max(0.0, max_inactivity_wait - max(0.0, elapsed_hold))
        desired = base_timeout + incomplete_extra_timeout
        return min(desired, max(base_timeout, remaining_cap)), category
    if after_vad_stop:
        return min(base_timeout, 0.35), category
    return base_timeout, category
