"""Lightweight, idempotent speech normalization for English & Indian-English TTS.

Applied ONLY at the final text-to-speech submission boundary (after phrase
aggregation). Never mutates display transcripts, LLM history, DB values,
tool arguments, confirmation proposals, or booking references stored in memory.
"""

from __future__ import annotations

import re

_ONES = (
    "",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
)

_TENS = (
    "",
    "",
    "twenty",
    "thirty",
    "forty",
    "fifty",
    "sixty",
    "seventy",
    "eighty",
    "ninety",
)

_DIGIT_WORDS = {
    "0": "zero",
    "1": "one",
    "2": "two",
    "3": "three",
    "4": "four",
    "5": "five",
    "6": "six",
    "7": "seven",
    "8": "eight",
    "9": "nine",
}

_URL_OR_EMAIL_RE = re.compile(
    r"(?:https?://\S+|www\.\S+|[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,})"
)

# Booking/listing reference like AV-8EKHJS (exact prefix + hyphen + 4-10 uppercase alnum chars).
_BOOKING_REF_RE = re.compile(r"\b([A-Z]{2,4})-([A-Z0-9]{4,10})\b")

# Currency formats: prefix symbol/code OR suffix INR.
_CURRENCY_RANGE_RE = re.compile(
    r"(?:(?P<pre>₹|\bINR\b|\bRs\.?)\s*)(?P<a1>\d{1,3}(?:,\d{2,3})*(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?)"
    r"\s*(?:-|–|—|\bto\b)\s*"
    r"(?:(?:₹|\bINR\b|\bRs\.?)\s*)?(?P<a2>\d{1,3}(?:,\d{2,3})*(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?)",
    re.IGNORECASE,
)
_CURRENCY_PREFIX_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:₹|\bINR\b|\bRs\.?)\s*(\d{1,3}(?:,\d{2,3})*(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?)(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_CURRENCY_SUFFIX_RE = re.compile(
    r"(?<![A-Za-z0-9])(\d{1,3}(?:,\d{2,3})*(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?)\s*\bINR\b(?![A-Za-z0-9])",
    re.IGNORECASE,
)

# Professional title: "Dr. Priya Nair" / "Dr Priya Nair" (requires capitalized name next).
_TITLE_DR_RE = re.compile(r"(?<![A-Za-z0-9_/.@\-\"])\bDr\.?\s+(?=[A-Z][a-z]+)")

# Time expressions: 10:00 AM, 3:30 PM, 12:00 PM, 12:00 AM, 10 AM, 2 PM, 10 a.m.
# Note: only consume dots as part of a.m./p.m., never a sentence-ending period after AM/PM.
_TIME_HM_RE = re.compile(
    r"(?<![A-Za-z0-9:])(\d{1,2}):(\d{2})\s*([AaPp])(?:\.[Mm]\.|[Mm])(?![A-Za-z0-9])"
)
_TIME_H_RE = re.compile(
    r"(?<![A-Za-z0-9:])(\d{1,2})\s*([AaPp])(?:\.[Mm]\.|[Mm])(?![A-Za-z0-9])"
)

# Exact safe dental abbreviation expansion (word-bounded, uppercase only).
_ABBREV_MAP: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bRCT\b"), "R C T"),
    (re.compile(r"\bOPG\b"), "O P G"),
    (re.compile(r"\bCBCT\b"), "C B C T"),
    (re.compile(r"\bIOPA\b"), "I O P A"),
)


def _two_digit_words(n: int) -> str:
    if n < 20:
        return _ONES[n]
    tens, ones = divmod(n, 10)
    return _TENS[tens] if ones == 0 else f"{_TENS[tens]}-{_ONES[ones]}"


def _three_digit_words(n: int) -> str:
    if n < 100:
        return _two_digit_words(n)
    hundreds, rem = divmod(n, 100)
    if rem == 0:
        return f"{_ONES[hundreds]} hundred"
    return f"{_ONES[hundreds]} hundred {_two_digit_words(rem)}"


def int_to_indian_words(n: int) -> str:
    """Convert a non-negative integer to English words using the Indian numbering system."""
    if n == 0:
        return "zero"
    if n < 0:
        return f"minus {int_to_indian_words(-n)}"
    parts: list[str] = []
    crores, rem = divmod(n, 10_000_000)
    if crores:
        parts.append(f"{int_to_indian_words(crores)} crore")
    lakhs, rem = divmod(rem, 100_000)
    if lakhs:
        parts.append(f"{_two_digit_words(lakhs)} lakh")
    thousands, rem = divmod(rem, 1_000)
    if thousands:
        parts.append(f"{_two_digit_words(thousands)} thousand")
    if rem:
        parts.append(_three_digit_words(rem))
    return " ".join(parts)


def _parse_amount_parts(raw: str) -> tuple[int, int]:
    cleaned = raw.replace(",", "").strip()
    if "." in cleaned:
        rupees_s, paise_s = cleaned.split(".", 1)
        rupees = int(rupees_s or "0")
        paise = int(paise_s.ljust(2, "0")[:2])
        return rupees, paise
    return int(cleaned or "0"), 0


def _amount_to_words(raw: str) -> str:
    rupees, paise = _parse_amount_parts(raw)
    unit = "rupee" if rupees == 1 else "rupees"
    if paise > 0:
        p_unit = "paisa" if paise == 1 else "paise"
        return f"{int_to_indian_words(rupees)} {unit} and {_two_digit_words(paise)} {p_unit}"
    return f"{int_to_indian_words(rupees)} {unit}"


def _format_ref_match(m: re.Match[str]) -> str:
    prefix, suffix = m.group(1), m.group(2)
    pref_spoken = " ".join(prefix)
    suf_parts = [_DIGIT_WORDS[ch] if ch.isdigit() else ch for ch in suffix]
    return f"{pref_spoken}, {' '.join(suf_parts)}"


def _format_time_words(hour: int, minute: int, meridiem: str) -> str:
    mer = meridiem.upper()
    if hour == 12 and minute == 0:
        return "twelve noon" if mer == "P" else "twelve midnight"
    h12 = hour % 12 or 12
    h_word = _two_digit_words(h12)
    mer_words = "A M" if mer == "A" else "P M"
    if minute == 0:
        return f"{h_word} {mer_words}"
    if minute < 10:
        return f"{h_word} oh {_ONES[minute]} {mer_words}"
    return f"{h_word} {_two_digit_words(minute)} {mer_words}"


def _replace_time_hm(m: re.Match[str]) -> str:
    hour = int(m.group(1))
    minute = int(m.group(2))
    if not (1 <= hour <= 12 and 0 <= minute < 60):
        return m.group(0)
    return _format_time_words(hour, minute, m.group(3))


def _replace_time_h(m: re.Match[str]) -> str:
    hour = int(m.group(1))
    if not (1 <= hour <= 12):
        return m.group(0)
    return _format_time_words(hour, 0, m.group(2))


def normalize_for_speech(text: str) -> str:
    """Normalize text for natural English / Indian-English TTS pronunciation.

    Idempotent: calling this function twice produces identical output.
    """
    if not text or not text.strip():
        return text

    # Temporarily shield URLs and email addresses from rewriting.
    protected: list[str] = []

    def _shield(m: re.Match[str]) -> str:
        idx = len(protected)
        protected.append(m.group(0))
        return f"\x00SHIELD{idx}\x00"

    out = _URL_OR_EMAIL_RE.sub(_shield, text)

    # 1. Booking / listing references (AV-8EKHJS -> A V, eight E K H J S).
    out = _BOOKING_REF_RE.sub(_format_ref_match, out)

    # 2. Currency ranges first (avoid duplicate unit words when both ends have symbols).
    def _replace_range(m: re.Match[str]) -> str:
        r1, p1 = _parse_amount_parts(m.group("a1"))
        r2, p2 = _parse_amount_parts(m.group("a2"))
        if p1 == 0 and p2 == 0:
            return f"{int_to_indian_words(r1)} to {int_to_indian_words(r2)} rupees"
        return f"{_amount_to_words(m.group('a1'))} to {_amount_to_words(m.group('a2'))}"

    out = _CURRENCY_RANGE_RE.sub(_replace_range, out)
    out = _CURRENCY_PREFIX_RE.sub(lambda m: _amount_to_words(m.group(1)), out)
    out = _CURRENCY_SUFFIX_RE.sub(lambda m: _amount_to_words(m.group(1)), out)

    # 3. Professional titles ("Dr. Priya Nair" / "Dr Priya Nair" -> "Doctor Priya Nair").
    out = _TITLE_DR_RE.sub("Doctor ", out)

    # 4. Times ("10:00 AM" -> "ten A M", "12:00 PM" -> "twelve noon").
    out = _TIME_HM_RE.sub(_replace_time_hm, out)
    out = _TIME_H_RE.sub(_replace_time_h, out)

    # 5. Safe dental abbreviations.
    for pat, replacement in _ABBREV_MAP:
        out = pat.sub(replacement, out)

    # Restore shielded URLs / emails verbatim.
    for idx, val in enumerate(protected):
        out = out.replace(f"\x00SHIELD{idx}\x00", val)

    return out


_UNSOLICITED_OFFER_SENTENCE_RE = re.compile(
    r"^(?:would you like me to|shall i|want me to|do you want me to|can i)\s+"
    r"(?:check|look up|find|book|schedule)\s+.*"
    r"\b(?:appointment|slot|availability|next available)\b.*\??$",
    re.IGNORECASE,
)
_USER_REQUESTED_OFFER_OR_REPEAT_RE = re.compile(
    r"\b(?:appointment|slot|book|booking|schedule|available|availability|repeat|say that again|again)\b",
    re.IGNORECASE,
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_OFFER_OPENERS = (
    "would you like me to ",
    "shall i ",
    "want me to ",
    "do you want me to ",
    "can i ",
)


def should_check_repeated_offer(previous_assistant_text: str, *, user_text: str = "") -> bool:
    """Return True only when the previous turn made an unsolicited offer the user didn't ask for."""
    prev = (previous_assistant_text or "").strip()
    if not prev:
        return False
    if user_text and _USER_REQUESTED_OFFER_OR_REPEAT_RE.search(user_text):
        return False
    return any(
        _UNSOLICITED_OFFER_SENTENCE_RE.match(s.strip())
        for s in _SENTENCE_SPLIT_RE.split(prev)
        if s.strip()
    )


def could_be_unsolicited_offer_prefix(fragment: str) -> bool:
    """Return True if a streaming sentence fragment could still become an unsolicited offer."""
    cleaned = re.sub(r"\s+", " ", (fragment or "").lstrip()).lower()
    if not cleaned:
        return False
    for opener in _OFFER_OPENERS:
        if opener.startswith(cleaned) or cleaned.startswith(opener):
            return True
    return False


_OFFER_AVAIL_SYNONYMS = {
    "availability": "available",
    "avail": "available",
    "slots": "slot",
    "appointments": "appointment",
    "bookings": "booking",
}


def _offer_tokens(sentence: str) -> set[str]:
    out: set[str] = set()
    for w in re.findall(r"[a-z]+", (sentence or "").lower()):
        if len(w) < 3 or w in {"would", "you", "like", "shall", "want", "the", "for", "your", "can", "are", "with", "next", "friend", "that", "this", "any"}:
            continue
        out.add(_OFFER_AVAIL_SYNONYMS.get(w, w))
    return out


def _is_scheduling_offer_pair(a: set[str], b: set[str]) -> bool:
    sched = {"available", "appointment", "slot", "book", "schedule"}
    return bool(a & sched) and bool(b & sched)


def strip_repeated_unsolicited_offer(
    text: str,
    previous_assistant_text: str,
    *,
    user_text: str = "",
) -> tuple[str, bool]:
    """Strip a trailing unsolicited appointment offer if the previous turn made the same offer.

    Preserves user-requested follow-ups, clarifications, approvals, single-sentence replies,
    and emergency guidance. Returns ``(cleaned_text, was_stripped)``.
    """
    raw = (text or "").strip()
    prev = (previous_assistant_text or "").strip()
    if not raw or not prev:
        return text, False
    if user_text and _USER_REQUESTED_OFFER_OR_REPEAT_RE.search(user_text):
        return text, False
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(raw) if s.strip()]
    if len(sentences) < 2:
        return text, False
    tail = sentences[-1]
    if not _UNSOLICITED_OFFER_SENTENCE_RE.match(tail):
        return text, False
    prev_sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(prev) if s.strip()]
    tail_toks = _offer_tokens(tail)
    if not tail_toks:
        return text, False
    for ps in prev_sentences:
        if not _UNSOLICITED_OFFER_SENTENCE_RE.match(ps):
            continue
        ps_toks = _offer_tokens(ps)
        if not ps_toks:
            continue
        overlap = len(tail_toks & ps_toks) / max(1, len(tail_toks | ps_toks))
        if overlap >= 0.45 or _is_scheduling_offer_pair(tail_toks, ps_toks):
            return " ".join(sentences[:-1]).strip(), True
    return text, False
