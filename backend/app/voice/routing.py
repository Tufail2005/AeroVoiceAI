"""Minimal explicit call-termination check (conversational routing is owned by the LLM)."""

from __future__ import annotations

_TERMINATION_PHRASES = frozenset(
    {
        "bye",
        "goodbye",
        "good bye",
        "end call",
        "end the call",
        "hang up",
        "stop the call",
        "disconnect",
        "that's all bye",
        "thats all bye",
    }
)


def is_termination_command(text: str) -> bool:
    """Return True only when the caller explicitly asks to end the call."""
    cleaned = " ".join((text or "").strip().lower().strip(".,!?;:\"'").split())
    return cleaned in _TERMINATION_PHRASES
