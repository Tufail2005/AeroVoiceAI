"""Safe metadata extraction from Pipecat Deepgram TranscriptionFrame.result.

Never fabricates confidence values when the provider omits them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

DEFAULT_LOW_CONFIDENCE_THRESHOLD = 0.75


@dataclass(slots=True)
class WordConfidence:
    word: str
    punctuated_word: str
    confidence: float | None
    start: float | None
    end: float | None


@dataclass(slots=True)
class DeepgramTranscriptMetadata:
    has_metadata: bool = False
    is_final: bool = False
    speech_final: bool | None = None
    from_finalize: bool | None = None
    utterance_confidence: float | None = None
    min_word_confidence: float | None = None
    low_confidence_words: list[str] = field(default_factory=list)
    words: list[WordConfidence] = field(default_factory=list)
    alternative_count: int = 0

    def is_low_confidence(self, threshold: float = DEFAULT_LOW_CONFIDENCE_THRESHOLD) -> bool:
        """Return True only when real provider confidence exists and falls below threshold."""
        if self.utterance_confidence is not None and self.utterance_confidence < threshold:
            return True
        if self.min_word_confidence is not None and self.min_word_confidence < threshold:
            return True
        return False

    def to_log_dict(self) -> dict[str, Any]:
        """Return a sanitized metadata dict without full word timestamps or raw payloads."""
        return {
            "has_confidence": self.utterance_confidence is not None or self.min_word_confidence is not None,
            "utterance_confidence": (
                round(self.utterance_confidence, 4)
                if self.utterance_confidence is not None
                else None
            ),
            "min_word_confidence": (
                round(self.min_word_confidence, 4)
                if self.min_word_confidence is not None
                else None
            ),
            "low_confidence_word_count": len(self.low_confidence_words),
            "speech_final": self.speech_final,
            "from_finalize": self.from_finalize,
            "alternative_count": self.alternative_count,
        }


def _safe_float(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def extract_deepgram_metadata(
    result: Any,
    *,
    low_confidence_threshold: float = DEFAULT_LOW_CONFIDENCE_THRESHOLD,
) -> DeepgramTranscriptMetadata:
    """Extract real confidence, timing, and finalization metadata from ``frame.result``."""
    if not isinstance(result, dict):
        return DeepgramTranscriptMetadata()

    is_final = bool(result.get("is_final", False))
    speech_final = result.get("speech_final") if isinstance(result.get("speech_final"), bool) else None
    from_finalize = result.get("from_finalize") if isinstance(result.get("from_finalize"), bool) else None

    channel = result.get("channel")
    alternatives = channel.get("alternatives") if isinstance(channel, dict) else None
    if not isinstance(alternatives, list) or not alternatives:
        return DeepgramTranscriptMetadata(
            has_metadata=True,
            is_final=is_final,
            speech_final=speech_final,
            from_finalize=from_finalize,
            alternative_count=0,
        )

    primary = alternatives[0] if isinstance(alternatives[0], dict) else {}
    utterance_conf = _safe_float(primary.get("confidence"))
    raw_words = primary.get("words") if isinstance(primary.get("words"), list) else []

    words: list[WordConfidence] = []
    confidences: list[float] = []
    low_words: list[str] = []

    for item in raw_words:
        if not isinstance(item, dict):
            continue
        w_text = str(item.get("word") or "").strip()
        p_text = str(item.get("punctuated_word") or w_text).strip()
        w_conf = _safe_float(item.get("confidence"))
        words.append(
            WordConfidence(
                word=w_text,
                punctuated_word=p_text,
                confidence=w_conf,
                start=_safe_float(item.get("start")),
                end=_safe_float(item.get("end")),
            )
        )
        if w_conf is not None:
            confidences.append(w_conf)
            if w_conf < low_confidence_threshold and w_text:
                low_words.append(w_text)

    min_word_conf = min(confidences) if confidences else None
    return DeepgramTranscriptMetadata(
        has_metadata=True,
        is_final=is_final,
        speech_final=speech_final,
        from_finalize=from_finalize,
        utterance_confidence=utterance_conf,
        min_word_confidence=min_word_conf,
        low_confidence_words=low_words,
        words=words,
        alternative_count=len(alternatives),
    )
