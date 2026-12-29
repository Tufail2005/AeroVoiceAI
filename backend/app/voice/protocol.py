"""Pure-Python WebSocket wire protocol constants and control-event builder.

Kept separate from ``app.voice.serializer`` so importing ``app.main`` and serving
``GET /health`` never eagerly imports Pipecat or provider SDKs.
"""

from typing import Any

PROTOCOL_VERSION = "1.3.2"
AUDIO_FRAMING = "gen_id_u32_be_pcm16"
AUDIO_HEADER_BYTES = 4
AUDIO_IN_SAMPLE_RATE = 16000
AUDIO_OUT_SAMPLE_RATE = 24000
AUDIO_CHANNELS = 1
DEFAULT_MAX_MESSAGE_BYTES = 64 * 1024

ALLOWED_SERVER_EVENTS = frozenset(
    {
        "session_ready",
        "transcript",
        "turn_started",
        "turn_completed",
        "playback_pause",
        "playback_resume",
        "interruption",
        "knowledge_sources",
        "tool_started",
        "tool_completed",
        "tool_failed",
        "confirmation_required",
        "confirmation_resolved",
        "provider_status",
        "session_duration_warning",
        "error",
        "session_end",
    }
)


def make_control_event(
    event_type: str,
    *,
    session_id: str,
    turn_id: int | None = None,
    generation_id: int | None = None,
    **fields: Any,
) -> dict[str, Any]:
    """Build a validated outbound JSON control event payload."""
    if event_type not in ALLOWED_SERVER_EVENTS:
        raise ValueError(f"Unsupported server event type: {event_type}")
    payload: dict[str, Any] = {
        "type": event_type,
        "session_id": session_id,
    }
    if turn_id is not None:
        payload["turn_id"] = turn_id
    if generation_id is not None:
        payload["generation_id"] = generation_id
    payload.update(fields)
    return payload
