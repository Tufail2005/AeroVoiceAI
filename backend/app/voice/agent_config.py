"""Lightweight immutable voice agent configuration snapshot (no Pipecat import)."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class AgentConfig:
    """Immutable snapshot of an authorized voice agent loaded before streaming."""

    agent_id: str
    organization_id: str
    name: str
    system_prompt: str
    greeting_message: str | None
    voice_id: str
