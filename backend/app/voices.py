"""Server-controlled allowlist of English Deepgram Aura voices."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class VoiceOption:
    voice_id: str
    display_name: str
    language: str
    description: str


DEFAULT_VOICE_ID = "aura-asteria-en"

ALLOWED_VOICES: tuple[VoiceOption, ...] = (
    VoiceOption(
        voice_id="aura-asteria-en",
        display_name="Asteria",
        language="en",
        description="Warm, clear American English female voice (default).",
    ),
    VoiceOption(
        voice_id="aura-luna-en",
        display_name="Luna",
        language="en",
        description="Friendly, conversational American English female voice.",
    ),
    VoiceOption(
        voice_id="aura-stella-en",
        display_name="Stella",
        language="en",
        description="Calm, polished American English female voice.",
    ),
    VoiceOption(
        voice_id="aura-orion-en",
        display_name="Orion",
        language="en",
        description="Steady, professional American English male voice.",
    ),
    VoiceOption(
        voice_id="aura-arcas-en",
        display_name="Arcas",
        language="en",
        description="Natural, articulate American English male voice.",
    ),
    VoiceOption(
        voice_id="aura-athena-en",
        display_name="Athena",
        language="en",
        description="Professional British English female voice.",
    ),
)

ALLOWED_VOICE_IDS: frozenset[str] = frozenset(v.voice_id for v in ALLOWED_VOICES)


def is_allowed_voice(voice_id: str) -> bool:
    return voice_id in ALLOWED_VOICE_IDS
