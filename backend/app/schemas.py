"""Strict Pydantic v2 request and response schemas for organizations, voices, and agents."""

import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.voices import DEFAULT_VOICE_ID, is_allowed_voice


class OrganizationCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=120)

    @field_validator("name")
    @classmethod
    def _strip_name(cls, value: str) -> str:
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("Organization name must not be empty.")
        if len(trimmed) > 120:
            raise ValueError("Organization name must be 120 characters or fewer.")
        return trimmed


class OrganizationUpdate(OrganizationCreate):
    pass


class OrganizationResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    name: str
    created_at: datetime
    updated_at: datetime


class UserProfileResponse(BaseModel):
    id: uuid.UUID
    email: str | None = None
    organization: OrganizationResponse | None = None


class VoiceResponse(BaseModel):
    voice_id: str
    display_name: str
    language: str
    description: str


class AgentCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=80)
    system_prompt: str = Field(min_length=1, max_length=4000)
    greeting_message: str | None = Field(default=None, max_length=300)
    voice_id: str = Field(default=DEFAULT_VOICE_ID, max_length=64)
    is_active: bool = True

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("Agent name must not be empty.")
        if len(trimmed) > 80:
            raise ValueError("Agent name must be 80 characters or fewer.")
        return trimmed

    @field_validator("system_prompt")
    @classmethod
    def _validate_prompt(cls, value: str) -> str:
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("System prompt must not be empty.")
        if len(trimmed) > 4000:
            raise ValueError("System prompt must be 4000 characters or fewer.")
        return trimmed

    @field_validator("greeting_message")
    @classmethod
    def _validate_greeting(cls, value: str | None) -> str | None:
        if value is None:
            return None
        trimmed = value.strip()
        if not trimmed:
            return None
        if len(trimmed) > 300:
            raise ValueError("Greeting message must be 300 characters or fewer.")
        return trimmed

    @field_validator("voice_id")
    @classmethod
    def _validate_voice(cls, value: str) -> str:
        trimmed = value.strip()
        if not is_allowed_voice(trimmed):
            raise ValueError("Unsupported voice_id. Use GET /api/voices for allowed voices.")
        return trimmed


class AgentUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(default=None, min_length=1, max_length=80)
    system_prompt: str | None = Field(default=None, min_length=1, max_length=4000)
    greeting_message: str | None = Field(default=None, max_length=300)
    voice_id: str | None = Field(default=None, max_length=64)
    is_active: bool | None = None

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("Agent name must not be empty.")
        if len(trimmed) > 80:
            raise ValueError("Agent name must be 80 characters or fewer.")
        return trimmed

    @field_validator("system_prompt")
    @classmethod
    def _validate_prompt(cls, value: str | None) -> str | None:
        if value is None:
            return None
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("System prompt must not be empty.")
        if len(trimmed) > 4000:
            raise ValueError("System prompt must be 4000 characters or fewer.")
        return trimmed

    @field_validator("greeting_message")
    @classmethod
    def _validate_greeting(cls, value: str | None) -> str | None:
        if value is None:
            return None
        trimmed = value.strip()
        if not trimmed:
            return None
        if len(trimmed) > 300:
            raise ValueError("Greeting message must be 300 characters or fewer.")
        return trimmed

    @field_validator("voice_id")
    @classmethod
    def _validate_voice(cls, value: str | None) -> str | None:
        if value is None:
            return None
        trimmed = value.strip()
        if not is_allowed_voice(trimmed):
            raise ValueError("Unsupported voice_id. Use GET /api/voices for allowed voices.")
        return trimmed


class AgentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    organization_id: uuid.UUID
    name: str
    system_prompt: str
    greeting_message: str | None
    voice_id: str
    is_active: bool
    created_at: datetime
    updated_at: datetime


class DocumentResponse(BaseModel):
    """Safe document metadata returned by API routes (no storage_path or embeddings)."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    organization_id: uuid.UUID
    agent_id: uuid.UUID
    original_filename: str
    display_title: str
    content_type: str
    file_size_bytes: int
    status: str
    page_count: int | None
    chunk_count: int
    failure_code: str | None
    sanitized_failure_message: str | None
    processing_started_at: datetime | None
    processed_at: datetime | None
    created_at: datetime
    updated_at: datetime
