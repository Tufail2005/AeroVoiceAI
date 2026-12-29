"""SQLAlchemy ORM models for organizations, agents, documents, and document chunks."""

import uuid
from datetime import datetime
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base

DOCUMENT_STATUSES = ("pending", "processing", "ready", "failed", "deleting")
EMBEDDING_DIMENSIONS = 768


class Organization(Base):
    """Single-owner tenant organization."""

    __tablename__ = "organizations"
    __table_args__ = (
        UniqueConstraint("owner_id", name="uq_organizations_owner_id"),
        CheckConstraint("char_length(btrim(name)) BETWEEN 1 AND 120", name="name_length"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    owner_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    name: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    agents: Mapped[list["Agent"]] = relationship(
        back_populates="organization",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class Agent(Base):
    """Configurable English voice agent scoped to one organization."""

    __tablename__ = "agents"
    __table_args__ = (
        UniqueConstraint("id", "organization_id", name="uq_agents_id_org"),
        Index("ix_agents_organization_id", "organization_id"),
        Index("ix_agents_org_active", "organization_id", "is_active"),
        CheckConstraint("char_length(btrim(name)) BETWEEN 1 AND 80", name="name_length"),
        CheckConstraint(
            "char_length(btrim(system_prompt)) BETWEEN 1 AND 4000",
            name="system_prompt_length",
        ),
        CheckConstraint(
            "greeting_message IS NULL OR char_length(greeting_message) <= 300",
            name="greeting_length",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    organization_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("organizations.id", ondelete="CASCADE"),
        nullable=False,
    )
    name: Mapped[str] = mapped_column(Text, nullable=False)
    system_prompt: Mapped[str] = mapped_column(Text, nullable=False)
    greeting_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    voice_id: Mapped[str] = mapped_column(Text, nullable=False)
    is_active: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default="true", default=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    organization: Mapped[Organization] = relationship(back_populates="agents")
    documents: Mapped[list["Document"]] = relationship(
        back_populates="agent",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class Document(Base):
    """Uploaded knowledge base document scoped strictly to one organization and agent."""

    __tablename__ = "documents"
    __table_args__ = (
        ForeignKeyConstraint(
            ["agent_id", "organization_id"],
            ["agents.id", "agents.organization_id"],
            name="fk_documents_agent_org_agents",
            ondelete="CASCADE",
        ),
        UniqueConstraint(
            "id", "agent_id", "organization_id", name="uq_documents_id_agent_org"
        ),
        Index("ix_documents_org_agent", "organization_id", "agent_id"),
        Index("ix_documents_agent_status", "agent_id", "status"),
        Index(
            "uq_documents_agent_sha256_active",
            "agent_id",
            "content_sha256",
            unique=True,
            postgresql_where=text("status <> 'deleting'"),
        ),
        CheckConstraint(
            "status IN ('pending', 'processing', 'ready', 'failed', 'deleting')",
            name="status_valid",
        ),
        CheckConstraint(
            "content_type IN ('application/pdf', 'text/plain')",
            name="content_type_valid",
        ),
        CheckConstraint("file_size_bytes > 0", name="file_size_positive"),
        CheckConstraint(
            "char_length(content_sha256) = 64", name="sha256_length"
        ),
        CheckConstraint(
            "char_length(btrim(original_filename)) BETWEEN 1 AND 255",
            name="filename_length",
        ),
        CheckConstraint(
            "char_length(btrim(display_title)) BETWEEN 1 AND 200",
            name="display_title_length",
        ),
        CheckConstraint("chunk_count >= 0", name="chunk_count_non_negative"),
        CheckConstraint(
            "page_count IS NULL OR page_count >= 0", name="page_count_non_negative"
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    organization_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), nullable=False
    )
    agent_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    uploaded_by: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    original_filename: Mapped[str] = mapped_column(Text, nullable=False)
    display_title: Mapped[str] = mapped_column(Text, nullable=False)
    storage_path: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    content_type: Mapped[str] = mapped_column(Text, nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    content_sha256: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(
        Text, nullable=False, server_default="pending", default="pending"
    )
    page_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    chunk_count: Mapped[int] = mapped_column(
        Integer, nullable=False, server_default="0", default=0
    )
    failure_code: Mapped[str | None] = mapped_column(Text, nullable=True)
    sanitized_failure_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    processing_started_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    processed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    agent: Mapped[Agent] = relationship(back_populates="documents")
    chunks: Mapped[list["DocumentChunk"]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class DocumentChunk(Base):
    """Indexed text chunk with 768-d pgvector embedding and PostgreSQL tsvector."""

    __tablename__ = "document_chunks"
    __table_args__ = (
        ForeignKeyConstraint(
            ["document_id", "agent_id", "organization_id"],
            ["documents.id", "documents.agent_id", "documents.organization_id"],
            name="fk_chunks_doc_agent_org_documents",
            ondelete="CASCADE",
        ),
        UniqueConstraint(
            "document_id", "chunk_index", name="uq_document_chunks_doc_idx"
        ),
        Index("ix_document_chunks_org_agent", "organization_id", "agent_id"),
        Index("ix_document_chunks_document_id", "document_id"),
        Index(
            "ix_document_chunks_search_vector",
            "search_vector",
            postgresql_using="gin",
        ),
        CheckConstraint("chunk_index >= 0", name="chunk_index_non_negative"),
        CheckConstraint("token_count >= 0", name="token_count_non_negative"),
        CheckConstraint(
            "page_start IS NULL OR page_start >= 1", name="page_start_positive"
        ),
        CheckConstraint(
            "page_end IS NULL OR page_start IS NULL OR page_end >= page_start",
            name="page_range_valid",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    document_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    organization_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), nullable=False
    )
    agent_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[list[float]] = mapped_column(
        Vector(EMBEDDING_DIMENSIONS), nullable=False
    )
    search_vector: Mapped[Any] = mapped_column(TSVECTOR, nullable=True)
    page_start: Mapped[int | None] = mapped_column(Integer, nullable=True)
    page_end: Mapped[int | None] = mapped_column(Integer, nullable=True)
    section_title: Mapped[str | None] = mapped_column(Text, nullable=True)
    chunk_type: Mapped[str] = mapped_column(
        Text, nullable=False, server_default="text", default="text"
    )
    token_count: Mapped[int] = mapped_column(Integer, nullable=False)
    chunk_metadata: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSONB, nullable=False, server_default=text("'{}'::jsonb"), default=dict
    )
    embedding_model: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    document: Mapped[Document] = relationship(back_populates="chunks")


APPOINTMENT_STATUSES = ("confirmed", "cancelled", "completed")
PROPERTY_AVAILABILITY_STATUSES = ("available", "reserved", "sold", "unavailable")


class AgentTool(Base):
    """Per-agent enable/disable toggle for a server-controlled business tool."""

    __tablename__ = "agent_tools"
    __table_args__ = (
        ForeignKeyConstraint(
            ["agent_id", "organization_id"],
            ["agents.id", "agents.organization_id"],
            name="fk_agent_tools_agent_org_agents",
            ondelete="CASCADE",
        ),
        UniqueConstraint("agent_id", "tool_name", name="uq_agent_tools_agent_tool"),
        Index("ix_agent_tools_org_agent", "organization_id", "agent_id"),
        CheckConstraint(
            "char_length(btrim(tool_name)) BETWEEN 1 AND 80",
            name="tool_name_length",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    organization_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), nullable=False
    )
    agent_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    tool_name: Mapped[str] = mapped_column(Text, nullable=False)
    enabled: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default="false", default=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class AppointmentSlot(Base):
    """Synthetic dental appointment slot scoped strictly to one organization and agent."""

    __tablename__ = "appointment_slots"
    __table_args__ = (
        ForeignKeyConstraint(
            ["agent_id", "organization_id"],
            ["agents.id", "agents.organization_id"],
            name="fk_appointment_slots_agent_org_agents",
            ondelete="CASCADE",
        ),
        UniqueConstraint(
            "id", "agent_id", "organization_id", name="uq_appointment_slots_id_agent_org"
        ),
        UniqueConstraint(
            "agent_id",
            "provider_name",
            "starts_at",
            name="uq_appointment_slots_agent_provider_start",
        ),
        Index(
            "ix_appointment_slots_org_agent_start",
            "organization_id",
            "agent_id",
            "starts_at",
        ),
        CheckConstraint("ends_at > starts_at", name="valid_range"),
        CheckConstraint("ends_at - starts_at <= interval '4 hours'", name="max_duration"),
        CheckConstraint(
            "char_length(btrim(provider_name)) BETWEEN 1 AND 120",
            name="provider_length",
        ),
        CheckConstraint(
            "char_length(btrim(service_name)) BETWEEN 1 AND 120",
            name="service_length",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    organization_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), nullable=False
    )
    agent_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    provider_name: Mapped[str] = mapped_column(Text, nullable=False)
    service_name: Mapped[str] = mapped_column(Text, nullable=False)
    starts_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    ends_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    is_active: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default="true", default=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class Appointment(Base):
    """Confirmed dental appointment with durable idempotency and active-slot uniqueness."""

    __tablename__ = "appointments"
    __table_args__ = (
        ForeignKeyConstraint(
            ["agent_id", "organization_id"],
            ["agents.id", "agents.organization_id"],
            name="fk_appointments_agent_org_agents",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["slot_id", "agent_id", "organization_id"],
            [
                "appointment_slots.id",
                "appointment_slots.agent_id",
                "appointment_slots.organization_id",
            ],
            name="fk_appointments_slot_agent_org_slots",
            ondelete="CASCADE",
        ),
        UniqueConstraint("booking_reference", name="uq_appointments_booking_reference"),
        UniqueConstraint(
            "agent_id", "idempotency_key", name="uq_appointments_agent_idempotency"
        ),
        Index("ix_appointments_org_agent", "organization_id", "agent_id"),
        Index(
            "uq_appointments_active_slot",
            "slot_id",
            unique=True,
            postgresql_where=text("status = 'confirmed'"),
        ),
        Index(
            "uq_appointments_agent_cancel_idempotency",
            "agent_id",
            "cancellation_idempotency_key",
            unique=True,
            postgresql_where=text("cancellation_idempotency_key IS NOT NULL"),
        ),
        CheckConstraint(
            "status IN ('confirmed', 'cancelled', 'completed')",
            name="status_valid",
        ),
        CheckConstraint(
            "char_length(btrim(customer_name)) BETWEEN 1 AND 120",
            name="customer_name_length",
        ),
        CheckConstraint(
            "char_length(btrim(booking_reference)) BETWEEN 4 AND 40",
            name="booking_ref_length",
        ),
        CheckConstraint(
            "char_length(btrim(idempotency_key)) BETWEEN 8 AND 128",
            name="idempotency_key_length",
        ),
        CheckConstraint(
            "char_length(request_fingerprint) = 64",
            name="fingerprint_length",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    organization_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), nullable=False
    )
    agent_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    slot_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    customer_name: Mapped[str] = mapped_column(Text, nullable=False)
    customer_phone: Mapped[str | None] = mapped_column(Text, nullable=True)
    booking_reference: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(
        Text, nullable=False, server_default="confirmed", default="confirmed"
    )
    idempotency_key: Mapped[str] = mapped_column(Text, nullable=False)
    request_fingerprint: Mapped[str] = mapped_column(Text, nullable=False)
    cancelled_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    cancelled_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    cancelled_by: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), nullable=True
    )
    cancellation_idempotency_key: Mapped[str | None] = mapped_column(
        Text, nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class Property(Base):
    """Synthetic real estate listing scoped strictly to one organization and agent."""

    __tablename__ = "properties"
    __table_args__ = (
        ForeignKeyConstraint(
            ["agent_id", "organization_id"],
            ["agents.id", "agents.organization_id"],
            name="fk_properties_agent_org_agents",
            ondelete="CASCADE",
        ),
        UniqueConstraint(
            "agent_id", "listing_reference", name="uq_properties_agent_listing_ref"
        ),
        Index(
            "ix_properties_org_agent_avail",
            "organization_id",
            "agent_id",
            "availability_status",
        ),
        Index("ix_properties_agent_city_price", "agent_id", "city", "price_inr"),
        Index("ix_properties_agent_bedrooms", "agent_id", "bedrooms"),
        CheckConstraint("price_inr > 0", name="price_positive"),
        CheckConstraint(
            "maintenance_inr IS NULL OR maintenance_inr >= 0",
            name="maintenance_non_negative",
        ),
        CheckConstraint("area_sqft > 0", name="area_positive"),
        CheckConstraint("bedrooms >= 0 AND bedrooms <= 20", name="bedrooms_valid"),
        CheckConstraint("bathrooms >= 0 AND bathrooms <= 20", name="bathrooms_valid"),
        CheckConstraint(
            "availability_status IN ('available', 'reserved', 'sold', 'unavailable')",
            name="availability_valid",
        ),
        CheckConstraint(
            "char_length(btrim(listing_reference)) BETWEEN 2 AND 40",
            name="listing_ref_length",
        ),
        CheckConstraint(
            "char_length(btrim(title)) BETWEEN 1 AND 160",
            name="title_length",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    organization_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), nullable=False
    )
    agent_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    listing_reference: Mapped[str] = mapped_column(Text, nullable=False)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    property_type: Mapped[str] = mapped_column(Text, nullable=False)
    location: Mapped[str] = mapped_column(Text, nullable=False)
    city: Mapped[str] = mapped_column(Text, nullable=False)
    bedrooms: Mapped[int] = mapped_column(Integer, nullable=False)
    bathrooms: Mapped[int] = mapped_column(Integer, nullable=False)
    area_sqft: Mapped[int] = mapped_column(Integer, nullable=False)
    price_inr: Mapped[int] = mapped_column(BigInteger, nullable=False)
    maintenance_inr: Mapped[int | None] = mapped_column(Integer, nullable=True)
    furnishing_status: Mapped[str] = mapped_column(Text, nullable=False)
    amenities: Mapped[list[str]] = mapped_column(
        JSONB, nullable=False, server_default=text("'[]'::jsonb"), default=list
    )
    description: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text("''"), default=""
    )
    availability_status: Mapped[str] = mapped_column(
        Text, nullable=False, server_default="available", default="available"
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


SESSION_STATUSES = (
    "initializing",
    "active",
    "completed",
    "disconnected",
    "timed_out",
    "failed",
    "server_interrupted",
)
TELEMETRY_STATUSES = ("complete", "partial", "degraded", "stale_reconciled")
GENERATION_TYPES = ("greeting", "response", "tool_continuation", "regeneration")
TURN_CATEGORIES = ("ordinary", "rag", "tool", "mixed", "greeting")
SERVER_TX_STATUSES = ("not_started", "partial", "completed", "cancelled")
BROWSER_PLAYBACK_STATUSES = (
    "not_applicable",
    "awaiting_ack",
    "confirmed",
    "interrupted",
    "superseded",
    "unavailable",
)
RETRIEVAL_STATUSES = ("completed", "skipped", "cancelled", "failed", "timeout")
TOOL_EXECUTION_STATUSES = (
    "started",
    "completed",
    "failed",
    "unauthorized",
    "confirmation_required",
    "confirmation_declined",
    "booking_committed",
    "idempotent_replay",
    "slot_conflict",
    "outcome_unknown",
    "expired",
    "cancelled",
)
INTERRUPTION_DECISIONS = ("confirmed", "rejected", "recovered", "pending", "timeout")


class VoiceSession(Base):
    """Persisted voice call lifecycle and bounded summary counters (Milestone 6)."""

    __tablename__ = "voice_sessions"
    __table_args__ = (
        ForeignKeyConstraint(
            ["organization_id"],
            ["organizations.id"],
            name="fk_voice_sessions_org_organizations",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["agent_id"],
            ["agents.id"],
            name="fk_voice_sessions_agent_agents",
            ondelete="SET NULL",
        ),
        Index(
            "ix_voice_sessions_org_started",
            "organization_id",
            text("started_at DESC"),
            text("id DESC"),
        ),
        Index(
            "ix_voice_sessions_org_agent_started",
            "organization_id",
            "agent_id",
            text("started_at DESC"),
        ),
        Index("ix_voice_sessions_org_status", "organization_id", "status"),
        Index(
            "ix_voice_sessions_stale_active",
            "is_terminal",
            "updated_at",
            postgresql_where=text("is_terminal = false"),
        ),
        CheckConstraint(
            "status IN ('initializing', 'active', 'completed', 'disconnected', "
            "'timed_out', 'failed', 'server_interrupted')",
            name="status_valid",
        ),
        CheckConstraint(
            "telemetry_status IN ('complete', 'partial', 'degraded', 'stale_reconciled')",
            name="telemetry_status_valid",
        ),
        CheckConstraint(
            "duration_ms IS NULL OR duration_ms >= 0",
            name="duration_non_negative",
        ),
        CheckConstraint(
            "total_user_turns >= 0 AND total_assistant_generations >= 0 AND "
            "confirmed_interruptions >= 0 AND temporary_pauses >= 0 AND "
            "recovered_pauses >= 0 AND rag_query_count >= 0 AND "
            "tool_execution_count >= 0 AND error_count >= 0 AND snapshot_seq >= 0",
            name="counts_non_negative",
        ),
        CheckConstraint(
            "char_length(btrim(agent_name_snapshot)) BETWEEN 1 AND 80",
            name="agent_name_length",
        ),
        CheckConstraint(
            "char_length(btrim(voice_id_snapshot)) BETWEEN 1 AND 80",
            name="voice_id_length",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True)
    organization_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    agent_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True), nullable=True)
    user_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    agent_name_snapshot: Mapped[str] = mapped_column(Text, nullable=False)
    voice_id_snapshot: Mapped[str] = mapped_column(Text, nullable=False)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    ready_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    duration_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    status: Mapped[str] = mapped_column(
        Text, nullable=False, server_default="initializing", default="initializing"
    )
    end_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    transcripts_retained: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default="false", default=False
    )
    total_user_turns: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0", default=0)
    total_assistant_generations: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0", default=0)
    confirmed_interruptions: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0", default=0)
    temporary_pauses: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0", default=0)
    recovered_pauses: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0", default=0)
    rag_query_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0", default=0)
    tool_execution_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0", default=0)
    error_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0", default=0)
    telemetry_status: Mapped[str] = mapped_column(
        Text, nullable=False, server_default="partial", default="partial"
    )
    init_metrics: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'::jsonb"), default=dict
    )
    snapshot_seq: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0", default=0)
    is_terminal: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default="false", default=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class VoiceTurn(Base):
    """Logical user turn persisted independently of assistant generations."""

    __tablename__ = "voice_turns"
    __table_args__ = (
        ForeignKeyConstraint(["session_id"], ["voice_sessions.id"], name="fk_voice_turns_session", ondelete="CASCADE"),
        ForeignKeyConstraint(["organization_id"], ["organizations.id"], name="fk_voice_turns_org", ondelete="CASCADE"),
        ForeignKeyConstraint(["agent_id"], ["agents.id"], name="fk_voice_turns_agent", ondelete="SET NULL"),
        UniqueConstraint("session_id", "turn_id", name="uq_voice_turns_session_turn"),
        Index("ix_voice_turns_org_session", "organization_id", "session_id"),
        CheckConstraint("turn_id >= 1", name="turn_id_positive"),
        CheckConstraint(
            "status IN ('pending', 'generated', 'suppressed', 'cancelled', 'abandoned')",
            name="status_valid",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    session_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    organization_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    agent_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True), nullable=True)
    turn_id: Mapped[int] = mapped_column(Integer, nullable=False)
    transcript_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    committed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    status: Mapped[str] = mapped_column(Text, nullable=False, server_default="pending", default="pending")
    resolution_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    timing_metrics: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'::jsonb"), default=dict
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now())


class VoiceGeneration(Base):
    """Assistant response attempt with separate server transmission and browser ack states."""

    __tablename__ = "voice_generations"
    __table_args__ = (
        ForeignKeyConstraint(["session_id"], ["voice_sessions.id"], name="fk_voice_generations_session", ondelete="CASCADE"),
        ForeignKeyConstraint(["organization_id"], ["organizations.id"], name="fk_voice_generations_org", ondelete="CASCADE"),
        ForeignKeyConstraint(["agent_id"], ["agents.id"], name="fk_voice_generations_agent", ondelete="SET NULL"),
        UniqueConstraint("session_id", "generation_id", name="uq_voice_generations_session_gen"),
        Index("ix_voice_generations_org_session", "organization_id", "session_id"),
        Index("ix_voice_generations_org_created", "organization_id", text("created_at DESC")),
        CheckConstraint("generation_id >= 1", name="gen_id_positive"),
        CheckConstraint(
            "generation_type IN ('greeting', 'response', 'tool_continuation', 'regeneration')",
            name="type_valid",
        ),
        CheckConstraint(
            "turn_category IN ('ordinary', 'rag', 'tool', 'mixed', 'greeting')",
            name="category_valid",
        ),
        CheckConstraint(
            "completion_status IN ('pending', 'generating', 'synthesizing', 'transmitting', "
            "'awaiting_playback_ack', 'completed', 'cancelled', 'interrupted', 'failed')",
            name="status_valid",
        ),
        CheckConstraint(
            "server_tx_status IN ('not_started', 'partial', 'completed', 'cancelled')",
            name="server_tx_valid",
        ),
        CheckConstraint(
            "browser_playback_status IN ('not_applicable', 'awaiting_ack', 'confirmed', "
            "'interrupted', 'superseded', 'unavailable')",
            name="playback_valid",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    session_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    organization_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    agent_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True), nullable=True)
    turn_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    generation_id: Mapped[int] = mapped_column(Integer, nullable=False)
    generation_type: Mapped[str] = mapped_column(Text, nullable=False, server_default="response", default="response")
    turn_category: Mapped[str] = mapped_column(Text, nullable=False, server_default="ordinary", default="ordinary")
    response_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    completion_status: Mapped[str] = mapped_column(Text, nullable=False, server_default="pending", default="pending")
    interruption_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    server_tx_status: Mapped[str] = mapped_column(Text, nullable=False, server_default="not_started", default="not_started")
    browser_playback_status: Mapped[str] = mapped_column(
        Text, nullable=False, server_default="not_applicable", default="not_applicable"
    )
    latency_metrics: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'::jsonb"), default=dict
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now())


class VoiceRetrievalEvent(Base):
    """Bounded RAG retrieval metadata (no full document text or embeddings)."""

    __tablename__ = "voice_retrieval_events"
    __table_args__ = (
        ForeignKeyConstraint(["session_id"], ["voice_sessions.id"], name="fk_voice_retrieval_events_session", ondelete="CASCADE"),
        ForeignKeyConstraint(["organization_id"], ["organizations.id"], name="fk_voice_retrieval_events_org", ondelete="CASCADE"),
        ForeignKeyConstraint(["agent_id"], ["agents.id"], name="fk_voice_retrieval_events_agent", ondelete="SET NULL"),
        UniqueConstraint("session_id", "event_key", name="uq_voice_retrieval_session_key"),
        Index("ix_voice_retrieval_org_session", "organization_id", "session_id"),
        CheckConstraint(
            "status IN ('completed', 'skipped', 'cancelled', 'failed', 'timeout')",
            name="status_valid",
        ),
        CheckConstraint("candidate_count >= 0 AND selected_count >= 0", name="counts_non_negative"),
    )

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    session_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    organization_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    agent_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True), nullable=True)
    turn_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    generation_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    event_key: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False)
    strategy: Mapped[str | None] = mapped_column(Text, nullable=True)
    evidence_status: Mapped[str | None] = mapped_column(Text, nullable=True)
    embedding_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    vector_search_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    fts_search_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    fusion_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    total_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    cancel_to_cleanup_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    candidate_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0", default=0)
    selected_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0", default=0)
    sources: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONB, nullable=False, server_default=text("'[]'::jsonb"), default=list
    )
    reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now())


class VoiceToolEvent(Base):
    """Sanitized business tool execution and booking confirmation telemetry."""

    __tablename__ = "voice_tool_events"
    __table_args__ = (
        ForeignKeyConstraint(["session_id"], ["voice_sessions.id"], name="fk_voice_tool_events_session", ondelete="CASCADE"),
        ForeignKeyConstraint(["organization_id"], ["organizations.id"], name="fk_voice_tool_events_org", ondelete="CASCADE"),
        ForeignKeyConstraint(["agent_id"], ["agents.id"], name="fk_voice_tool_events_agent", ondelete="SET NULL"),
        UniqueConstraint("session_id", "execution_id", name="uq_voice_tool_events_session_exec"),
        Index("ix_voice_tool_events_org_session", "organization_id", "session_id"),
        Index("ix_voice_tool_events_org_tool_created", "organization_id", "tool_name", text("created_at DESC")),
        CheckConstraint(
            "execution_status IN ('started', 'completed', 'failed', 'unauthorized', "
            "'confirmation_required', 'confirmation_declined', 'booking_committed', "
            "'idempotent_replay', 'slot_conflict', 'outcome_unknown', 'expired', 'cancelled')",
            name="status_valid",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    session_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    organization_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    agent_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True), nullable=True)
    turn_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    generation_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    execution_id: Mapped[str] = mapped_column(Text, nullable=False)
    tool_name: Mapped[str] = mapped_column(Text, nullable=False)
    execution_status: Mapped[str] = mapped_column(Text, nullable=False)
    confirmation_status: Mapped[str | None] = mapped_column(Text, nullable=True)
    booking_reference: Mapped[str | None] = mapped_column(Text, nullable=True)
    auth_duration_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    execution_duration_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    sanitized_summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    error_code: Mapped[str | None] = mapped_column(Text, nullable=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now())


class VoiceInterruptionEvent(Base):
    """TurnSense interruption candidate and reversible pause/resume diagnostics."""

    __tablename__ = "voice_interruption_events"
    __table_args__ = (
        ForeignKeyConstraint(["session_id"], ["voice_sessions.id"], name="fk_voice_interruption_events_session", ondelete="CASCADE"),
        ForeignKeyConstraint(["organization_id"], ["organizations.id"], name="fk_voice_interruption_events_org", ondelete="CASCADE"),
        ForeignKeyConstraint(["agent_id"], ["agents.id"], name="fk_voice_interruption_events_agent", ondelete="SET NULL"),
        UniqueConstraint("session_id", "candidate_id", name="uq_voice_interruptions_session_cand"),
        Index("ix_voice_interruption_org_session", "organization_id", "session_id"),
        CheckConstraint("candidate_id >= 1", name="cand_positive"),
        CheckConstraint(
            "decision IN ('confirmed', 'rejected', 'recovered', 'pending', 'timeout')",
            name="decision_valid",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    session_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    organization_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    agent_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True), nullable=True)
    candidate_id: Mapped[int] = mapped_column(Integer, nullable=False)
    interrupted_generation_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    decision: Mapped[str] = mapped_column(Text, nullable=False)
    reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    onset_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    pause_requested: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default="false", default=False)
    pause_acknowledged: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default="false", default=False)
    resume_requested: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default="false", default=False)
    resume_acknowledged: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default="false", default=False)
    cancellation_requested: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default="false", default=False)
    playback_cleared: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default="false", default=False)
    candidate_duration_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    cancellation_latency_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    recovery_latency_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    pause_to_resume_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    event_metadata: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSONB, nullable=False, server_default=text("'{}'::jsonb"), default=dict
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now())
