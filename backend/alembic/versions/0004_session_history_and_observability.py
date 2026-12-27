"""Create voice session history and observability tables with RLS.

Revision ID: 0004_session_history
Revises: 0003_business_tools
Create Date: 2026-12-27
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0004_session_history"
down_revision: str | None = "0003_business_tools"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_NEW_TABLES = (
    "voice_sessions",
    "voice_turns",
    "voice_generations",
    "voice_retrieval_events",
    "voice_tool_events",
    "voice_interruption_events",
)


def _create_org_owner_policies(table: str) -> None:
    """Create fail-closed RLS policies scoped to the verified organization owner."""
    owner_check = (
        f"EXISTS ("
        f"    SELECT 1 FROM public.organizations o "
        f"    WHERE o.id = {table}.organization_id "
        f"      AND o.owner_id = NULLIF(current_setting('app.current_user_id', true), '')::uuid"
        f")"
    )
    op.execute(f"ALTER TABLE public.{table} ENABLE ROW LEVEL SECURITY;")
    op.execute(
        f"CREATE POLICY {table}_select_own ON public.{table} "
        f"FOR SELECT USING ({owner_check});"
    )
    op.execute(
        f"CREATE POLICY {table}_insert_own ON public.{table} "
        f"FOR INSERT WITH CHECK ({owner_check});"
    )
    op.execute(
        f"CREATE POLICY {table}_update_own ON public.{table} "
        f"FOR UPDATE USING ({owner_check}) WITH CHECK ({owner_check});"
    )
    op.execute(
        f"CREATE POLICY {table}_delete_own ON public.{table} "
        f"FOR DELETE USING ({owner_check});"
    )


def upgrade() -> None:
    op.create_table(
        "voice_sessions",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("organization_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("agent_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("user_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("agent_name_snapshot", sa.Text(), nullable=False),
        sa.Column("voice_id_snapshot", sa.Text(), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("ready_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("ended_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("duration_ms", sa.Integer(), nullable=True),
        sa.Column(
            "status",
            sa.Text(),
            server_default=sa.text("'initializing'"),
            nullable=False,
        ),
        sa.Column("end_reason", sa.Text(), nullable=True),
        sa.Column(
            "transcripts_retained",
            sa.Boolean(),
            server_default=sa.text("false"),
            nullable=False,
        ),
        sa.Column(
            "total_user_turns",
            sa.Integer(),
            server_default=sa.text("0"),
            nullable=False,
        ),
        sa.Column(
            "total_assistant_generations",
            sa.Integer(),
            server_default=sa.text("0"),
            nullable=False,
        ),
        sa.Column(
            "confirmed_interruptions",
            sa.Integer(),
            server_default=sa.text("0"),
            nullable=False,
        ),
        sa.Column(
            "temporary_pauses",
            sa.Integer(),
            server_default=sa.text("0"),
            nullable=False,
        ),
        sa.Column(
            "recovered_pauses",
            sa.Integer(),
            server_default=sa.text("0"),
            nullable=False,
        ),
        sa.Column(
            "rag_query_count",
            sa.Integer(),
            server_default=sa.text("0"),
            nullable=False,
        ),
        sa.Column(
            "tool_execution_count",
            sa.Integer(),
            server_default=sa.text("0"),
            nullable=False,
        ),
        sa.Column(
            "error_count",
            sa.Integer(),
            server_default=sa.text("0"),
            nullable=False,
        ),
        sa.Column(
            "telemetry_status",
            sa.Text(),
            server_default=sa.text("'partial'"),
            nullable=False,
        ),
        sa.Column(
            "init_metrics",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "snapshot_seq",
            sa.Integer(),
            server_default=sa.text("0"),
            nullable=False,
        ),
        sa.Column(
            "is_terminal",
            sa.Boolean(),
            server_default=sa.text("false"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "status IN ('initializing', 'active', 'completed', 'disconnected', "
            "'timed_out', 'failed', 'server_interrupted')",
            name=op.f("ck_voice_sessions_status_valid"),
        ),
        sa.CheckConstraint(
            "telemetry_status IN ('complete', 'partial', 'degraded', 'stale_reconciled')",
            name=op.f("ck_voice_sessions_telemetry_status_valid"),
        ),
        sa.CheckConstraint(
            "duration_ms IS NULL OR duration_ms >= 0",
            name=op.f("ck_voice_sessions_duration_non_negative"),
        ),
        sa.CheckConstraint(
            "total_user_turns >= 0 AND total_assistant_generations >= 0 AND "
            "confirmed_interruptions >= 0 AND temporary_pauses >= 0 AND "
            "recovered_pauses >= 0 AND rag_query_count >= 0 AND "
            "tool_execution_count >= 0 AND error_count >= 0 AND snapshot_seq >= 0",
            name=op.f("ck_voice_sessions_counts_non_negative"),
        ),
        sa.CheckConstraint(
            "char_length(btrim(agent_name_snapshot)) BETWEEN 1 AND 80",
            name=op.f("ck_voice_sessions_agent_name_length"),
        ),
        sa.CheckConstraint(
            "char_length(btrim(voice_id_snapshot)) BETWEEN 1 AND 80",
            name=op.f("ck_voice_sessions_voice_id_length"),
        ),
        sa.ForeignKeyConstraint(
            ["organization_id"],
            ["organizations.id"],
            name="fk_voice_sessions_org_organizations",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["agent_id"],
            ["agents.id"],
            name="fk_voice_sessions_agent_agents",
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_voice_sessions")),
    )
    op.create_index(
        "ix_voice_sessions_org_started",
        "voice_sessions",
        ["organization_id", sa.text("started_at DESC"), sa.text("id DESC")],
    )
    op.create_index(
        "ix_voice_sessions_org_agent_started",
        "voice_sessions",
        ["organization_id", "agent_id", sa.text("started_at DESC")],
    )
    op.create_index(
        "ix_voice_sessions_org_status",
        "voice_sessions",
        ["organization_id", "status"],
    )
    op.create_index(
        "ix_voice_sessions_stale_active",
        "voice_sessions",
        ["is_terminal", "updated_at"],
        postgresql_where=sa.text("is_terminal = false"),
    )

    op.create_table(
        "voice_turns",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("session_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("organization_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("agent_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("turn_id", sa.Integer(), nullable=False),
        sa.Column("transcript_text", sa.Text(), nullable=True),
        sa.Column("committed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "status",
            sa.Text(),
            server_default=sa.text("'pending'"),
            nullable=False,
        ),
        sa.Column("resolution_reason", sa.Text(), nullable=True),
        sa.Column(
            "timing_metrics",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint("turn_id >= 1", name=op.f("ck_voice_turns_turn_id_positive")),
        sa.CheckConstraint(
            "status IN ('pending', 'generated', 'suppressed', 'cancelled', 'abandoned')",
            name=op.f("ck_voice_turns_status_valid"),
        ),
        sa.ForeignKeyConstraint(
            ["session_id"],
            ["voice_sessions.id"],
            name="fk_voice_turns_session",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["organization_id"],
            ["organizations.id"],
            name="fk_voice_turns_org",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["agent_id"],
            ["agents.id"],
            name="fk_voice_turns_agent",
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_voice_turns")),
        sa.UniqueConstraint("session_id", "turn_id", name="uq_voice_turns_session_turn"),
    )
    op.create_index("ix_voice_turns_org_session", "voice_turns", ["organization_id", "session_id"])

    op.create_table(
        "voice_generations",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("session_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("organization_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("agent_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("turn_id", sa.Integer(), nullable=True),
        sa.Column("generation_id", sa.Integer(), nullable=False),
        sa.Column(
            "generation_type",
            sa.Text(),
            server_default=sa.text("'response'"),
            nullable=False,
        ),
        sa.Column(
            "turn_category",
            sa.Text(),
            server_default=sa.text("'ordinary'"),
            nullable=False,
        ),
        sa.Column("response_text", sa.Text(), nullable=True),
        sa.Column(
            "completion_status",
            sa.Text(),
            server_default=sa.text("'pending'"),
            nullable=False,
        ),
        sa.Column("interruption_reason", sa.Text(), nullable=True),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "server_tx_status",
            sa.Text(),
            server_default=sa.text("'not_started'"),
            nullable=False,
        ),
        sa.Column(
            "browser_playback_status",
            sa.Text(),
            server_default=sa.text("'not_applicable'"),
            nullable=False,
        ),
        sa.Column(
            "latency_metrics",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "generation_id >= 1",
            name=op.f("ck_voice_generations_gen_id_positive"),
        ),
        sa.CheckConstraint(
            "generation_type IN ('greeting', 'response', 'tool_continuation', 'regeneration')",
            name=op.f("ck_voice_generations_type_valid"),
        ),
        sa.CheckConstraint(
            "turn_category IN ('ordinary', 'rag', 'tool', 'mixed', 'greeting')",
            name=op.f("ck_voice_generations_category_valid"),
        ),
        sa.CheckConstraint(
            "completion_status IN ('pending', 'generating', 'synthesizing', 'transmitting', "
            "'awaiting_playback_ack', 'completed', 'cancelled', 'interrupted', 'failed')",
            name=op.f("ck_voice_generations_status_valid"),
        ),
        sa.CheckConstraint(
            "server_tx_status IN ('not_started', 'partial', 'completed', 'cancelled')",
            name=op.f("ck_voice_generations_server_tx_valid"),
        ),
        sa.CheckConstraint(
            "browser_playback_status IN ('not_applicable', 'awaiting_ack', 'confirmed', "
            "'interrupted', 'superseded', 'unavailable')",
            name=op.f("ck_voice_generations_playback_valid"),
        ),
        sa.ForeignKeyConstraint(
            ["session_id"],
            ["voice_sessions.id"],
            name="fk_voice_generations_session",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["organization_id"],
            ["organizations.id"],
            name="fk_voice_generations_org",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["agent_id"],
            ["agents.id"],
            name="fk_voice_generations_agent",
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_voice_generations")),
        sa.UniqueConstraint(
            "session_id", "generation_id", name="uq_voice_generations_session_gen"
        ),
    )
    op.create_index(
        "ix_voice_generations_org_session",
        "voice_generations",
        ["organization_id", "session_id"],
    )
    op.create_index(
        "ix_voice_generations_org_created",
        "voice_generations",
        ["organization_id", sa.text("created_at DESC")],
    )

    op.create_table(
        "voice_retrieval_events",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("session_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("organization_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("agent_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("turn_id", sa.Integer(), nullable=True),
        sa.Column("generation_id", sa.Integer(), nullable=True),
        sa.Column("event_key", sa.Text(), nullable=False),
        sa.Column("status", sa.Text(), nullable=False),
        sa.Column("strategy", sa.Text(), nullable=True),
        sa.Column("evidence_status", sa.Text(), nullable=True),
        sa.Column("embedding_ms", sa.Float(), nullable=True),
        sa.Column("vector_search_ms", sa.Float(), nullable=True),
        sa.Column("fts_search_ms", sa.Float(), nullable=True),
        sa.Column("fusion_ms", sa.Float(), nullable=True),
        sa.Column("total_ms", sa.Float(), nullable=True),
        sa.Column("cancel_to_cleanup_ms", sa.Float(), nullable=True),
        sa.Column(
            "candidate_count",
            sa.Integer(),
            server_default=sa.text("0"),
            nullable=False,
        ),
        sa.Column(
            "selected_count",
            sa.Integer(),
            server_default=sa.text("0"),
            nullable=False,
        ),
        sa.Column(
            "sources",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'[]'::jsonb"),
            nullable=False,
        ),
        sa.Column("reason", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "status IN ('completed', 'skipped', 'cancelled', 'failed', 'timeout')",
            name=op.f("ck_voice_retrieval_events_status_valid"),
        ),
        sa.CheckConstraint(
            "candidate_count >= 0 AND selected_count >= 0",
            name=op.f("ck_voice_retrieval_events_counts_non_negative"),
        ),
        sa.ForeignKeyConstraint(
            ["session_id"],
            ["voice_sessions.id"],
            name="fk_voice_retrieval_events_session",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["organization_id"],
            ["organizations.id"],
            name="fk_voice_retrieval_events_org",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["agent_id"],
            ["agents.id"],
            name="fk_voice_retrieval_events_agent",
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_voice_retrieval_events")),
        sa.UniqueConstraint(
            "session_id", "event_key", name="uq_voice_retrieval_session_key"
        ),
    )
    op.create_index(
        "ix_voice_retrieval_org_session",
        "voice_retrieval_events",
        ["organization_id", "session_id"],
    )

    op.create_table(
        "voice_tool_events",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("session_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("organization_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("agent_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("turn_id", sa.Integer(), nullable=True),
        sa.Column("generation_id", sa.Integer(), nullable=True),
        sa.Column("execution_id", sa.Text(), nullable=False),
        sa.Column("tool_name", sa.Text(), nullable=False),
        sa.Column("execution_status", sa.Text(), nullable=False),
        sa.Column("confirmation_status", sa.Text(), nullable=True),
        sa.Column("booking_reference", sa.Text(), nullable=True),
        sa.Column("auth_duration_ms", sa.Float(), nullable=True),
        sa.Column("execution_duration_ms", sa.Float(), nullable=True),
        sa.Column("sanitized_summary", sa.Text(), nullable=True),
        sa.Column("error_code", sa.Text(), nullable=True),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "execution_status IN ('started', 'completed', 'failed', 'unauthorized', "
            "'confirmation_required', 'confirmation_declined', 'booking_committed', "
            "'idempotent_replay', 'slot_conflict', 'outcome_unknown', 'expired', 'cancelled')",
            name=op.f("ck_voice_tool_events_status_valid"),
        ),
        sa.ForeignKeyConstraint(
            ["session_id"],
            ["voice_sessions.id"],
            name="fk_voice_tool_events_session",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["organization_id"],
            ["organizations.id"],
            name="fk_voice_tool_events_org",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["agent_id"],
            ["agents.id"],
            name="fk_voice_tool_events_agent",
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_voice_tool_events")),
        sa.UniqueConstraint(
            "session_id", "execution_id", name="uq_voice_tool_events_session_exec"
        ),
    )
    op.create_index(
        "ix_voice_tool_events_org_session",
        "voice_tool_events",
        ["organization_id", "session_id"],
    )
    op.create_index(
        "ix_voice_tool_events_org_tool_created",
        "voice_tool_events",
        ["organization_id", "tool_name", sa.text("created_at DESC")],
    )

    op.create_table(
        "voice_interruption_events",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("session_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("organization_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("agent_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("candidate_id", sa.Integer(), nullable=False),
        sa.Column("interrupted_generation_id", sa.Integer(), nullable=True),
        sa.Column("decision", sa.Text(), nullable=False),
        sa.Column("reason", sa.Text(), nullable=True),
        sa.Column("onset_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "pause_requested",
            sa.Boolean(),
            server_default=sa.text("false"),
            nullable=False,
        ),
        sa.Column(
            "pause_acknowledged",
            sa.Boolean(),
            server_default=sa.text("false"),
            nullable=False,
        ),
        sa.Column(
            "resume_requested",
            sa.Boolean(),
            server_default=sa.text("false"),
            nullable=False,
        ),
        sa.Column(
            "resume_acknowledged",
            sa.Boolean(),
            server_default=sa.text("false"),
            nullable=False,
        ),
        sa.Column(
            "cancellation_requested",
            sa.Boolean(),
            server_default=sa.text("false"),
            nullable=False,
        ),
        sa.Column(
            "playback_cleared",
            sa.Boolean(),
            server_default=sa.text("false"),
            nullable=False,
        ),
        sa.Column("candidate_duration_ms", sa.Float(), nullable=True),
        sa.Column("cancellation_latency_ms", sa.Float(), nullable=True),
        sa.Column("recovery_latency_ms", sa.Float(), nullable=True),
        sa.Column("pause_to_resume_ms", sa.Float(), nullable=True),
        sa.Column(
            "metadata",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "candidate_id >= 1",
            name=op.f("ck_voice_interruption_events_cand_positive"),
        ),
        sa.CheckConstraint(
            "decision IN ('confirmed', 'rejected', 'recovered', 'pending', 'timeout')",
            name=op.f("ck_voice_interruption_events_decision_valid"),
        ),
        sa.ForeignKeyConstraint(
            ["session_id"],
            ["voice_sessions.id"],
            name="fk_voice_interruption_events_session",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["organization_id"],
            ["organizations.id"],
            name="fk_voice_interruption_events_org",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["agent_id"],
            ["agents.id"],
            name="fk_voice_interruption_events_agent",
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_voice_interruption_events")),
        sa.UniqueConstraint(
            "session_id", "candidate_id", name="uq_voice_interruptions_session_cand"
        ),
    )
    op.create_index(
        "ix_voice_interruption_org_session",
        "voice_interruption_events",
        ["organization_id", "session_id"],
    )

    table_list = ", ".join(f"public.{t}" for t in _NEW_TABLES)
    op.execute(
        f"""
        DO $$
        BEGIN
            REVOKE ALL ON TABLE {table_list} FROM PUBLIC;
            IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'anon') THEN
                REVOKE ALL ON TABLE {table_list} FROM anon;
            END IF;
            IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'authenticated') THEN
                REVOKE ALL ON TABLE {table_list} FROM authenticated;
            END IF;
            IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'aerovoice_runtime') THEN
                GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE {table_list} TO aerovoice_runtime;
            END IF;
        END $$;
        """
    )

    for table in _NEW_TABLES:
        _create_org_owner_policies(table)


def downgrade() -> None:
    for table in reversed(_NEW_TABLES):
        op.execute(f"DROP POLICY IF EXISTS {table}_delete_own ON public.{table};")
        op.execute(f"DROP POLICY IF EXISTS {table}_update_own ON public.{table};")
        op.execute(f"DROP POLICY IF EXISTS {table}_insert_own ON public.{table};")
        op.execute(f"DROP POLICY IF EXISTS {table}_select_own ON public.{table};")

    op.drop_index("ix_voice_interruption_org_session", table_name="voice_interruption_events")
    op.drop_table("voice_interruption_events")
    op.drop_index("ix_voice_tool_events_org_tool_created", table_name="voice_tool_events")
    op.drop_index("ix_voice_tool_events_org_session", table_name="voice_tool_events")
    op.drop_table("voice_tool_events")
    op.drop_index("ix_voice_retrieval_org_session", table_name="voice_retrieval_events")
    op.drop_table("voice_retrieval_events")
    op.drop_index("ix_voice_generations_org_created", table_name="voice_generations")
    op.drop_index("ix_voice_generations_org_session", table_name="voice_generations")
    op.drop_table("voice_generations")
    op.drop_index("ix_voice_turns_org_session", table_name="voice_turns")
    op.drop_table("voice_turns")
    op.drop_index("ix_voice_sessions_stale_active", table_name="voice_sessions")
    op.drop_index("ix_voice_sessions_org_status", table_name="voice_sessions")
    op.drop_index("ix_voice_sessions_org_agent_started", table_name="voice_sessions")
    op.drop_index("ix_voice_sessions_org_started", table_name="voice_sessions")
    op.drop_table("voice_sessions")
