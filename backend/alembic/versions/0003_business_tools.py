"""Create business tool configuration, appointment, and property tables with RLS.

Revision ID: 0003_business_tools
Revises: 0002_documents_and_rag
Create Date: 2026-12-27
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0003_business_tools"
down_revision: str | None = "0002_documents_and_rag"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_NEW_TABLES = (
    "agent_tools",
    "appointment_slots",
    "appointments",
    "properties",
)


def _create_strict_org_agent_policies(table: str) -> None:
    """Create fail-closed RLS policies requiring both verified user and agent scope."""
    owner_and_agent_check = (
        f"agent_id = NULLIF(current_setting('app.current_agent_id', true), '')::uuid "
        f"AND EXISTS ("
        f"    SELECT 1 FROM public.organizations o "
        f"    WHERE o.id = {table}.organization_id "
        f"      AND o.owner_id = NULLIF(current_setting('app.current_user_id', true), '')::uuid"
        f")"
    )
    op.execute(f"ALTER TABLE public.{table} ENABLE ROW LEVEL SECURITY;")
    op.execute(
        f"CREATE POLICY {table}_select_own ON public.{table} "
        f"FOR SELECT USING ({owner_and_agent_check});"
    )
    op.execute(
        f"CREATE POLICY {table}_insert_own ON public.{table} "
        f"FOR INSERT WITH CHECK ({owner_and_agent_check});"
    )
    op.execute(
        f"CREATE POLICY {table}_update_own ON public.{table} "
        f"FOR UPDATE USING ({owner_and_agent_check}) WITH CHECK ({owner_and_agent_check});"
    )
    op.execute(
        f"CREATE POLICY {table}_delete_own ON public.{table} "
        f"FOR DELETE USING ({owner_and_agent_check});"
    )


def upgrade() -> None:
    op.create_table(
        "agent_tools",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("organization_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("agent_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("tool_name", sa.Text(), nullable=False),
        sa.Column(
            "enabled",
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
            "char_length(btrim(tool_name)) BETWEEN 1 AND 80",
            name=op.f("ck_agent_tools_tool_name_length"),
        ),
        sa.ForeignKeyConstraint(
            ["agent_id", "organization_id"],
            ["agents.id", "agents.organization_id"],
            name="fk_agent_tools_agent_org_agents",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_agent_tools")),
        sa.UniqueConstraint("agent_id", "tool_name", name="uq_agent_tools_agent_tool"),
    )
    op.create_index("ix_agent_tools_org_agent", "agent_tools", ["organization_id", "agent_id"])

    op.create_table(
        "appointment_slots",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("organization_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("agent_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("provider_name", sa.Text(), nullable=False),
        sa.Column("service_name", sa.Text(), nullable=False),
        sa.Column("starts_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("ends_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column(
            "is_active",
            sa.Boolean(),
            server_default=sa.text("true"),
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
        sa.CheckConstraint("ends_at > starts_at", name=op.f("ck_appointment_slots_valid_range")),
        sa.CheckConstraint(
            "ends_at - starts_at <= interval '4 hours'",
            name=op.f("ck_appointment_slots_max_duration"),
        ),
        sa.CheckConstraint(
            "char_length(btrim(provider_name)) BETWEEN 1 AND 120",
            name=op.f("ck_appointment_slots_provider_length"),
        ),
        sa.CheckConstraint(
            "char_length(btrim(service_name)) BETWEEN 1 AND 120",
            name=op.f("ck_appointment_slots_service_length"),
        ),
        sa.ForeignKeyConstraint(
            ["agent_id", "organization_id"],
            ["agents.id", "agents.organization_id"],
            name="fk_appointment_slots_agent_org_agents",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_appointment_slots")),
        sa.UniqueConstraint(
            "id", "agent_id", "organization_id", name="uq_appointment_slots_id_agent_org"
        ),
        sa.UniqueConstraint(
            "agent_id", "provider_name", "starts_at", name="uq_appointment_slots_agent_provider_start"
        ),
    )
    op.create_index(
        "ix_appointment_slots_org_agent_start",
        "appointment_slots",
        ["organization_id", "agent_id", "starts_at"],
    )

    op.create_table(
        "appointments",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("organization_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("agent_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("slot_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("customer_name", sa.Text(), nullable=False),
        sa.Column("customer_phone", sa.Text(), nullable=True),
        sa.Column("booking_reference", sa.Text(), nullable=False),
        sa.Column(
            "status",
            sa.Text(),
            server_default=sa.text("'confirmed'"),
            nullable=False,
        ),
        sa.Column("idempotency_key", sa.Text(), nullable=False),
        sa.Column("request_fingerprint", sa.Text(), nullable=False),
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
            "status IN ('confirmed', 'cancelled', 'completed')",
            name=op.f("ck_appointments_status_valid"),
        ),
        sa.CheckConstraint(
            "char_length(btrim(customer_name)) BETWEEN 1 AND 120",
            name=op.f("ck_appointments_customer_name_length"),
        ),
        sa.CheckConstraint(
            "char_length(btrim(booking_reference)) BETWEEN 4 AND 40",
            name=op.f("ck_appointments_booking_ref_length"),
        ),
        sa.CheckConstraint(
            "char_length(btrim(idempotency_key)) BETWEEN 8 AND 128",
            name=op.f("ck_appointments_idempotency_key_length"),
        ),
        sa.CheckConstraint(
            "char_length(request_fingerprint) = 64",
            name=op.f("ck_appointments_fingerprint_length"),
        ),
        sa.ForeignKeyConstraint(
            ["agent_id", "organization_id"],
            ["agents.id", "agents.organization_id"],
            name="fk_appointments_agent_org_agents",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["slot_id", "agent_id", "organization_id"],
            ["appointment_slots.id", "appointment_slots.agent_id", "appointment_slots.organization_id"],
            name="fk_appointments_slot_agent_org_slots",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_appointments")),
        sa.UniqueConstraint("booking_reference", name="uq_appointments_booking_reference"),
        sa.UniqueConstraint("agent_id", "idempotency_key", name="uq_appointments_agent_idempotency"),
    )
    op.create_index("ix_appointments_org_agent", "appointments", ["organization_id", "agent_id"])
    op.create_index(
        "uq_appointments_active_slot",
        "appointments",
        ["slot_id"],
        unique=True,
        postgresql_where=sa.text("status = 'confirmed'"),
    )

    op.create_table(
        "properties",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("organization_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("agent_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("listing_reference", sa.Text(), nullable=False),
        sa.Column("title", sa.Text(), nullable=False),
        sa.Column("property_type", sa.Text(), nullable=False),
        sa.Column("location", sa.Text(), nullable=False),
        sa.Column("city", sa.Text(), nullable=False),
        sa.Column("bedrooms", sa.Integer(), nullable=False),
        sa.Column("bathrooms", sa.Integer(), nullable=False),
        sa.Column("area_sqft", sa.Integer(), nullable=False),
        sa.Column("price_inr", sa.BigInteger(), nullable=False),
        sa.Column("maintenance_inr", sa.Integer(), nullable=True),
        sa.Column("furnishing_status", sa.Text(), nullable=False),
        sa.Column(
            "amenities",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'[]'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "description",
            sa.Text(),
            server_default=sa.text("''"),
            nullable=False,
        ),
        sa.Column(
            "availability_status",
            sa.Text(),
            server_default=sa.text("'available'"),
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
        sa.CheckConstraint("price_inr > 0", name=op.f("ck_properties_price_positive")),
        sa.CheckConstraint(
            "maintenance_inr IS NULL OR maintenance_inr >= 0",
            name=op.f("ck_properties_maintenance_non_negative"),
        ),
        sa.CheckConstraint("area_sqft > 0", name=op.f("ck_properties_area_positive")),
        sa.CheckConstraint(
            "bedrooms >= 0 AND bedrooms <= 20",
            name=op.f("ck_properties_bedrooms_valid"),
        ),
        sa.CheckConstraint(
            "bathrooms >= 0 AND bathrooms <= 20",
            name=op.f("ck_properties_bathrooms_valid"),
        ),
        sa.CheckConstraint(
            "availability_status IN ('available', 'reserved', 'sold', 'unavailable')",
            name=op.f("ck_properties_availability_valid"),
        ),
        sa.CheckConstraint(
            "char_length(btrim(listing_reference)) BETWEEN 2 AND 40",
            name=op.f("ck_properties_listing_ref_length"),
        ),
        sa.CheckConstraint(
            "char_length(btrim(title)) BETWEEN 1 AND 160",
            name=op.f("ck_properties_title_length"),
        ),
        sa.ForeignKeyConstraint(
            ["agent_id", "organization_id"],
            ["agents.id", "agents.organization_id"],
            name="fk_properties_agent_org_agents",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_properties")),
        sa.UniqueConstraint(
            "agent_id", "listing_reference", name="uq_properties_agent_listing_ref"
        ),
    )
    op.create_index(
        "ix_properties_org_agent_avail",
        "properties",
        ["organization_id", "agent_id", "availability_status"],
    )
    op.create_index("ix_properties_agent_city_price", "properties", ["agent_id", "city", "price_inr"])
    op.create_index("ix_properties_agent_bedrooms", "properties", ["agent_id", "bedrooms"])

    # Revoke direct privileges from PUBLIC and Supabase Data API roles; grant to runtime role if present.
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
        _create_strict_org_agent_policies(table)


def downgrade() -> None:
    for table in reversed(_NEW_TABLES):
        op.execute(f"DROP POLICY IF EXISTS {table}_delete_own ON public.{table};")
        op.execute(f"DROP POLICY IF EXISTS {table}_update_own ON public.{table};")
        op.execute(f"DROP POLICY IF EXISTS {table}_insert_own ON public.{table};")
        op.execute(f"DROP POLICY IF EXISTS {table}_select_own ON public.{table};")
    op.drop_index("ix_properties_agent_bedrooms", table_name="properties")
    op.drop_index("ix_properties_agent_city_price", table_name="properties")
    op.drop_index("ix_properties_org_agent_avail", table_name="properties")
    op.drop_table("properties")
    op.drop_index("uq_appointments_active_slot", table_name="appointments")
    op.drop_index("ix_appointments_org_agent", table_name="appointments")
    op.drop_table("appointments")
    op.drop_index("ix_appointment_slots_org_agent_start", table_name="appointment_slots")
    op.drop_table("appointment_slots")
    op.drop_index("ix_agent_tools_org_agent", table_name="agent_tools")
    op.drop_table("agent_tools")
