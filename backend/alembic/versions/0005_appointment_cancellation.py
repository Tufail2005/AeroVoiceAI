"""Add cancellation audit and idempotency fields to appointments.

Revision ID: 0005_appointment_cancellation
Revises: 0004_session_history
Create Date: 2026-12-28
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0005_appointment_cancellation"
down_revision: str | None = "0004_session_history"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "appointments",
        sa.Column("cancelled_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "appointments",
        sa.Column("cancelled_reason", sa.Text(), nullable=True),
    )
    op.add_column(
        "appointments",
        sa.Column("cancelled_by", postgresql.UUID(as_uuid=True), nullable=True),
    )
    op.add_column(
        "appointments",
        sa.Column("cancellation_idempotency_key", sa.Text(), nullable=True),
    )
    op.create_index(
        "uq_appointments_agent_cancel_idempotency",
        "appointments",
        ["agent_id", "cancellation_idempotency_key"],
        unique=True,
        postgresql_where=sa.text("cancellation_idempotency_key IS NOT NULL"),
    )


def downgrade() -> None:
    op.drop_index("uq_appointments_agent_cancel_idempotency", table_name="appointments")
    op.drop_column("appointments", "cancellation_idempotency_key")
    op.drop_column("appointments", "cancelled_by")
    op.drop_column("appointments", "cancelled_reason")
    op.drop_column("appointments", "cancelled_at")
