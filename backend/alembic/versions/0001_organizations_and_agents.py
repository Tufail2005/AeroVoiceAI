"""Create organizations and agents tables with RLS policies and least-privilege grants.

Revision ID: 0001_organizations_and_agents
Revises:
Create Date: 2026-12-26
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0001_organizations_and_agents"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "organizations",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("owner_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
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
            "char_length(btrim(name)) BETWEEN 1 AND 120",
            name=op.f("ck_organizations_name_length"),
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_organizations")),
        sa.UniqueConstraint("owner_id", name="uq_organizations_owner_id"),
    )

    op.create_table(
        "agents",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("organization_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("system_prompt", sa.Text(), nullable=False),
        sa.Column("greeting_message", sa.Text(), nullable=True),
        sa.Column("voice_id", sa.Text(), nullable=False),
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
        sa.CheckConstraint(
            "char_length(btrim(name)) BETWEEN 1 AND 80",
            name=op.f("ck_agents_name_length"),
        ),
        sa.CheckConstraint(
            "char_length(btrim(system_prompt)) BETWEEN 1 AND 4000",
            name=op.f("ck_agents_system_prompt_length"),
        ),
        sa.CheckConstraint(
            "greeting_message IS NULL OR char_length(greeting_message) <= 300",
            name=op.f("ck_agents_greeting_length"),
        ),
        sa.ForeignKeyConstraint(
            ["organization_id"],
            ["organizations.id"],
            name=op.f("fk_agents_organization_id_organizations"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_agents")),
    )
    op.create_index("ix_agents_organization_id", "agents", ["organization_id"], unique=False)
    op.create_index(
        "ix_agents_org_active", "agents", ["organization_id", "is_active"], unique=False
    )

    # Link organizations.owner_id to auth.users(id) only when Supabase's auth schema exists.
    op.execute(
        """
        DO $$
        BEGIN
            IF EXISTS (
                SELECT 1
                FROM information_schema.tables
                WHERE table_schema = 'auth' AND table_name = 'users'
            ) AND NOT EXISTS (
                SELECT 1
                FROM pg_constraint
                WHERE conname = 'fk_organizations_owner_id_auth_users'
            ) THEN
                ALTER TABLE public.organizations
                    ADD CONSTRAINT fk_organizations_owner_id_auth_users
                    FOREIGN KEY (owner_id) REFERENCES auth.users(id) ON DELETE CASCADE;
            END IF;
        END $$;
        """
    )

    # Enable Row Level Security (defense-in-depth alongside application checks).
    op.execute("ALTER TABLE public.organizations ENABLE ROW LEVEL SECURITY;")
    op.execute("ALTER TABLE public.agents ENABLE ROW LEVEL SECURITY;")

    # Revoke direct table privileges from public and Supabase Data API roles so
    # browser clients cannot bypass FastAPI authorization.
    op.execute(
        """
        DO $$
        BEGIN
            REVOKE ALL ON TABLE public.organizations, public.agents FROM PUBLIC;
            IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'anon') THEN
                REVOKE ALL ON TABLE public.organizations, public.agents FROM anon;
            END IF;
            IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'authenticated') THEN
                REVOKE ALL ON TABLE public.organizations, public.agents FROM authenticated;
            END IF;
        END $$;
        """
    )

    # Organizations RLS policies scoped strictly to transaction-local verified user UUID.
    # Missing or empty app.current_user_id evaluates to NULL and fails closed.
    op.execute(
        """
        CREATE POLICY organizations_select_own ON public.organizations
            FOR SELECT
            USING (owner_id = NULLIF(current_setting('app.current_user_id', true), '')::uuid);
        """
    )
    op.execute(
        """
        CREATE POLICY organizations_insert_own ON public.organizations
            FOR INSERT
            WITH CHECK (owner_id = NULLIF(current_setting('app.current_user_id', true), '')::uuid);
        """
    )
    op.execute(
        """
        CREATE POLICY organizations_update_own ON public.organizations
            FOR UPDATE
            USING (owner_id = NULLIF(current_setting('app.current_user_id', true), '')::uuid)
            WITH CHECK (owner_id = NULLIF(current_setting('app.current_user_id', true), '')::uuid);
        """
    )
    op.execute(
        """
        CREATE POLICY organizations_delete_own ON public.organizations
            FOR DELETE
            USING (owner_id = NULLIF(current_setting('app.current_user_id', true), '')::uuid);
        """
    )

    # Agents RLS policies scoped to organizations owned by the verified user UUID.
    op.execute(
        """
        CREATE POLICY agents_select_own ON public.agents
            FOR SELECT
            USING (
                EXISTS (
                    SELECT 1 FROM public.organizations o
                    WHERE o.id = agents.organization_id
                      AND o.owner_id = NULLIF(current_setting('app.current_user_id', true), '')::uuid
                )
            );
        """
    )
    op.execute(
        """
        CREATE POLICY agents_insert_own ON public.agents
            FOR INSERT
            WITH CHECK (
                EXISTS (
                    SELECT 1 FROM public.organizations o
                    WHERE o.id = agents.organization_id
                      AND o.owner_id = NULLIF(current_setting('app.current_user_id', true), '')::uuid
                )
            );
        """
    )
    op.execute(
        """
        CREATE POLICY agents_update_own ON public.agents
            FOR UPDATE
            USING (
                EXISTS (
                    SELECT 1 FROM public.organizations o
                    WHERE o.id = agents.organization_id
                      AND o.owner_id = NULLIF(current_setting('app.current_user_id', true), '')::uuid
                )
            )
            WITH CHECK (
                EXISTS (
                    SELECT 1 FROM public.organizations o
                    WHERE o.id = agents.organization_id
                      AND o.owner_id = NULLIF(current_setting('app.current_user_id', true), '')::uuid
                )
            );
        """
    )
    op.execute(
        """
        CREATE POLICY agents_delete_own ON public.agents
            FOR DELETE
            USING (
                EXISTS (
                    SELECT 1 FROM public.organizations o
                    WHERE o.id = agents.organization_id
                      AND o.owner_id = NULLIF(current_setting('app.current_user_id', true), '')::uuid
                )
            );
        """
    )


def downgrade() -> None:
    op.execute("DROP POLICY IF EXISTS agents_delete_own ON public.agents;")
    op.execute("DROP POLICY IF EXISTS agents_update_own ON public.agents;")
    op.execute("DROP POLICY IF EXISTS agents_insert_own ON public.agents;")
    op.execute("DROP POLICY IF EXISTS agents_select_own ON public.agents;")
    op.execute("DROP POLICY IF EXISTS organizations_delete_own ON public.organizations;")
    op.execute("DROP POLICY IF EXISTS organizations_update_own ON public.organizations;")
    op.execute("DROP POLICY IF EXISTS organizations_insert_own ON public.organizations;")
    op.execute("DROP POLICY IF EXISTS organizations_select_own ON public.organizations;")
    op.drop_index("ix_agents_org_active", table_name="agents")
    op.drop_index("ix_agents_organization_id", table_name="agents")
    op.drop_table("agents")
    op.drop_table("organizations")
