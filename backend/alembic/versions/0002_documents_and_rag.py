"""Create documents and document_chunks tables with pgvector, FTS, and RLS.

Revision ID: 0002_documents_and_rag
Revises: 0001_organizations_and_agents
Create Date: 2026-12-26
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects import postgresql

revision: str = "0002_documents_and_rag"
down_revision: str | None = "0001_organizations_and_agents"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # Enable pgvector extension (shared extension; never dropped on downgrade).
    op.execute("CREATE EXTENSION IF NOT EXISTS vector;")

    # Enable composite foreign key from documents -> agents(id, organization_id).
    op.create_unique_constraint(
        "uq_agents_id_org", "agents", ["id", "organization_id"]
    )

    op.create_table(
        "documents",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("organization_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("agent_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("uploaded_by", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("original_filename", sa.Text(), nullable=False),
        sa.Column("display_title", sa.Text(), nullable=False),
        sa.Column("storage_path", sa.Text(), nullable=False),
        sa.Column("content_type", sa.Text(), nullable=False),
        sa.Column("file_size_bytes", sa.Integer(), nullable=False),
        sa.Column("content_sha256", sa.Text(), nullable=False),
        sa.Column(
            "status",
            sa.Text(),
            server_default=sa.text("'pending'"),
            nullable=False,
        ),
        sa.Column("page_count", sa.Integer(), nullable=True),
        sa.Column(
            "chunk_count",
            sa.Integer(),
            server_default=sa.text("0"),
            nullable=False,
        ),
        sa.Column("failure_code", sa.Text(), nullable=True),
        sa.Column("sanitized_failure_message", sa.Text(), nullable=True),
        sa.Column("processing_started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("processed_at", sa.DateTime(timezone=True), nullable=True),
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
            "status IN ('pending', 'processing', 'ready', 'failed', 'deleting')",
            name=op.f("ck_documents_status_valid"),
        ),
        sa.CheckConstraint(
            "content_type IN ('application/pdf', 'text/plain')",
            name=op.f("ck_documents_content_type_valid"),
        ),
        sa.CheckConstraint(
            "file_size_bytes > 0",
            name=op.f("ck_documents_file_size_positive"),
        ),
        sa.CheckConstraint(
            "char_length(content_sha256) = 64",
            name=op.f("ck_documents_sha256_length"),
        ),
        sa.CheckConstraint(
            "char_length(btrim(original_filename)) BETWEEN 1 AND 255",
            name=op.f("ck_documents_filename_length"),
        ),
        sa.CheckConstraint(
            "char_length(btrim(display_title)) BETWEEN 1 AND 200",
            name=op.f("ck_documents_display_title_length"),
        ),
        sa.CheckConstraint(
            "chunk_count >= 0",
            name=op.f("ck_documents_chunk_count_non_negative"),
        ),
        sa.CheckConstraint(
            "page_count IS NULL OR page_count >= 0",
            name=op.f("ck_documents_page_count_non_negative"),
        ),
        sa.ForeignKeyConstraint(
            ["agent_id", "organization_id"],
            ["agents.id", "agents.organization_id"],
            name="fk_documents_agent_org_agents",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_documents")),
        sa.UniqueConstraint("storage_path", name=op.f("uq_documents_storage_path")),
        sa.UniqueConstraint(
            "id", "agent_id", "organization_id", name="uq_documents_id_agent_org"
        ),
    )
    op.create_index(
        "ix_documents_org_agent", "documents", ["organization_id", "agent_id"]
    )
    op.create_index("ix_documents_agent_status", "documents", ["agent_id", "status"])
    op.create_index(
        "uq_documents_agent_sha256_active",
        "documents",
        ["agent_id", "content_sha256"],
        unique=True,
        postgresql_where=sa.text("status <> 'deleting'"),
    )

    op.create_table(
        "document_chunks",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("document_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("organization_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("agent_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("embedding", Vector(768), nullable=False),
        sa.Column("search_vector", postgresql.TSVECTOR(), nullable=True),
        sa.Column("page_start", sa.Integer(), nullable=True),
        sa.Column("page_end", sa.Integer(), nullable=True),
        sa.Column("section_title", sa.Text(), nullable=True),
        sa.Column(
            "chunk_type",
            sa.Text(),
            server_default=sa.text("'text'"),
            nullable=False,
        ),
        sa.Column("token_count", sa.Integer(), nullable=False),
        sa.Column(
            "metadata",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column("embedding_model", sa.Text(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "chunk_index >= 0",
            name=op.f("ck_document_chunks_chunk_index_non_negative"),
        ),
        sa.CheckConstraint(
            "token_count >= 0",
            name=op.f("ck_document_chunks_token_count_non_negative"),
        ),
        sa.CheckConstraint(
            "page_start IS NULL OR page_start >= 1",
            name=op.f("ck_document_chunks_page_start_positive"),
        ),
        sa.CheckConstraint(
            "page_end IS NULL OR page_start IS NULL OR page_end >= page_start",
            name=op.f("ck_document_chunks_page_range_valid"),
        ),
        sa.ForeignKeyConstraint(
            ["document_id", "agent_id", "organization_id"],
            ["documents.id", "documents.agent_id", "documents.organization_id"],
            name="fk_chunks_doc_agent_org_documents",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_document_chunks")),
        sa.UniqueConstraint(
            "document_id", "chunk_index", name="uq_document_chunks_doc_idx"
        ),
    )
    op.create_index(
        "ix_document_chunks_org_agent",
        "document_chunks",
        ["organization_id", "agent_id"],
    )
    op.create_index(
        "ix_document_chunks_document_id", "document_chunks", ["document_id"]
    )
    op.create_index(
        "ix_document_chunks_search_vector",
        "document_chunks",
        ["search_vector"],
        postgresql_using="gin",
    )

    # Keep search_vector synchronized deterministically on insert/update.
    # Weighted English vector (section title = A, content = B) plus simple tokens
    # for numbers, currency figures, and abbreviations.
    op.execute(
        """
        CREATE OR REPLACE FUNCTION public.update_document_chunk_search_vector()
        RETURNS trigger
        LANGUAGE plpgsql
        AS $$
        BEGIN
            NEW.search_vector :=
                setweight(to_tsvector('english', coalesce(NEW.section_title, '')), 'A') ||
                setweight(to_tsvector('english', coalesce(NEW.content, '')), 'B') ||
                setweight(to_tsvector('simple', coalesce(NEW.content, '')), 'C');
            RETURN NEW;
        END;
        $$;
        """
    )
    op.execute(
        """
        CREATE TRIGGER trg_document_chunks_search_vector
            BEFORE INSERT OR UPDATE OF content, section_title
            ON public.document_chunks
            FOR EACH ROW
            EXECUTE FUNCTION public.update_document_chunk_search_vector();
        """
    )

    # Enable Row Level Security on both tables.
    op.execute("ALTER TABLE public.documents ENABLE ROW LEVEL SECURITY;")
    op.execute("ALTER TABLE public.document_chunks ENABLE ROW LEVEL SECURITY;")

    # Revoke direct privileges from PUBLIC and Supabase Data API roles.
    op.execute(
        """
        DO $$
        BEGIN
            REVOKE ALL ON TABLE public.documents, public.document_chunks FROM PUBLIC;
            IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'anon') THEN
                REVOKE ALL ON TABLE public.documents, public.document_chunks FROM anon;
            END IF;
            IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'authenticated') THEN
                REVOKE ALL ON TABLE public.documents, public.document_chunks FROM authenticated;
            END IF;
        END $$;
        """
    )

    # RLS policies for documents (strictly scoped to verified org owner).
    op.execute(
        """
        CREATE POLICY documents_select_own ON public.documents
            FOR SELECT
            USING (
                EXISTS (
                    SELECT 1 FROM public.organizations o
                    WHERE o.id = documents.organization_id
                      AND o.owner_id = NULLIF(current_setting('app.current_user_id', true), '')::uuid
                )
            );
        """
    )
    op.execute(
        """
        CREATE POLICY documents_insert_own ON public.documents
            FOR INSERT
            WITH CHECK (
                uploaded_by = NULLIF(current_setting('app.current_user_id', true), '')::uuid
                AND EXISTS (
                    SELECT 1 FROM public.organizations o
                    WHERE o.id = documents.organization_id
                      AND o.owner_id = NULLIF(current_setting('app.current_user_id', true), '')::uuid
                )
            );
        """
    )
    op.execute(
        """
        CREATE POLICY documents_update_own ON public.documents
            FOR UPDATE
            USING (
                EXISTS (
                    SELECT 1 FROM public.organizations o
                    WHERE o.id = documents.organization_id
                      AND o.owner_id = NULLIF(current_setting('app.current_user_id', true), '')::uuid
                )
            )
            WITH CHECK (
                EXISTS (
                    SELECT 1 FROM public.organizations o
                    WHERE o.id = documents.organization_id
                      AND o.owner_id = NULLIF(current_setting('app.current_user_id', true), '')::uuid
                )
            );
        """
    )
    op.execute(
        """
        CREATE POLICY documents_delete_own ON public.documents
            FOR DELETE
            USING (
                EXISTS (
                    SELECT 1 FROM public.organizations o
                    WHERE o.id = documents.organization_id
                      AND o.owner_id = NULLIF(current_setting('app.current_user_id', true), '')::uuid
                )
            );
        """
    )

    # RLS policies for document_chunks (strictly scoped to org owner and optional agent scope).
    op.execute(
        """
        CREATE POLICY document_chunks_select_own ON public.document_chunks
            FOR SELECT
            USING (
                (
                    NULLIF(current_setting('app.current_agent_id', true), '') IS NULL
                    OR agent_id = NULLIF(current_setting('app.current_agent_id', true), '')::uuid
                )
                AND EXISTS (
                    SELECT 1 FROM public.organizations o
                    WHERE o.id = document_chunks.organization_id
                      AND o.owner_id = NULLIF(current_setting('app.current_user_id', true), '')::uuid
                )
            );
        """
    )
    op.execute(
        """
        CREATE POLICY document_chunks_insert_own ON public.document_chunks
            FOR INSERT
            WITH CHECK (
                EXISTS (
                    SELECT 1 FROM public.organizations o
                    WHERE o.id = document_chunks.organization_id
                      AND o.owner_id = NULLIF(current_setting('app.current_user_id', true), '')::uuid
                )
            );
        """
    )
    op.execute(
        """
        CREATE POLICY document_chunks_update_own ON public.document_chunks
            FOR UPDATE
            USING (
                EXISTS (
                    SELECT 1 FROM public.organizations o
                    WHERE o.id = document_chunks.organization_id
                      AND o.owner_id = NULLIF(current_setting('app.current_user_id', true), '')::uuid
                )
            )
            WITH CHECK (
                EXISTS (
                    SELECT 1 FROM public.organizations o
                    WHERE o.id = document_chunks.organization_id
                      AND o.owner_id = NULLIF(current_setting('app.current_user_id', true), '')::uuid
                )
            );
        """
    )
    op.execute(
        """
        CREATE POLICY document_chunks_delete_own ON public.document_chunks
            FOR DELETE
            USING (
                EXISTS (
                    SELECT 1 FROM public.organizations o
                    WHERE o.id = document_chunks.organization_id
                      AND o.owner_id = NULLIF(current_setting('app.current_user_id', true), '')::uuid
                )
            );
        """
    )


def downgrade() -> None:
    op.execute("DROP POLICY IF EXISTS document_chunks_delete_own ON public.document_chunks;")
    op.execute("DROP POLICY IF EXISTS document_chunks_update_own ON public.document_chunks;")
    op.execute("DROP POLICY IF EXISTS document_chunks_insert_own ON public.document_chunks;")
    op.execute("DROP POLICY IF EXISTS document_chunks_select_own ON public.document_chunks;")
    op.execute("DROP POLICY IF EXISTS documents_delete_own ON public.documents;")
    op.execute("DROP POLICY IF EXISTS documents_update_own ON public.documents;")
    op.execute("DROP POLICY IF EXISTS documents_insert_own ON public.documents;")
    op.execute("DROP POLICY IF EXISTS documents_select_own ON public.documents;")
    op.execute(
        "DROP TRIGGER IF EXISTS trg_document_chunks_search_vector ON public.document_chunks;"
    )
    op.execute("DROP FUNCTION IF EXISTS public.update_document_chunk_search_vector();")
    op.drop_index("ix_document_chunks_search_vector", table_name="document_chunks")
    op.drop_index("ix_document_chunks_document_id", table_name="document_chunks")
    op.drop_index("ix_document_chunks_org_agent", table_name="document_chunks")
    op.drop_table("document_chunks")
    op.drop_index("uq_documents_agent_sha256_active", table_name="documents")
    op.drop_index("ix_documents_agent_status", table_name="documents")
    op.drop_index("ix_documents_org_agent", table_name="documents")
    op.drop_table("documents")
    op.drop_constraint("uq_agents_id_org", "agents", type_="unique")
    # Never drop shared vector extension on downgrade.
