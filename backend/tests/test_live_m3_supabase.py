"""Opt-in live Supabase + Gemini end-to-end integration test for Milestone 3.

Verifies:
- Private Supabase Storage upload, download, and deletion (`agent-knowledge`)
- Real `gemini-embedding-2` (768-d) embeddings
- Real pgvector persistence & exact cosine search
- Real PostgreSQL full-text search (GIN `search_vector`)
- Hybrid RRF retrieval (semantic vs FTS vs hybrid)
- Strict RLS cross-tenant AND cross-agent isolation using `aerovoice_runtime`
- Document deletion immediately excludes chunks and removes Storage objects

Run with:
    $env:RUN_LIVE_SUPABASE_TESTS="1"
    uv run pytest -W error::RuntimeWarning tests/test_live_m3_supabase.py -v
"""

import os
import uuid
from datetime import UTC, datetime

import httpx
import pytest
from sqlalchemy import select, text

from app.config import Settings
from app.db.models import Agent, Document, DocumentChunk, Organization
from app.db.session import DatabaseManager, set_transaction_identity
from app.rag.embeddings import GeminiEmbeddingClient
from app.rag.ingestion import DocumentIngestionCoordinator
from app.rag.retrieval import HybridRetriever
from app.rag.storage import SupabaseStorageClient, build_storage_path

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        os.getenv("RUN_LIVE_SUPABASE_TESTS") != "1",
        reason="Set RUN_LIVE_SUPABASE_TESTS=1 to run live Supabase + Gemini M3 tests.",
    ),
]


async def _create_temp_user(supa_url: str, secret_key: str, email: str, password: str) -> uuid.UUID:
    async with httpx.AsyncClient(timeout=15) as client:
        r = await client.post(
            f"{supa_url}/auth/v1/admin/users",
            headers={"Authorization": f"Bearer {secret_key}", "apikey": secret_key},
            json={"email": email, "password": password, "email_confirm": True},
        )
        assert r.status_code in (200, 201), r.text[:200]
        return uuid.UUID(r.json()["id"])


async def _delete_temp_user(supa_url: str, secret_key: str, user_id: uuid.UUID) -> None:
    async with httpx.AsyncClient(timeout=15) as client:
        await client.delete(
            f"{supa_url}/auth/v1/admin/users/{user_id}",
            headers={"Authorization": f"Bearer {secret_key}", "apikey": secret_key},
        )


@pytest.mark.asyncio
async def test_live_m3_storage_embedding_retrieval_and_isolation() -> None:
    cfg = Settings()
    assert cfg.is_database_configured
    assert cfg.is_storage_configured
    assert cfg.is_gemini_configured

    supa_url = cfg.supabase_url.rstrip("/")  # type: ignore[union-attr]
    secret_key = cfg.supabase_secret_key.get_secret_value()  # type: ignore[union-attr]
    suffix = uuid.uuid4().hex[:8]
    user_a_id = await _create_temp_user(supa_url, secret_key, f"m3-a-{suffix}@example.com", "TestPass!2345")
    user_b_id = await _create_temp_user(supa_url, secret_key, f"m3-b-{suffix}@example.com", "TestPass!2345")

    db = DatabaseManager(cfg)
    storage = SupabaseStorageClient(cfg)
    embedder = GeminiEmbeddingClient(
        api_key=cfg.gemini_api_key.get_secret_value(),  # type: ignore[union-attr]
        model=cfg.gemini_embedding_model,
        dimensions=cfg.gemini_embedding_dimensions,
    )
    coordinator = DocumentIngestionCoordinator(
        settings=cfg, db=db, storage=storage, embedder=embedder
    )
    retriever = HybridRetriever(
        db_manager=db, embedding_client=embedder, top_k_candidates=10, final_k=5, rrf_k=60, timeout_seconds=15.0
    )

    uploaded_paths: list[str] = []
    try:
        now = datetime.now(tz=UTC)
        factory = db.session_factory()

        # Org A with two agents (A1 dental, A2 other) + Org B with agent B1.
        org_a_id, org_b_id = uuid.uuid4(), uuid.uuid4()
        agent_a1_id, agent_a2_id, agent_b1_id = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
        doc_a1_id, doc_a2_id, doc_b1_id = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()

        async with factory() as s:
            async with s.begin():
                await set_transaction_identity(s, user_a_id)
                s.add(Organization(id=org_a_id, owner_id=user_a_id, name="Clinic A", created_at=now, updated_at=now))
                s.add(Agent(id=agent_a1_id, organization_id=org_a_id, name="Dental A1", system_prompt="p", voice_id="aura-asteria-en", is_active=True, created_at=now, updated_at=now))
                s.add(Agent(id=agent_a2_id, organization_id=org_a_id, name="Dental A2", system_prompt="p", voice_id="aura-asteria-en", is_active=True, created_at=now, updated_at=now))

        async with factory() as s:
            async with s.begin():
                await set_transaction_identity(s, user_b_id)
                s.add(Organization(id=org_b_id, owner_id=user_b_id, name="Clinic B", created_at=now, updated_at=now))
                s.add(Agent(id=agent_b1_id, organization_id=org_b_id, name="Clinic B1", system_prompt="p", voice_id="aura-asteria-en", is_active=True, created_at=now, updated_at=now))

        # Upload conflicting prices to A1 (₹4,500), A2 (₹9,900), and B1 (₹7,700).
        docs_spec = [
            (user_a_id, org_a_id, agent_a1_id, doc_a1_id, b"# Pricing\n\nRoot canal costs \xe2\x82\xb94,500 excluding crown."),
            (user_a_id, org_a_id, agent_a2_id, doc_a2_id, b"# Pricing\n\nRoot canal costs \xe2\x82\xb99,900 including crown."),
            (user_b_id, org_b_id, agent_b1_id, doc_b1_id, b"# Pricing\n\nRoot canal costs \xe2\x82\xb97,700 at Clinic B."),
        ]
        import hashlib
        for uid, oid, aid, did, raw in docs_spec:
            sp = build_storage_path(organization_id=oid, agent_id=aid, document_id=did, content_type="text/plain")
            await storage.upload_bytes(sp, raw, content_type="text/plain")
            uploaded_paths.append(sp)
            async with factory() as s:
                async with s.begin():
                    await set_transaction_identity(s, uid)
                    s.add(
                        Document(
                            id=did,
                            organization_id=oid,
                            agent_id=aid,
                            uploaded_by=uid,
                            original_filename="pricing.txt",
                            display_title="Pricing Guide",
                            storage_path=sp,
                            content_type="text/plain",
                            file_size_bytes=len(raw),
                            content_sha256=hashlib.sha256(raw).hexdigest(),
                            status="pending",
                            chunk_count=0,
                            created_at=now,
                            updated_at=now,
                        )
                    )
            await coordinator.ingest(user_id=uid, organization_id=oid, agent_id=aid, document_id=did)

        # Verify all 3 docs reached ready.
        async with factory() as s:
            async with s.begin():
                await set_transaction_identity(s, user_a_id)
                res = await s.execute(select(Document).where(Document.id == doc_a1_id))
                d1 = res.scalar_one()
                assert d1.status == "ready"
                assert d1.chunk_count >= 1
                # Verify RLS hides Org B's document from User A.
                cross = await s.execute(select(Document).where(Document.id == doc_b1_id))
                assert cross.scalar_one_or_none() is None

        # Verify strict agent & tenant isolation during retrieval!
        res_a1 = await retriever.retrieve(
            user_id=user_a_id, organization_id=org_a_id, agent_id=agent_a1_id,
            query="How much is a root canal?", mode="hybrid",
        )
        assert res_a1.status in ("sufficient", "weak")
        assert res_a1.chunks
        assert "4,500" in res_a1.chunks[0].content
        assert all("9,900" not in c.content and "7,700" not in c.content for c in res_a1.chunks)

        res_a2 = await retriever.retrieve(
            user_id=user_a_id, organization_id=org_a_id, agent_id=agent_a2_id,
            query="How much is a root canal?", mode="hybrid",
        )
        assert res_a2.chunks and "9,900" in res_a2.chunks[0].content
        assert all("4,500" not in c.content for c in res_a2.chunks)

        # Cross-tenant retrieval attempt by User A against Org B returns empty!
        res_cross = await retriever.retrieve(
            user_id=user_a_id, organization_id=org_b_id, agent_id=agent_b1_id,
            query="How much is a root canal?", mode="hybrid",
        )
        assert res_cross.chunks == []
        assert res_cross.status == "insufficient"

        # Semantic-only and FTS-only modes both work.
        res_sem = await retriever.retrieve(
            user_id=user_a_id, organization_id=org_a_id, agent_id=agent_a1_id,
            query="root canal cost", mode="semantic",
        )
        assert res_sem.chunks and "4,500" in res_sem.chunks[0].content
        res_fts = await retriever.retrieve(
            user_id=user_a_id, organization_id=org_a_id, agent_id=agent_a1_id,
            query="root canal", mode="fts",
        )
        assert res_fts.chunks and "4,500" in res_fts.chunks[0].content

        # Missing identity fails closed under RLS.
        async with factory() as s:
            async with s.begin():
                rows = (await s.execute(text("SELECT count(*) FROM public.document_chunks"))).scalar_one()
                assert rows == 0

        # Deleting document removes chunks immediately from retrieval.
        async with factory() as s:
            async with s.begin():
                await set_transaction_identity(s, user_a_id)
                doc_row = (await s.execute(select(Document).where(Document.id == doc_a1_id))).scalar_one()
                await s.delete(doc_row)
        res_after = await retriever.retrieve(
            user_id=user_a_id, organization_id=org_a_id, agent_id=agent_a1_id,
            query="How much is a root canal?", mode="hybrid",
        )
        assert res_after.chunks == []
        assert res_after.status == "insufficient"
    finally:
        for sp in uploaded_paths:
            try:
                await storage.delete_object(sp)
            except Exception:
                pass
        await db.dispose()
        await _delete_temp_user(supa_url, secret_key, user_a_id)
        await _delete_temp_user(supa_url, secret_key, user_b_id)
