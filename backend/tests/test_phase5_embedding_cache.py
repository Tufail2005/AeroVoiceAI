"""Focused offline tests for Phase 5 query-embedding LRU cache & telemetry."""

from __future__ import annotations

import asyncio
import sys
import uuid
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from app.config import Settings
from app.rag.embeddings import (
    CloudflareEmbeddingClient,
    EmbeddingError,
    GeminiEmbeddingClient,
    QueryEmbeddingCache,
    build_embedding_client,
)
from app.rag.retrieval import HybridRetriever, RetrievedChunk, RetrievalResult
from app.tools.execution import SessionToolMemory, ToolExecutor
from app.tools.registry import SearchKnowledgeInput


def _make_vec(seed: float, dim: int = 768) -> list[float]:
    return [seed + (i * 1e-4) for i in range(dim)]


def _mock_transport(vec_or_exc_list: list[list[float] | Exception | httpx.Response]) -> tuple[httpx.AsyncClient, dict[str, int]]:
    state = {"calls": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        idx = state["calls"]
        state["calls"] += 1
        item = vec_or_exc_list[min(idx, len(vec_or_exc_list) - 1)]
        if isinstance(item, Exception):
            raise item
        if isinstance(item, httpx.Response):
            return item
        return httpx.Response(200, json={"embedding": {"values": item}})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return client, state


def test_normalized_cache_hit_skips_second_http_call() -> None:
    async def _run() -> None:
        vec = _make_vec(0.25)
        http_client, state = _mock_transport([vec])
        embedder = GeminiEmbeddingClient(
            api_key="test-key",
            model="gemini-embedding-2",
            dimensions=768,
            http_client=http_client,
        )
        try:
            v1, hit1 = await embedder.embed_query_with_cache_info("Consultation Cost")
            v2, hit2 = await embedder.embed_query_with_cache_info("  consultation   cost  ")
            assert hit1 is False
            assert hit2 is True
            assert state["calls"] == 1
            assert len(v1) == 768
            assert len(v2) == 768
            # float32 storage preserves values within ~1e-6 precision
            assert v1 == pytest.approx(v2, rel=1e-6, abs=1e-6)
        finally:
            await http_client.aclose()

    asyncio.run(_run())


def test_lru_eviction_enforces_maxsize_and_compact_memory() -> None:
    cache = QueryEmbeddingCache(maxsize=3, ttl_seconds=60.0)
    cache.set("m", 768, "q1", _make_vec(1.0))
    cache.set("m", 768, "q2", _make_vec(2.0))
    cache.set("m", 768, "q3", _make_vec(3.0))
    # Touch q1 so q2 becomes least recently used.
    assert cache.get("m", 768, "q1") is not None
    cache.set("m", 768, "q4", _make_vec(4.0))

    assert len(cache) == 3
    assert cache.get("m", 768, "q2") is None
    assert cache.get("m", 768, "q1") is not None
    assert cache.get("m", 768, "q3") is not None
    assert cache.get("m", 768, "q4") is not None

    # Verify default 128 x 768-d raw array('f') footprint stays well under 1 MiB.
    full_cache = QueryEmbeddingCache(maxsize=128, ttl_seconds=1800.0)
    base_vec = _make_vec(0.1, 768)
    for i in range(128):
        full_cache.set("gemini-embedding-2", 768, f"query number {i}", base_vec)
    assert len(full_cache) == 128
    payload_bytes = sum(arr.buffer_info()[1] * arr.itemsize for _, arr in full_cache._entries.values())
    assert payload_bytes == 128 * 768 * 4  # 393,216 bytes (~384 KiB)
    assert payload_bytes < 1024 * 1024
    # Entry size check (array object + raw buffer)
    sample_arr = next(iter(full_cache._entries.values()))[1]
    assert sys.getsizeof(sample_arr) < 4096


def test_ttl_expiration_triggers_fresh_call(monkeypatch: pytest.MonkeyPatch) -> None:
    now = {"t": 100.0}
    monkeypatch.setattr("app.rag.embeddings.time.monotonic", lambda: now["t"])

    async def _run() -> None:
        v_first = _make_vec(0.1)
        v_second = _make_vec(0.9)
        http_client, state = _mock_transport([v_first, v_second])
        embedder = GeminiEmbeddingClient(
            api_key="test-key",
            http_client=http_client,
            cache_maxsize=16,
            cache_ttl_seconds=10.0,
        )
        try:
            _, hit1 = await embedder.embed_query_with_cache_info("opening hours")
            assert hit1 is False
            now["t"] += 5.0
            _, hit2 = await embedder.embed_query_with_cache_info("opening hours")
            assert hit2 is True
            now["t"] += 6.0  # total 11s > ttl 10s
            v3, hit3 = await embedder.embed_query_with_cache_info("opening hours")
            assert hit3 is False
            assert state["calls"] == 2
            assert v3[0] == pytest.approx(v_second[0], rel=1e-6)
        finally:
            await http_client.aclose()

    asyncio.run(_run())


def test_cache_key_separates_models_and_dimensions() -> None:
    cache = QueryEmbeddingCache(maxsize=16, ttl_seconds=60.0)
    v_768 = _make_vec(0.5, 768)
    v_512 = _make_vec(0.2, 512)
    cache.set("gemini-embedding-2", 768, "clinic location", v_768)
    cache.set("gemini-embedding-2", 512, "clinic location", v_512)

    assert cache.get("gemini-embedding-2", 768, "clinic location") is not None
    assert len(cache.get("gemini-embedding-2", 768, "clinic location") or []) == 768
    assert len(cache.get("gemini-embedding-2", 512, "clinic location") or []) == 512
    assert cache.get("other-model", 768, "clinic location") is None


def test_failed_and_timeout_embedding_calls_are_not_cached() -> None:
    async def _run() -> None:
        v_ok = _make_vec(0.3)
        http_client, state = _mock_transport(
            [
                httpx.ReadTimeout("timeout"),
                httpx.Response(500, json={"error": "boom"}),
                v_ok,
            ]
        )
        embedder = GeminiEmbeddingClient(
            api_key="test-key",
            http_client=http_client,
            cache_maxsize=16,
            cache_ttl_seconds=60.0,
        )
        try:
            with pytest.raises(EmbeddingError) as exc1:
                await embedder.embed_query_with_cache_info("root canal price")
            assert exc1.value.code == "embedding_timeout"
            assert len(embedder.query_cache) == 0

            with pytest.raises(EmbeddingError):
                await embedder.embed_query_with_cache_info("root canal price")
            assert len(embedder.query_cache) == 0

            v3, hit3 = await embedder.embed_query_with_cache_info("root canal price")
            assert hit3 is False
            assert state["calls"] == 3
            assert len(embedder.query_cache) == 1
            assert v3[0] == pytest.approx(v_ok[0], rel=1e-6)
        finally:
            await http_client.aclose()

    asyncio.run(_run())


def test_retrieval_completed_reports_cache_hit_and_still_executes_rls(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _run() -> None:
        rls_calls = 0
        sql_calls = 0
        user_id = uuid.uuid4()
        org_id = uuid.uuid4()
        agent_id = uuid.uuid4()

        async def _fake_rls(session, uid, aid) -> None:
            nonlocal rls_calls
            rls_calls += 1
            assert uid == user_id
            assert aid == agent_id

        chunk = RetrievedChunk(
            chunk_id=str(uuid.uuid4()),
            document_id=str(uuid.uuid4()),
            document_title="SmileCare Guide",
            content="Initial consultation costs INR 500.",
            page_start=1,
            page_end=1,
            section_title="Pricing",
            chunk_type="text",
            semantic_distance=0.20,
            fts_rank=0.40,
        )

        async def _fake_hybrid_sql(session, **kwargs):
            nonlocal sql_calls
            sql_calls += 1
            return [chunk], [chunk]

        monkeypatch.setattr("app.rag.retrieval.set_transaction_identity_and_agent", _fake_rls)
        monkeypatch.setattr("app.rag.retrieval.search_hybrid_sql", _fake_hybrid_sql)

        class _FakeSession:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            def begin(self):
                return self

        class _FakeDB:
            is_configured = True

            def session_factory(self):
                return lambda: _FakeSession()

        http_client, state = _mock_transport([_make_vec(0.4)])
        embedder = GeminiEmbeddingClient(api_key="test-key", http_client=http_client)
        retriever = HybridRetriever(db_manager=_FakeDB(), embedding_client=embedder)

        logged_events: list[tuple[str, dict]] = []

        class _FakeMetrics:
            def log_event(self, event: str, **kwargs) -> None:
                logged_events.append((event, kwargs))

        executor = ToolExecutor(
            db=None,
            retriever=retriever,
            user_id=user_id,
            organization_id=org_id,
            agent_id=agent_id,
            enabled_tools={"search_knowledge"},
            memory=SessionToolMemory(
                session_id="test-session-phase5",
                user_id=str(user_id),
                organization_id=str(org_id),
                agent_id=str(agent_id),
            ),
            has_ready_documents=True,
            metrics=_FakeMetrics(),
            emit_event=AsyncMock(),
        )
        try:
            res1 = await executor._handle_search_knowledge(
                SearchKnowledgeInput(query="consultation cost"),
                turn_id=1,
                generation_id=1,
            )
            res2 = await executor._handle_search_knowledge(
                SearchKnowledgeInput(query="Consultation   COST"),
                turn_id=2,
                generation_id=2,
            )
            assert res1["evidence_sufficient"] is True
            assert res2["evidence_sufficient"] is True
            assert state["calls"] == 1
            # RLS and SQL executed on BOTH turns — cache never bypasses tenant isolation.
            assert rls_calls == 2
            assert sql_calls == 2

            completed = [kw for ev, kw in logged_events if ev == "retrieval_completed"]
            assert len(completed) == 2
            assert completed[0]["query_embedding_cache_hit"] is False
            assert completed[1]["query_embedding_cache_hit"] is True
        finally:
            await http_client.aclose()

    asyncio.run(_run())


def _cf_mock_transport(
    payloads_or_exc: list[list[list[float]] | Exception | httpx.Response],
) -> tuple[httpx.AsyncClient, dict[str, object]]:
    state: dict[str, object] = {"calls": 0, "requests": []}

    def handler(request: httpx.Request) -> httpx.Response:
        import json

        idx = int(state["calls"])  # type: ignore[arg-type]
        state["calls"] = idx + 1
        requests = state["requests"]
        assert isinstance(requests, list)
        requests.append({"url": str(request.url), "body": json.loads(request.content.decode("utf-8"))})
        item = payloads_or_exc[min(idx, len(payloads_or_exc) - 1)]
        if isinstance(item, Exception):
            raise item
        if isinstance(item, httpx.Response):
            return item
        return httpx.Response(200, json={"success": True, "result": {"data": item}})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return client, state


def test_cloudflare_client_sends_pooling_cls_validates_768d_and_caches_queries() -> None:
    async def _run() -> None:
        vec = _make_vec(0.15, 768)
        http_client, state = _cf_mock_transport([[vec]])
        embedder = CloudflareEmbeddingClient(
            account_id="acct-test",
            api_token="tok-test",
            model="@cf/baai/bge-base-en-v1.5",
            pooling="cls",
            dimensions=768,
            http_client=http_client,
        )
        try:
            v1, hit1 = await embedder.embed_query_with_cache_info("Consultation Cost?")
            v2, hit2 = await embedder.embed_query_with_cache_info("  consultation   cost? ")
            assert hit1 is False
            assert hit2 is True
            assert state["calls"] == 1
            assert len(v1) == 768
            assert v1 == pytest.approx(v2, rel=1e-6, abs=1e-6)
            reqs = state["requests"]
            assert isinstance(reqs, list)
            assert "/accounts/acct-test/ai/run/@cf/baai/bge-base-en-v1.5" in reqs[0]["url"]
            assert reqs[0]["body"] == {"text": ["Consultation Cost?"], "pooling": "cls"}
        finally:
            await embedder.aclose()
            await http_client.aclose()

    asyncio.run(_run())


def test_cloudflare_client_rejects_bad_dims_and_does_not_cache_failures_or_documents() -> None:
    async def _run() -> None:
        doc_vec = _make_vec(0.7, 768)
        ok_vec = _make_vec(0.2, 768)
        http_client, state = _cf_mock_transport(
            [
                [[0.1] * 512],  # wrong dimension
                httpx.ReadTimeout("timeout"),
                [doc_vec],  # embed_documents
                [ok_vec],  # successful query
            ]
        )
        embedder = CloudflareEmbeddingClient(
            account_id="acct-test",
            api_token="tok-test",
            pooling="cls",
            dimensions=768,
            http_client=http_client,
        )
        try:
            with pytest.raises(EmbeddingError) as exc_dim:
                await embedder.embed_query_with_cache_info("bad dim query")
            assert exc_dim.value.code == "invalid_embedding_dimensions"
            assert len(embedder.query_cache) == 0

            with pytest.raises(EmbeddingError) as exc_to:
                await embedder.embed_query_with_cache_info("timeout query")
            assert exc_to.value.code == "embedding_timeout"
            assert len(embedder.query_cache) == 0

            docs = await embedder.embed_documents([("SmileCare", "Consultation costs INR 500.")])
            assert len(docs) == 1
            assert len(docs[0]) == 768
            # embed_documents must never populate the query cache.
            assert len(embedder.query_cache) == 0

            v_ok, hit_ok = await embedder.embed_query_with_cache_info("opening hours")
            assert hit_ok is False
            assert len(v_ok) == 768
            assert len(embedder.query_cache) == 1
            assert state["calls"] == 4
        finally:
            await embedder.aclose()
            await http_client.aclose()

    asyncio.run(_run())


def test_cache_key_isolates_cloudflare_pooling_and_gemini() -> None:
    async def _run() -> None:
        shared_cache = QueryEmbeddingCache(maxsize=16, ttl_seconds=60.0)
        cf_cls_vec = _make_vec(0.11, 768)
        cf_mean_vec = _make_vec(0.22, 768)
        gem_vec = _make_vec(0.33, 768)

        cf_cls_http, cf_cls_state = _cf_mock_transport([[cf_cls_vec]])
        cf_mean_http, cf_mean_state = _cf_mock_transport([[cf_mean_vec]])
        gem_http, gem_state = _mock_transport([gem_vec])

        cf_cls = CloudflareEmbeddingClient(
            account_id="acct",
            api_token="tok",
            model="@cf/baai/bge-base-en-v1.5",
            pooling="cls",
            http_client=cf_cls_http,
            query_cache=shared_cache,
        )
        cf_mean = CloudflareEmbeddingClient(
            account_id="acct",
            api_token="tok",
            model="@cf/baai/bge-base-en-v1.5",
            pooling="mean",
            http_client=cf_mean_http,
            query_cache=shared_cache,
        )
        gem = GeminiEmbeddingClient(
            api_key="gem-key",
            model="gemini-embedding-2",
            http_client=gem_http,
            query_cache=shared_cache,
        )
        try:
            v1, h1 = await cf_cls.embed_query_with_cache_info("clinic location")
            v2, h2 = await cf_mean.embed_query_with_cache_info("clinic location")
            v3, h3 = await gem.embed_query_with_cache_info("clinic location")
            assert (h1, h2, h3) == (False, False, False)
            assert cf_cls_state["calls"] == 1
            assert cf_mean_state["calls"] == 1
            assert gem_state["calls"] == 1
            assert len(shared_cache) == 3
            assert v1[0] == pytest.approx(0.11, rel=1e-6)
            assert v2[0] == pytest.approx(0.22, rel=1e-6)
            assert v3[0] == pytest.approx(0.33, rel=1e-6)
        finally:
            await cf_cls_http.aclose()
            await cf_mean_http.aclose()
            await gem_http.aclose()

    asyncio.run(_run())


def test_build_embedding_client_selects_cloudflare_by_default() -> None:
    cfg_cf = Settings(
        _env_file=None,
        cloudflare_account_id="acct-id",
        cloudflare_api_token="cf-token",
        gemini_api_key="gem-key",
    )
    assert cfg_cf.embedding_provider == "cloudflare"
    assert cfg_cf.cloudflare_embedding_model == "@cf/baai/bge-base-en-v1.5"
    assert cfg_cf.cloudflare_embedding_pooling == "cls"
    assert cfg_cf.embedding_dimensions == 768
    embedder_cf = build_embedding_client(cfg_cf)
    assert isinstance(embedder_cf, CloudflareEmbeddingClient)
    assert embedder_cf.model == "@cf/baai/bge-base-en-v1.5"
    assert embedder_cf.pooling == "cls"
    assert embedder_cf.dimensions == 768

    cfg_gem = Settings(
        _env_file=None,
        embedding_provider="gemini",
        cloudflare_account_id="acct-id",
        cloudflare_api_token="cf-token",
        gemini_api_key="gem-key",
    )
    embedder_gem = build_embedding_client(cfg_gem)
    assert isinstance(embedder_gem, GeminiEmbeddingClient)
    assert embedder_gem.model == "gemini-embedding-2"

    cfg_no_cf = Settings(
        _env_file=None,
        embedding_provider="cloudflare",
        gemini_api_key="gem-key",
    )
    embedder_fallback = build_embedding_client(cfg_no_cf)
    assert isinstance(embedder_fallback, GeminiEmbeddingClient)


def test_adaptive_context_recall_floor_and_table_row_preservation() -> None:
    from app.rag.retrieval import rrf_fuse, select_adaptive_context

    doc_id = str(uuid.uuid4())
    # Strong single-chunk semantic distance + high query-term coverage must still keep >= 3 chunks.
    chunks = [
        RetrievedChunk(
            chunk_id="mon-fri",
            document_id=doc_id,
            document_title="SmileCare",
            content="Day: Monday to Friday Reception hours (IST): 9 AM to 7 PM",
            page_start=1,
            page_end=1,
            section_title=None,
            chunk_type="table_row",
            semantic_distance=0.22,
            fts_rank=0.40,
        ),
        RetrievedChunk(
            chunk_id="sat",
            document_id=doc_id,
            document_title="SmileCare",
            content="Day: Saturday Reception hours (IST): 9 AM to 3 PM",
            page_start=1,
            page_end=1,
            section_title=None,
            chunk_type="table_row",
            semantic_distance=0.40,
            fts_rank=0.35,
        ),
        RetrievedChunk(
            chunk_id="sun",
            document_id=doc_id,
            document_title="SmileCare",
            content="Day: Sunday Reception hours (IST): Closed",
            page_start=1,
            page_end=1,
            section_title=None,
            chunk_type="table_row",
            semantic_distance=0.42,
            fts_rank=0.30,
        ),
        RetrievedChunk(
            chunk_id="addr",
            document_id=doc_id,
            document_title="SmileCare",
            content="SmileCare Dental Clinic is at Maple Court, 24 Lakeview Lane, Indiranagar, Bengaluru.",
            page_start=1,
            page_end=1,
            section_title=None,
            chunk_type="text",
            semantic_distance=0.45,
            fts_rank=0.25,
        ),
    ]
    sel, meta = select_adaptive_context(chunks, query="What are the opening hours?", target_k=3, max_k=5)
    assert len(sel) >= 3
    selected_ids = {c.chunk_id for c in sel}
    assert {"mon-fri", "sat", "sun"} <= selected_ids
    assert meta["adaptive_k"] == len(sel)

    # Verify table_row chunk (Monday to Friday) is never dropped when Sunday/Saturday match exception regex.
    reordered = [chunks[2], chunks[0], chunks[1], chunks[3]]
    sel2, _ = select_adaptive_context(reordered, query="What is the opening hour?", target_k=3, max_k=5)
    assert "mon-fri" in {c.chunk_id for c in sel2}
    assert "sat" in {c.chunk_id for c in sel2}

    # Verify RRF semantic weighting prevents a noisy FTS #1 chunk (sem #6) from beating sem #3.
    sem_order = [
        RetrievedChunk(chunk_id=f"c{i}", document_id=doc_id, document_title="D", content=f"fact {i}", page_start=1, page_end=1, section_title=None, chunk_type="table_row", semantic_distance=0.30 + i * 0.01)
        for i in range(6)
    ]
    # c5 is rank 6 semantically, rank 1 lexically; c2 is rank 3 semantically, rank 5 lexically.
    fts_order = [sem_order[5], sem_order[4], sem_order[3], sem_order[0], sem_order[2], sem_order[1]]
    fused = rrf_fuse(sem_order, fts_order, k=60, final_k=5)
    fused_ids = [c.chunk_id for c in fused]
    assert "c2" in fused_ids
    assert "c5" not in fused_ids


def test_adaptive_context_keeps_untitled_table_siblings_and_expands_short_or_close_queries() -> None:
    from app.rag.retrieval import select_adaptive_context

    doc_id = str(uuid.uuid4())
    # Case 1: Short/generic query ("clinic location") expands past target_k=3 to keep close #4/#5.
    loc_chunks = [
        RetrievedChunk(chunk_id="p3", document_id=doc_id, document_title="SmileCare", content="Booking policy", page_start=3, page_end=3, section_title=None, chunk_type="text", semantic_distance=0.39, fts_rank=1.4, rrf_score=0.0259),
        RetrievedChunk(chunk_id="p1-b", document_id=doc_id, document_title="SmileCare", content="Correction rules", page_start=1, page_end=1, section_title=None, chunk_type="text", semantic_distance=0.38, fts_rank=0.8, rrf_score=0.0255),
        RetrievedChunk(chunk_id="sun", document_id=doc_id, document_title="SmileCare", content="Sunday: Closed", page_start=1, page_end=1, section_title=None, chunk_type="table_row", semantic_distance=0.38, fts_rank=0.3, rrf_score=0.0255),
        RetrievedChunk(chunk_id="addr", document_id=doc_id, document_title="SmileCare", content="Maple Court, 24 Lakeview Lane, Indiranagar, Bengaluru.", page_start=1, page_end=1, section_title=None, chunk_type="text", semantic_distance=0.35, fts_rank=0.6, rrf_score=0.0250),
        RetrievedChunk(chunk_id="sat", document_id=doc_id, document_title="SmileCare", content="Saturday: 9 AM to 3 PM", page_start=1, page_end=1, section_title=None, chunk_type="table_row", semantic_distance=0.40, fts_rank=0.3, rrf_score=0.0237),
    ]
    sel_loc, meta_loc = select_adaptive_context(loc_chunks, query="clinic location", target_k=3, max_k=5)
    assert "addr" in {c.chunk_id for c in sel_loc}
    assert len(sel_loc) == 5
    assert "short_query" in meta_loc["signals"]

    # Case 2: Longer query with close fused score at #4 keeps #4 (and untitled same-page table_row sibling).
    long_chunks = [
        RetrievedChunk(chunk_id="intro", document_id=doc_id, document_title="SmileCare", content="Clinic info for new patients", page_start=1, page_end=1, section_title=None, chunk_type="text", semantic_distance=0.40, fts_rank=0.5, rrf_score=0.0255),
        RetrievedChunk(chunk_id="mon-fri", document_id=doc_id, document_title="SmileCare", content="Monday to Friday: 9 AM to 7 PM", page_start=1, page_end=1, section_title=None, chunk_type="table_row", semantic_distance=0.41, fts_rank=0.4, rrf_score=0.0252),
        RetrievedChunk(chunk_id="other", document_id=doc_id, document_title="SmileCare", content="General patient note", page_start=3, page_end=3, section_title=None, chunk_type="text", semantic_distance=0.42, fts_rank=0.4, rrf_score=0.0250),
        RetrievedChunk(chunk_id="sat", document_id=doc_id, document_title="SmileCare", content="Saturday: 9 AM to 3 PM", page_start=1, page_end=1, section_title=None, chunk_type="table_row", semantic_distance=0.43, fts_rank=0.3, rrf_score=0.0246),
        RetrievedChunk(chunk_id="sun", document_id=doc_id, document_title="SmileCare", content="Sunday: Closed", page_start=1, page_end=1, section_title=None, chunk_type="table_row", semantic_distance=0.44, fts_rank=0.2, rrf_score=0.0200),
    ]
    sel_long, _ = select_adaptive_context(
        long_chunks, query="tell me everything about patient clinic visits", target_k=3, max_k=5
    )
    assert {"mon-fri", "sat", "sun"} <= {c.chunk_id for c in sel_long}

