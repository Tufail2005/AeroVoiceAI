"""Offline deterministic unit & pipeline tests for Milestone 3 RAG components."""

import asyncio
import json
import math
import uuid
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from pipecat.frames.frames import LLMContextFrame, OutputTransportMessageUrgentFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection

from app.rag.chunking import chunk_document, estimate_tokens
from app.rag.embeddings import (
    EmbeddingError,
    GeminiEmbeddingClient,
    format_document_text,
    format_query_text,
    validate_embedding_vector,
)
from app.rag.extraction import (
    ExtractedBlock,
    ExtractedDocument,
    extract_complex_pages_with_gemini,
    extract_txt,
    is_complex_page,
    verify_numerical_integrity,
)
from app.rag.retrieval import (
    RetrievalResult,
    RetrievedChunk,
    assess_evidence,
    expand_followup_query,
    format_knowledge_context,
    rrf_fuse,
    should_retrieve,
    validate_response_numbers,
)
from app.rag.storage import StorageError, build_storage_path, validate_storage_path
from app.rag.validation import UploadValidationError, sanitize_filename, validate_upload_bytes
from app.voice.agent_config import AgentConfig
from app.voice.metrics import SessionMetrics
from app.voice.pipeline import _PreLLMEventProcessor


# ---------------------------------------------------------------------------
# Upload validation & storage paths
# ---------------------------------------------------------------------------


def test_validate_upload_txt_and_pdf_success() -> None:
    txt = validate_upload_bytes(
        filename="clinic_policy.txt",
        declared_content_type="text/plain",
        data=b"\xef\xbb\xbfRoot canal price is \xe2\x82\xb94,500.",
        max_bytes=5 * 1024 * 1024,
    )
    assert txt.content_type == "text/plain"
    assert txt.original_filename == "clinic_policy.txt"
    assert len(txt.content_sha256) == 64

    pdf = validate_upload_bytes(
        filename="pricing.pdf",
        declared_content_type="application/pdf",
        data=b"%PDF-1.7\n%mock pdf body",
        max_bytes=5 * 1024 * 1024,
    )
    assert pdf.content_type == "application/pdf"
    assert pdf.display_title == "pricing"


@pytest.mark.parametrize(
    ("filename", "ctype", "data", "expected_code"),
    [
        ("notes.docx", "application/pdf", b"%PDF-1.7", "unsupported_file_type"),
        ("fake.pdf", "text/plain", b"%PDF-1.7", "content_type_mismatch"),
        ("empty.txt", "text/plain", b"", "empty_file"),
        ("big.txt", "text/plain", b"a" * 200, "file_too_large"),
        ("bad.pdf", "application/pdf", b"not a pdf", "invalid_pdf_signature"),
        ("bin.txt", "text/plain", b"hello\x00world", "invalid_text_encoding"),
        ("badenc.txt", "text/plain", b"\xff\xfe\xfa", "invalid_text_encoding"),
        ("ws.txt", "text/plain", b"   \n\t  ", "empty_file"),
    ],
)
def test_validate_upload_rejections(
    filename: str, ctype: str, data: bytes, expected_code: str
) -> None:
    with pytest.raises(UploadValidationError) as exc_info:
        validate_upload_bytes(
            filename=filename,
            declared_content_type=ctype,
            data=data,
            max_bytes=100,
        )
    assert exc_info.value.code == expected_code


def test_sanitize_filename_strips_traversal() -> None:
    assert sanitize_filename("../../etc/passwd.txt") == "passwd.txt"
    assert sanitize_filename("C:\\Users\\test\\guide.pdf") == "guide.pdf"
    with pytest.raises(UploadValidationError):
        sanitize_filename("..")


def test_storage_path_scoping_and_validation() -> None:
    org_id = uuid.uuid4()
    agent_id = uuid.uuid4()
    doc_id = uuid.uuid4()
    path = build_storage_path(
        organization_id=org_id,
        agent_id=agent_id,
        document_id=doc_id,
        content_type="application/pdf",
    )
    assert path == f"organizations/{org_id}/agents/{agent_id}/documents/{doc_id}/source.pdf"
    validate_storage_path(path, organization_id=org_id, agent_id=agent_id)
    with pytest.raises(StorageError):
        validate_storage_path(path, organization_id=org_id, agent_id=uuid.uuid4())
    with pytest.raises(StorageError):
        validate_storage_path(f"../{path}", organization_id=org_id, agent_id=agent_id)


# ---------------------------------------------------------------------------
# Extraction & numerical integrity
# ---------------------------------------------------------------------------


def test_extract_txt_preserves_headings_faq_and_prices() -> None:
    raw = (
        "\ufeff# Pricing Guide\n\n"
        "Root canal costs ₹4,500 and takes 60 minutes.\n\n"
        "Q: Does root canal include the crown?\n"
        "A: No, the crown is billed separately at ₹6,000.\n"
    ).encode("utf-8")
    doc = extract_txt(raw, title="SmileCare Guide")
    assert doc.page_count == 1
    types = [b.block_type for b in doc.blocks]
    assert "heading" in types
    assert "paragraph" in types
    assert "faq" in types
    assert any("₹4,500" in b.text for b in doc.blocks)
    assert any("₹6,000" in b.text for b in doc.blocks)


def test_verify_numerical_integrity() -> None:
    ok_status, ok_warns = verify_numerical_integrity(
        extracted_text="Root canal | ₹4,500",
        source_page_text="Treatment list: Root canal costs ₹4,500 excluding crown.",
    )
    assert ok_status == "verified"
    assert ok_warns == []

    bad_status, bad_warns = verify_numerical_integrity(
        extracted_text="Root canal | ₹9,999",
        source_page_text="Treatment list: Root canal costs ₹4,500.",
    )
    assert bad_status == "unverified"
    assert bad_warns

    no_src_status, _ = verify_numerical_integrity(
        extracted_text="Consultation | ₹500",
        source_page_text="",
    )
    assert no_src_status == "unverified"


def test_is_complex_page_detection() -> None:
    assert is_complex_page(raw_text="hi", tables=[], has_images=True) is True
    assert is_complex_page(raw_text="Normal digital text " * 10, tables=[], has_images=False) is False
    assert is_complex_page(
        raw_text="Garbled \ufffd\ufffd\ufffd text", tables=[], has_images=False
    ) is True


@pytest.mark.asyncio
async def test_gemini_complex_page_extraction_valid_and_malformed() -> None:
    good_payload = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "text": json.dumps(
                                {
                                    "section_title": "Dental Pricing",
                                    "paragraphs": [],
                                    "faq_pairs": [],
                                    "tables": [
                                        {
                                            "title": "Treatments",
                                            "headers": ["Treatment", "Price"],
                                            "rows": [["Root canal", "₹4,500"]],
                                            "source_page": 2,
                                            "currency": "INR",
                                            "warnings": [],
                                        }
                                    ],
                                    "warnings": [],
                                }
                            )
                        }
                    ]
                }
            }
        ]
    }
    transport = httpx.MockTransport(lambda _req: httpx.Response(200, json=good_payload))
    async with httpx.AsyncClient(transport=transport) as client:
        blocks, warnings = await extract_complex_pages_with_gemini(
            pdf_bytes=b"%PDF-1.7 fake",
            page_numbers=[2],
            raw_text_by_page={2: "Root canal ₹4,500"},
            api_key="test-key",
            model="gemini-3.5-flash-lite",
            http_client=client,
        )
    assert warnings == []
    assert len(blocks) == 1
    assert blocks[0].block_type == "table"
    assert blocks[0].numerical_status == "verified"
    assert blocks[0].page_number == 2

    bad_transport = httpx.MockTransport(
        lambda _req: httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "not-json"}]}}]})
    )
    async with httpx.AsyncClient(transport=bad_transport) as client:
        blocks_bad, warnings_bad = await extract_complex_pages_with_gemini(
            pdf_bytes=b"%PDF-1.7 fake",
            page_numbers=[2],
            raw_text_by_page={2: ""},
            api_key="test-key",
            model="gemini-3.5-flash-lite",
            http_client=client,
        )
    assert blocks_bad == []
    assert "gemini_extraction_invalid_json" in warnings_bad


# ---------------------------------------------------------------------------
# Structure-aware chunking
# ---------------------------------------------------------------------------


def test_chunk_document_preserves_faq_and_table_headers() -> None:
    doc = ExtractedDocument(
        title="SmileCare Guide",
        page_count=3,
        raw_text_by_page={1: "", 2: "", 3: ""},
        blocks=[
            ExtractedBlock(block_type="heading", text="Policies", page_number=1, section_title="Policies", extraction_method="txt"),
            ExtractedBlock(
                block_type="faq",
                text="Q: What is the cancellation policy?\nA: Cancel 24 hours in advance for a full refund.",
                page_number=1,
                section_title="Policies",
                extraction_method="txt",
            ),
            ExtractedBlock(block_type="heading", text="Pricing", page_number=3, section_title="Pricing", extraction_method="pdfplumber"),
            ExtractedBlock(
                block_type="table",
                text="Treatment | Price | Conditions",
                page_number=3,
                section_title="Pricing",
                extraction_method="pdfplumber",
                table_headers=["Treatment", "Price", "Conditions"],
                table_rows=[
                    ["Root canal", "₹4,500", "Excludes crown"],
                    ["Teeth cleaning", "₹1,200", "Includes scaling"],
                ],
                numerical_status="verified",
            ),
        ],
    )
    chunks = chunk_document(doc, target_tokens=420, overlap_tokens=50, max_tokens=650)
    assert len(chunks) == 3
    assert chunks[0].chunk_type == "faq"
    assert "cancellation policy" in chunks[0].content
    assert chunks[1].chunk_type == "table_row"
    assert "Document: SmileCare Guide" in chunks[1].content
    assert "Treatment: Root canal" in chunks[1].content
    assert "Price: ₹4,500" in chunks[1].content
    assert "Conditions: Excludes crown" in chunks[1].content
    assert "Source page: 3" in chunks[1].content
    assert chunks[2].chunk_type == "table_row"
    assert "Treatment: Teeth cleaning" in chunks[2].content
    assert chunks[1].metadata["numerical_validation_status"] == "verified"
    assert estimate_tokens("hello world") >= 1


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------


def _unit_vec(seed: float = 1.0, dims: int = 768) -> list[float]:
    raw = [math.sin(seed + i * 0.1) for i in range(dims)]
    norm = math.sqrt(sum(x * x for x in raw))
    return [x / norm for x in raw]


def test_embedding_formatting_and_validation() -> None:
    assert format_document_text("Doc", "Hello") == "title: Doc | text: Hello"
    assert format_query_text("price?") == "task: search result | query: price?"

    valid = _unit_vec(0.5)
    assert len(validate_embedding_vector(valid, expected_dimensions=768)) == 768

    with pytest.raises(EmbeddingError):
        validate_embedding_vector([0.1, 0.2], expected_dimensions=768)
    with pytest.raises(EmbeddingError):
        validate_embedding_vector([0.0] * 768, expected_dimensions=768)
    bad_nan = valid.copy()
    bad_nan[10] = float("nan")
    with pytest.raises(EmbeddingError):
        validate_embedding_vector(bad_nan, expected_dimensions=768)


@pytest.mark.asyncio
async def test_embedding_client_one_vector_per_chunk_and_no_auth_retry() -> None:
    calls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        body = json.loads(req.content.decode("utf-8"))
        text = body["content"]["parts"][0]["text"]
        seed = 1.0 if "First" in text else 2.0
        return httpx.Response(200, json={"embedding": {"values": _unit_vec(seed)}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        emb = GeminiEmbeddingClient(api_key="k", http_client=client)
        vecs = await emb.embed_documents([("T", "First chunk"), ("T", "Second chunk")])
    assert calls == 2
    assert len(vecs) == 2
    assert vecs[0] != vecs[1]

    auth_calls = 0

    def auth_fail(_req: httpx.Request) -> httpx.Response:
        nonlocal auth_calls
        auth_calls += 1
        return httpx.Response(401, json={"error": {"message": "bad key"}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(auth_fail)) as client:
        emb = GeminiEmbeddingClient(api_key="bad", http_client=client, max_retries=2)
        with pytest.raises(EmbeddingError) as exc_info:
            await emb.embed_query("test")
    assert exc_info.value.code == "embedding_auth_failed"
    assert auth_calls == 1  # Never retries 401.


# ---------------------------------------------------------------------------
# Hybrid retrieval, RRF, routing, numerical check
# ---------------------------------------------------------------------------


def test_should_retrieve_routing() -> None:
    assert should_retrieve("hello") == (False, "greeting_or_filler")
    assert should_retrieve("thank you") == (False, "greeting_or_filler")
    assert should_retrieve("wait please") == (False, "greeting_or_filler")
    assert should_retrieve("what did i just say") == (False, "session_memory")
    assert should_retrieve("How much is a root canal?", has_ready_documents=False) == (
        False,
        "no_ready_documents",
    )
    assert should_retrieve("How much is a root canal?", has_ready_documents=True) == (True, None)


def test_expand_followup_query() -> None:
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "How much does a root canal cost?"},
        {"role": "assistant", "content": "A root canal costs ₹4,500."},
        {"role": "user", "content": "Does that include the crown?"},
    ]
    expanded = expand_followup_query("Does that include the crown?", messages)
    assert "root canal" in expanded.lower()
    assert "crown" in expanded.lower()


def test_rrf_fuse_dedup_and_evidence_gate() -> None:
    c1 = RetrievedChunk("1", "d1", "Guide", "Root canal costs ₹4,500.", 3, 3, "Pricing", "table_row", semantic_distance=0.2)
    c2 = RetrievedChunk("2", "d1", "Guide", "Teeth cleaning costs ₹1,200.", 3, 3, "Pricing", "table_row", semantic_distance=0.35)
    c1_fts = RetrievedChunk("1", "d1", "Guide", "Root canal costs ₹4,500.", 3, 3, "Pricing", "table_row", fts_rank=0.8)
    c3_fts = RetrievedChunk("3", "d1", "Guide", "Clinic opens Monday to Saturday.", 1, 1, "Hours", "text", fts_rank=0.2)

    fused = rrf_fuse([c1, c2], [c1_fts, c3_fts], k=60, final_k=5)
    assert [c.chunk_id for c in fused] == ["1", "2", "3"]
    assert fused[0].source_label == "S1"
    assert fused[0].rrf_score > fused[1].rrf_score

    assert assess_evidence(fused, query="root canal cost", semantic_available=True) == "sufficient"
    assert assess_evidence([], query="mars colony", semantic_available=True) == "insufficient"

    missing_nums = validate_response_numbers("A root canal costs ₹9,999.", [c1])
    assert missing_nums == ["9999"]
    ok_nums = validate_response_numbers("A root canal costs ₹4,500.", [c1])
    assert ok_nums == []

    ctx = format_knowledge_context(RetrievalResult(status="insufficient"))
    assert "INSUFFICIENT_EVIDENCE" in ctx

    grounded_ctx = format_knowledge_context(RetrievalResult(status="sufficient", chunks=[c1]))
    assert "Absence of information is NOT a 'no'" in grounded_ctx
    assert "couldn't find that information" in grounded_ctx
    assert "conflicting details" in grounded_ctx
    assert "live availability is not tracked" in grounded_ctx


# ---------------------------------------------------------------------------
# Pipecat Pre-LLM RAG integration
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_pre_llm_rag_ephemeral_context_and_source_event() -> None:
    org_id = uuid.uuid4()
    agent_id = uuid.uuid4()
    user_id = uuid.uuid4()
    agent_cfg = AgentConfig(
        agent_id=str(agent_id),
        organization_id=str(org_id),
        name="SmileCare",
        system_prompt="You are a dental assistant.",
        greeting_message=None,
        voice_id="aura-asteria-en",
    )
    chunk = RetrievedChunk(
        chunk_id="c1",
        document_id="d1",
        document_title="SmileCare Pricing",
        content="Treatment: Root canal\nPrice: ₹4,500",
        page_start=3,
        page_end=3,
        section_title="Dental pricing",
        chunk_type="table_row",
        numerical_status="verified",
        semantic_distance=0.18,
        fts_rank=0.7,
        rrf_score=0.032,
        source_label="S1",
    )
    retriever = MagicMock()
    retriever.retrieve = AsyncMock(
        return_value=RetrievalResult(status="sufficient", chunks=[chunk], semantic_candidates=1, fts_candidates=1)
    )

    context = LLMContext(
        messages=[
            {"role": "system", "content": "Base prompt"},
            {"role": "user", "content": "How much is a root canal?"},
        ]
    )
    metrics = SessionMetrics(session_id="sess-rag-1")
    proc = _PreLLMEventProcessor(
        session_id="sess-rag-1",
        session_metrics=metrics,
        context=context,
        enable_interruption=True,
        retriever=retriever,
        user_id=user_id,
        agent_config=agent_cfg,
        has_ready_documents=True,
    )
    pushed: list[object] = []

    async def capture(frame: object, _direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
        pushed.append(frame)

    proc.push_frame = capture  # type: ignore[method-assign]
    await proc.process_frame(LLMContextFrame(context=context), FrameDirection.DOWNSTREAM)

    retriever.retrieve.assert_awaited_once()
    # Permanent conversation history must NOT contain retrieved excerpts.
    assert len(context.get_messages()) == 2
    assert all("Root canal\nPrice" not in str(m.get("content", "")) for m in context.get_messages())

    # Outbound frames: knowledge_sources event + LLMContextFrame with ephemeral excerpt.
    source_frames = [
        f for f in pushed if isinstance(f, OutputTransportMessageUrgentFrame) and f.message.get("type") == "knowledge_sources"
    ]
    ctx_frames = [f for f in pushed if isinstance(f, LLMContextFrame)]
    assert len(source_frames) == 1
    assert source_frames[0].message["source_count"] == 1
    assert source_frames[0].message["sources"][0]["document_title"] == "SmileCare Pricing"
    assert len(ctx_frames) == 1
    ephemeral_msgs = ctx_frames[0].context.get_messages()
    assert len(ephemeral_msgs) == 3
    assert "₹4,500" in ephemeral_msgs[1]["content"]


@pytest.mark.asyncio
async def test_pre_llm_rag_skips_greeting_and_discards_stale() -> None:
    agent_cfg = AgentConfig(
        agent_id=str(uuid.uuid4()),
        organization_id=str(uuid.uuid4()),
        name="SmileCare",
        system_prompt="Prompt",
        greeting_message=None,
        voice_id="aura-asteria-en",
    )
    retriever = MagicMock()
    retriever.retrieve = AsyncMock()
    context = LLMContext(
        messages=[
            {"role": "system", "content": "Base"},
            {"role": "user", "content": "hello"},
        ]
    )
    metrics = SessionMetrics(session_id="sess-rag-2")
    proc = _PreLLMEventProcessor(
        session_id="sess-rag-2",
        session_metrics=metrics,
        context=context,
        retriever=retriever,
        user_id=uuid.uuid4(),
        agent_config=agent_cfg,
        has_ready_documents=True,
    )
    pushed: list[object] = []

    async def capture(frame: object, _direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
        pushed.append(frame)

    proc.push_frame = capture  # type: ignore[method-assign]
    await proc.process_frame(LLMContextFrame(context=context), FrameDirection.DOWNSTREAM)
    retriever.retrieve.assert_not_awaited()
    assert len(pushed) == 1

    # Simulate interruption arriving during retrieval.
    async def slow_retrieve(**_kwargs: object) -> RetrievalResult:
        metrics.invalidate_active_generation(reason="user_speech")
        return RetrievalResult(status="sufficient", chunks=[])

    context.set_messages(
        [
            {"role": "system", "content": "Base"},
            {"role": "user", "content": "What is your refund policy?"},
        ]
    )
    retriever.retrieve = AsyncMock(side_effect=slow_retrieve)
    pushed.clear()
    await proc.process_frame(LLMContextFrame(context=context), FrameDirection.DOWNSTREAM)
    assert pushed == []  # Stale result and LLM call discarded!


@pytest.mark.asyncio
async def test_hybrid_retriever_falls_back_to_fts_on_embedding_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    from contextlib import asynccontextmanager
    from app.rag import retrieval as ret_mod

    @asynccontextmanager
    async def _empty_async_gen():
        yield

    fake_session = AsyncMock()
    fake_session.begin = MagicMock(side_effect=_empty_async_gen)

    @asynccontextmanager
    async def _fake_factory_ctx():
        yield fake_session

    fake_db = MagicMock()
    fake_db.is_configured = True
    fake_db.session_factory.return_value = _fake_factory_ctx

    failing_embedder = MagicMock()
    failing_embedder.embed_query = AsyncMock(
        side_effect=EmbeddingError("embedding_timeout", "timed out", retryable=True)
    )

    fts_chunk = RetrievedChunk(
        chunk_id="c-fts",
        document_id="d1",
        document_title="SmileCare Guide",
        content="Root canal costs ₹4,500 excluding crown.",
        page_start=3,
        page_end=3,
        section_title="Pricing",
        chunk_type="table_row",
        fts_rank=0.8,
    )
    monkeypatch.setattr(ret_mod, "set_transaction_identity_and_agent", AsyncMock())
    monkeypatch.setattr(ret_mod, "search_fts_sql", AsyncMock(return_value=[fts_chunk]))

    r = ret_mod.HybridRetriever(
        db_manager=fake_db,
        embedding_client=failing_embedder,
        timeout_seconds=5.0,
    )
    res = await r.retrieve(
        user_id=uuid.uuid4(),
        organization_id=uuid.uuid4(),
        agent_id=uuid.uuid4(),
        query="How much is a root canal?",
        mode="hybrid",
    )
    assert res.status == "sufficient"
    assert res.error_code == "embedding_timeout"
    assert len(res.chunks) == 1
    assert "4,500" in res.chunks[0].content


@pytest.mark.asyncio
async def test_hybrid_retriever_weak_fts_returns_insufficient_and_no_leak(monkeypatch: pytest.MonkeyPatch) -> None:
    from contextlib import asynccontextmanager
    from app.rag import retrieval as ret_mod

    @asynccontextmanager
    async def _empty_async_gen():
        yield

    fake_session = AsyncMock()
    fake_session.begin = MagicMock(side_effect=_empty_async_gen)

    @asynccontextmanager
    async def _fake_factory_ctx():
        yield fake_session

    fake_db = MagicMock()
    fake_db.is_configured = True
    fake_db.session_factory.return_value = _fake_factory_ctx

    failing_embedder = MagicMock()
    failing_embedder.embed_query = AsyncMock(
        side_effect=EmbeddingError("embedding_rate_limited", "429", retryable=True)
    )
    weak_chunk = RetrievedChunk(
        chunk_id="c-weak",
        document_id="d1",
        document_title="SmileCare Guide",
        content="Clinic opens Monday to Saturday.",
        page_start=1,
        page_end=1,
        section_title="Hours",
        chunk_type="text",
        fts_rank=0.01,
    )
    monkeypatch.setattr(ret_mod, "set_transaction_identity_and_agent", AsyncMock())
    monkeypatch.setattr(ret_mod, "search_fts_sql", AsyncMock(return_value=[weak_chunk]))

    r = ret_mod.HybridRetriever(db_manager=fake_db, embedding_client=failing_embedder, timeout_seconds=5.0)
    res = await r.retrieve(
        user_id=uuid.uuid4(),
        organization_id=uuid.uuid4(),
        agent_id=uuid.uuid4(),
        query="Do you offer laser hair removal?",
        mode="hybrid",
    )
    assert res.status == "insufficient"
    assert res.error_code == "embedding_rate_limited"


@pytest.mark.asyncio
async def test_ws_rejects_when_ingestion_active() -> None:
    from fastapi.testclient import TestClient
    from types import SimpleNamespace
    from app.config import Settings
    from app.main import create_app

    cfg = Settings(
        _env_file=None,
        app_env="test",
        deepgram_api_key="test-dg",
        groq_api_key="test-groq",
        supabase_url="https://example.supabase.co",
        supabase_jwt_secret="super-secret-jwt-key-for-testing-only-32chars",
    )
    app = create_app(cfg)
    with TestClient(app) as client:
        fake_user = MagicMock(user_id=uuid.uuid4())
        fake_agent = AgentConfig(
            agent_id=str(uuid.uuid4()),
            organization_id=str(uuid.uuid4()),
            name="Dental",
            system_prompt="p",
            greeting_message=None,
            voice_id="aura-asteria-en",
        )
        client.app.state.jwt_verifier = SimpleNamespace(verify_token=AsyncMock(return_value=fake_user))
        client.app.state.agent_loader = AsyncMock(return_value=(fake_agent, None))
        client.app.state.ingestion_coordinator = SimpleNamespace(is_busy=True, shutdown=AsyncMock())
        with client.websocket_connect("/ws", headers={"origin": "http://localhost:3000"}) as ws:
            ws.send_json({"type": "authenticate", "access_token": "tok", "agent_id": fake_agent.agent_id})
            msg = ws.receive_json()
    assert msg["type"] == "error"
    assert msg["code"] == "knowledge_ingestion_active"


@pytest.mark.asyncio
async def test_rag_interruption_during_retrieval_allows_next_turn() -> None:
    """Controlled delay proves interruption discards stale retrieval & next turn succeeds."""
    agent_cfg = AgentConfig(
        agent_id=str(uuid.uuid4()),
        organization_id=str(uuid.uuid4()),
        name="SmileCare",
        system_prompt="Prompt",
        greeting_message=None,
        voice_id="aura-asteria-en",
    )
    started_evt = asyncio.Event()
    release_evt = asyncio.Event()
    call_num = 0

    async def fake_retrieve(**_kwargs: object) -> RetrievalResult:
        nonlocal call_num
        call_num += 1
        if call_num == 1:
            started_evt.set()
            await release_evt.wait()
            return RetrievalResult(
                status="sufficient",
                chunks=[
                    RetrievedChunk("old", "d1", "OLD DOC", "Root canal ₹9,999", 1, 1, "Old", "text", source_label="S1")
                ],
            )
        return RetrievalResult(
            status="sufficient",
            chunks=[
                RetrievedChunk("new", "d2", "NEW DOC", "Consultation ₹500", 1, 1, "Fees", "text", source_label="S1")
            ],
        )

    retriever = MagicMock()
    retriever.retrieve = AsyncMock(side_effect=fake_retrieve)
    context = LLMContext(messages=[{"role": "system", "content": "Base"}])
    metrics = SessionMetrics(session_id="sess-rag-int")
    proc = _PreLLMEventProcessor(
        session_id="sess-rag-int",
        session_metrics=metrics,
        context=context,
        enable_interruption=True,
        retriever=retriever,
        user_id=uuid.uuid4(),
        agent_config=agent_cfg,
        has_ready_documents=True,
    )
    pushed: list[object] = []

    async def capture(frame: object, _direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
        pushed.append(frame)

    proc.push_frame = capture  # type: ignore[method-assign]

    # Turn 1 enters retrieval and blocks.
    context.set_messages([{"role": "system", "content": "Base"}, {"role": "user", "content": "Root canal price?"}])
    t1 = asyncio.create_task(proc.process_frame(LLMContextFrame(context=context), FrameDirection.DOWNSTREAM))
    await started_evt.wait()
    # User interrupts while retrieval is still in flight.
    metrics.invalidate_active_generation(reason="user_speech")
    release_evt.set()
    await t1
    assert pushed == []  # No stale knowledge_sources, no stale LLMContextFrame!

    # Turn 2 proceeds cleanly with fresh evidence only.
    context.set_messages([{"role": "system", "content": "Base"}, {"role": "user", "content": "Consultation fee?"}])
    await proc.process_frame(LLMContextFrame(context=context), FrameDirection.DOWNSTREAM)
    src_evts = [f for f in pushed if isinstance(f, OutputTransportMessageUrgentFrame) and f.message.get("type") == "knowledge_sources"]
    ctx_evts = [f for f in pushed if isinstance(f, LLMContextFrame)]
    assert len(src_evts) == 1
    assert src_evts[0].message["sources"][0]["document_title"] == "NEW DOC"
    assert len(ctx_evts) == 1
    assert "Consultation ₹500" in ctx_evts[0].context.get_messages()[1]["content"]
    assert "9,999" not in str(ctx_evts[0].context.get_messages())
