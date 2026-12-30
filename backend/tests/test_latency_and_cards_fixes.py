"""Focused tests for ack-overlap continuation, hybrid SQL CTE retrieval, and history compaction."""

from __future__ import annotations

import asyncio
import json
import uuid
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from pipecat.frames.frames import (
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    TTSAudioRawFrame,
    TTSStoppedFrame,
)

from app.rag.retrieval import HybridRetriever, RetrievedChunk, search_hybrid_sql
from app.voice.pipeline import compact_historical_knowledge_results
from app.voice.serializer import GenerationOwnedOutputTransport


class _FakeResult:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows = rows

    def mappings(self) -> "_FakeResult":
        return self

    def all(self) -> list[dict[str, Any]]:
        return self._rows


class _FakeSession:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows
        self.executed: list[tuple[str, dict[str, Any]]] = []

    async def execute(self, sql: Any, params: dict[str, Any] | None = None) -> _FakeResult:
        text_sql = str(sql)
        self.executed.append((text_sql, params or {}))
        if "UNION ALL" in text_sql:
            return _FakeResult(self.rows)
        return _FakeResult([])

    async def __aenter__(self) -> "_FakeSession":
        return self

    async def __aexit__(self, *args: Any) -> None:
        return None

    def begin(self) -> "_FakeSession":
        return self


@pytest.mark.asyncio
async def test_function_call_frames_bypass_paced_audio_queue() -> None:
    """FunctionCallInProgressFrame/ResultFrame bypass MediaSender.handle_sync_frame."""
    transport = object.__new__(GenerationOwnedOutputTransport)
    pushed: list[Any] = []
    synced: list[Any] = []

    class _FakeSender:
        _destination = None
        _audio_queue = asyncio.Queue()

        async def handle_sync_frame(self, frame: Any) -> None:
            synced.append(frame)

        async def handle_audio_frame(self, frame: Any) -> None:
            pass

        async def handle_tts_stopped(self, frame: Any) -> None:
            pass

    async def _push(frame: Any, direction: Any = None) -> None:
        pushed.append(frame)

    transport._media_sender = lambda _f: _FakeSender()  # type: ignore[method-assign]
    transport.push_frame = _push  # type: ignore[method-assign]

    in_prog = FunctionCallInProgressFrame(
        function_name="search_knowledge",
        tool_call_id="tc-1",
        arguments={"query": "hours"},
    )
    result = FunctionCallResultFrame(
        function_name="search_knowledge",
        tool_call_id="tc-1",
        arguments={"query": "hours"},
        result={"status": "found"},
    )

    await transport._handle_frame(in_prog)
    await transport._handle_frame(result)

    assert pushed == [in_prog, result]
    assert synced == []


@pytest.mark.asyncio
async def test_hybrid_sql_executes_single_round_trip_and_splits_candidates() -> None:
    """search_hybrid_sql uses one SQL execute returning tagged semantic + fts rows."""
    org_id = uuid.uuid4()
    agent_id = uuid.uuid4()
    rows = [
        {
            "source_kind": "semantic",
            "chunk_id": "c1",
            "document_id": "d1",
            "document_title": "Clinic Guide",
            "content": "Opening hours: 9 AM to 7 PM Monday to Saturday.",
            "page_start": 1,
            "page_end": 1,
            "section_title": "Hours",
            "chunk_type": "text",
            "chunk_index": 0,
            "numerical_status": "not_applicable",
            "semantic_distance": 0.12,
            "fts_rank": None,
        },
        {
            "source_kind": "fts",
            "chunk_id": "c1",
            "document_id": "d1",
            "document_title": "Clinic Guide",
            "content": "Opening hours: 9 AM to 7 PM Monday to Saturday.",
            "page_start": 1,
            "page_end": 1,
            "section_title": "Hours",
            "chunk_type": "text",
            "chunk_index": 0,
            "numerical_status": "not_applicable",
            "semantic_distance": None,
            "fts_rank": 0.85,
        },
    ]
    sess = _FakeSession(rows)
    sem, fts = await search_hybrid_sql(
        sess,  # type: ignore[arg-type]
        organization_id=org_id,
        agent_id=agent_id,
        query="opening hours",
        query_vector=[0.1, 0.2, 0.3],
        limit=10,
    )
    assert len(sess.executed) == 1
    sql_text, params = sess.executed[0]
    assert "c.organization_id = :org_id" in sql_text
    assert "c.agent_id = :agent_id" in sql_text
    assert "d.status = 'ready'" in sql_text
    assert params["org_id"] == org_id
    assert params["agent_id"] == agent_id
    assert len(sem) == 1 and sem[0].semantic_distance == pytest.approx(0.12)
    assert len(fts) == 1 and fts[0].fts_rank == pytest.approx(0.85)


@pytest.mark.asyncio
async def test_hybrid_retriever_uses_two_sql_executes_total_with_rls() -> None:
    """HybridRetriever executes set_transaction_identity_and_agent + 1 hybrid CTE query."""
    rows = [
        {
            "source_kind": "semantic",
            "chunk_id": "c1",
            "document_id": "d1",
            "document_title": "Guide",
            "content": "Consultation fee is INR 500.",
            "page_start": 1,
            "page_end": 1,
            "section_title": "Pricing",
            "chunk_type": "text",
            "chunk_index": 0,
            "numerical_status": "verified",
            "semantic_distance": 0.15,
            "fts_rank": None,
        },
        {
            "source_kind": "fts",
            "chunk_id": "c1",
            "document_id": "d1",
            "document_title": "Guide",
            "content": "Consultation fee is INR 500.",
            "page_start": 1,
            "page_end": 1,
            "section_title": "Pricing",
            "chunk_type": "text",
            "chunk_index": 0,
            "numerical_status": "verified",
            "semantic_distance": None,
            "fts_rank": 0.9,
        },
    ]
    sess = _FakeSession(rows)
    db = MagicMock()
    db.is_configured = True
    db.session_factory.return_value = lambda: sess

    embedder = MagicMock()
    embedder.embed_query = AsyncMock(return_value=[0.1, 0.2, 0.3])

    retriever = HybridRetriever(
        db_manager=db,
        embedding_client=embedder,
        timeout_seconds=5.0,
    )
    res = await retriever.retrieve(
        user_id=uuid.uuid4(),
        organization_id=uuid.uuid4(),
        agent_id=uuid.uuid4(),
        query="consultation fee",
        mode="hybrid",
    )
    assert res.status == "sufficient"
    assert len(res.chunks) == 1
    assert len(sess.executed) == 2
    assert "set_config" in sess.executed[0][0]
    assert "UNION ALL" in sess.executed[1][0]


def test_compact_historical_knowledge_results_preserves_trailing_and_links() -> None:
    """Only older already-answered search_knowledge tool evidence is compacted."""
    old_payload = json.dumps(
        {
            "status": "found",
            "evidence_sufficient": True,
            "evidence_status": "sufficient",
            "evidence": [{"text": "Old long excerpt " * 30, "source": "doc.pdf", "page": 1}],
            "summary": "1 evidence excerpt(s)",
        }
    )
    active_payload = json.dumps(
        {
            "status": "found",
            "evidence_sufficient": True,
            "evidence_status": "sufficient",
            "evidence": [{"text": "Current clinic address excerpt", "source": "doc.pdf", "page": 2}],
            "summary": "1 evidence excerpt(s)",
        }
    )
    messages = [
        {"role": "user", "content": "How much is a consultation?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "search_knowledge", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "search_knowledge", "content": old_payload},
        {"role": "assistant", "content": "A consultation is 500 rupees."},
        {"role": "user", "content": "Where is the clinic?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "search_knowledge", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "c2", "name": "search_knowledge", "content": active_payload},
    ]

    compacted = compact_historical_knowledge_results(messages)
    old_parsed = json.loads(compacted[2]["content"])
    active_parsed = json.loads(compacted[6]["content"])

    assert compacted[2]["tool_call_id"] == "c1"
    assert old_parsed["compacted"] is True
    assert old_parsed["evidence"] == []
    assert compacted[3]["content"] == "A consultation is 500 rupees."

    assert compacted[6]["tool_call_id"] == "c2"
    assert active_parsed.get("compacted") is not True
    assert active_parsed["evidence"][0]["text"] == "Current clinic address excerpt"
