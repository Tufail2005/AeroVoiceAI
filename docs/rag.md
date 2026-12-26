# AeroVoiceAI — Document Knowledge Base & Hybrid RAG (Milestone 3)

## Overview

Milestone 3 adds agent-scoped private knowledge bases using **Supabase Storage**, **PostgreSQL + pgvector (`vector(768)`)**, **PostgreSQL full-text search (GIN `tsvector`)**, **Gemini Embedding 2**, **Gemini 3.5 Flash-Lite** (selective complex-page extraction), and **Reciprocal Rank Fusion (RRF)** integrated directly into the real-time Pipecat voice pipeline.

No LangChain, Redis, Celery, local embedding models, or separate worker services are used.

## Architecture

```mermaid
flowchart TD
    Upload["Upload PDF / TXT (<= 5 MB, <= 30 pages)"] --> Validate["Byte, MIME, Signature & SHA-256 Validation"]
    Validate --> Store["Supabase Storage Private Bucket (agent-knowledge)"]
    Store --> DBPending["PostgreSQL documents (status=pending)"]
    DBPending --> Coordinator["Single-Process Coordinator (1 active job)"]
    Coordinator --> Extract{"Extraction Strategy"}
    Extract -->|TXT| Txt["Direct UTF-8 / BOM Parser"]
    Extract -->|Digital PDF| Pdf["pdfplumber (page-by-page, flush_cache)"]
    Extract -->|Complex Page| GeminiDoc["Gemini 3.5 Flash-Lite (JSON schema)"]
    Txt --> Chunk["Structure-Aware Chunker (350-500 tok, 50 overlap)"]
    Pdf --> Chunk
    GeminiDoc --> Chunk
    Chunk --> Embed["Gemini Embedding 2 (768-d, 1 vector/chunk)"]
    Embed --> Persist["Atomic Tx: document_chunks + status=ready"]
```

## Retrieval & Voice Integration

```mermaid
sequenceDiagram
    participant U as User (Audio)
    participant P as Pre-LLM Processor
    participant R as HybridRetriever
    participant G as Gemini Embedding 2
    participant PG as PostgreSQL (RLS + Agent Scope)
    participant L as Groq GPT-OSS-20B
    participant UI as Browser Playground

    U->>P: Committed user turn
    P->>P: should_retrieve(text, has_ready_documents)
    alt Greeting / Filler / No Docs
        P-->>L: Ordinary turn (no embedding call)
    else Knowledge Question
        P->>R: expand_followup_query + retrieve()
        R->>G: embed_query (no DB TX held)
        R->>PG: Short TX: set_config(user_id, agent_id)
        PG-->>R: Top 10 Cosine + Top 10 FTS (status='ready')
        R-->>P: RRF Fused Top 3-5 + Evidence Status
        P-->>UI: knowledge_sources JSON event (gen-scoped)
        P-->>L: Ephemeral per-turn untrusted evidence context
    end
```

## Key Design Decisions

- **Strict Isolation:** Composite foreign keys (`(agent_id, organization_id)` and `(document_id, agent_id, organization_id)`), PostgreSQL RLS on `documents` and `document_chunks`, transaction-local `app.current_user_id` and `app.current_agent_id`, and SQL filtering (`status = 'ready'`) *before* ranking.
- **Storage Security:** Private bucket `agent-knowledge` with server-generated keys: `organizations/{org_id}/agents/{agent_id}/documents/{doc_id}/source.{pdf|txt}`. No permanent public URLs. Agent deletion cleans up associated Storage objects.
- **Embedding Provenance:** `gemini-embedding-2` REST API (`outputDimensionality=768`, verified unit-normalized `l2_norm=1.0`). Document format: `title: {title} | text: {content}`. Query format: `task: search result | query: {query}`.
- **Ephemeral Context:** Retrieved excerpts are injected into a fresh per-turn `LLMContext` and never permanently appended to conversation history.
- **Admission Control:** `RAG_DEFER_INGESTION_DURING_CALL=true` returns HTTP `409 voice_session_active` when uploading or retrying while a voice call is active under 512 MiB / 0.1 vCPU constraints.
- **Lightweight REST Integration:** Uses existing `httpx` instead of adding `google-genai` to keep Docker image and RAM overhead minimal.
- **Exact Cosine Search:** Starts with exact `pgvector` `<=>` cosine distance (no HNSW/IVFFlat until dataset scale warrants benchmarking).

## Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | *(required for RAG)* | Server-side Gemini API key |
| `GEMINI_EMBEDDING_MODEL` | `gemini-embedding-2` | Embedding model |
| `GEMINI_EMBEDDING_DIMENSIONS` | `768` | Output vector dimensions |
| `GEMINI_DOCUMENT_MODEL` | `gemini-3.5-flash-lite` | Complex PDF extraction model |
| `SUPABASE_STORAGE_BUCKET` | `agent-knowledge` | Private Supabase Storage bucket |
| `MAX_UPLOAD_SIZE_MB` | `5` | Max upload size |
| `MAX_DOCUMENT_PAGES` | `30` | Max PDF page count |
| `RAG_ENABLED` | `true` | Enable per-turn voice RAG |
| `RAG_DEFER_INGESTION_DURING_CALL` | `true` | Prevent ingestion contention during voice calls |
