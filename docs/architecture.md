# AeroVoiceAI — Target System Architecture

This document defines the target architecture for upgrading AeroVoiceAI from a single-user prototype into a cloud-only, multi-tenant conversational voice AI platform (English-only initial release; multilingual support deferred).

For milestone scope and acceptance criteria, see [docs/roadmap.md](docs/roadmap.md).

> **Status legend:** Throughout this document, **Implemented** describes code currently active in `frontend/` and `backend/` (FastAPI + Pipecat, migrated from `cloud-backend/` in Milestone 1.7), and **Planned** describes future milestones. Legacy Node.js and Faster-Whisper directories remain preserved on `main` and in an external backup archive.

---

## 1. Current vs. target stack

| Layer | Existing (legacy) | Planned (target) |
| --- | --- | --- |
| Frontend | Next.js 16, React 19, TypeScript, Tailwind CSS 4 (`frontend/`) | Reuse existing Next.js app on Vercel; add Auth, Agents, Playground, and Sessions views |
| Backend runtime | Node.js, Express 5, `ws` (archived in M1.7) | Python 3.12, `uv`, FastAPI, single Uvicorn worker (`backend/`) on Render Free |
| Local mode | Faster-Whisper, llama.cpp, Kokoro TTS (archived in M1.7) | **Removed from active runtime** |
| Voice orchestration | Custom Node.js `EventEmitter` pipeline | Open-source Pipecat (`pipecat-ai[websocket,deepgram,groq]`, optional `[silero]`) |
| Transport | Raw bidirectional WebSocket (48 kHz in / 24 kHz out Int16 PCM) | Bidirectional WebSocket (`FastAPIWebsocketTransport`) with agreed framing & control events |
| STT | Deepgram Nova-3 (`en-IN`) | Deepgram Nova-3 (`language=en`) |
| LLM | Groq `openai/gpt-oss-20b` via OpenAI SDK | Groq `openai/gpt-oss-20b` (streaming + typed tool calling) |
| TTS | Deepgram Aura (`aura-asteria-en`, HTTP POST) | Deepgram Aura (`aura-asteria-en`) for English-only initial release |
| Database / Vector | Prisma + pgvector (`vector(384)`) + `local_vectors.json` | Supabase PostgreSQL + `pgvector` (`vector(768)`) + full-text search (RRF hybrid) |
| Auth & Storage | None | Supabase Auth + Supabase Storage (private tenant buckets + RLS) |
| Embeddings | Local `Xenova/all-MiniLM-L6-v2` (384-d) | `gemini-embedding-2` (768-d, MRL normalized) |
| Document parsing | `unpdf` (500-char regex chunks, no tables) | `pdfplumber` + `gemini-3.5-flash-lite` for complex/pricing tables |

---

## 2. Target system architecture

```mermaid
flowchart LR
    subgraph Client["Browser (Next.js on Vercel)"]
        UI["Agents / Playground / Sessions"]
        Audio["Web Audio API (Mic + Playback)"]
        AuthClient["Supabase Auth Client"]
    end

    subgraph Backend["backend (FastAPI + Pipecat on Render Free)"]
        WS["WebSocket Endpoint (/ws)"]
        Guard["Auth + Session Gate (max 1 active)"]
        Pipeline["Pipecat Pipeline"]
        RAG["Hybrid Retrieval (RRF)"]
        Tools["Allowlisted Tool Runner"]
        Ingest["Document Ingestion Worker (1 file at a time)"]
    end

    subgraph Providers["Cloud AI Providers"]
        DG_STT["Deepgram Nova-3 (en)"]
        Groq["Groq (openai/gpt-oss-20b)"]
        DG_TTS["Deepgram TTS (Aura EN)"]
        Gemini["Gemini (embedding-2 & 3.5-flash-lite)"]
    end

    subgraph Data["Supabase"]
        Auth["Supabase Auth (JWT)"]
        PG["PostgreSQL + pgvector (768-d) + FTS"]
        Storage["Private Storage Bucket"]
    end

    AuthClient <--> Auth
    UI <-->|"HTTPS (JWT)"| Backend
    Audio <-->|"WSS (PCM + JSON control)"| WS
    WS --> Guard --> Pipeline
    Pipeline <--> DG_STT
    Pipeline <--> Groq
    Pipeline <--> DG_TTS
    Pipeline --> RAG --> PG
    Pipeline --> Tools --> PG
    Ingest --> Storage
    Ingest --> Gemini
    Ingest --> PG
    Guard --> Auth
```

---

## 3. Repository structure

### Active structure (Milestone 1)

```text
AeroVoiceAI/
├── AGENTS.md                       # Project-wide agent & contributor instructions
├── README.md                       # Current FastAPI + Pipecat documentation
├── .gitignore
├── docs/
│   ├── roadmap.md                  # Agreed milestone roadmap (source of truth)
│   ├── architecture.md             # This document
│   └── benchmarks/
│       └── milestone-1-6.md        # Resource-constrained Docker benchmark report
├── frontend/                       # Next.js 16 + TypeScript app
└── backend/                        # Active FastAPI + Pipecat backend (migrated from cloud-backend/ in M1.7)
```

### `backend/` structure (expanded incrementally by milestone)

```text
backend/
├── pyproject.toml                  # uv-managed Python 3.12 dependencies
├── uv.lock
├── Dockerfile                      # Slim Python 3.12 image for Render Free & local 512 MB bench
├── .env.example                    # Safe placeholder configuration
├── app/
│   ├── main.py                     # FastAPI app, /health, CORS, lifespan, routers
│   ├── config.py                   # Typed settings loaded from environment
│   ├── session_manager.py          # Concurrency gate (max 1), duration cap, cleanup registry
│   ├── voice/
│   │   ├── pipeline.py             # Pipecat pipeline builder (STT -> LLM -> TTS) + TurnSense integration
│   │   ├── serializer.py           # WebSocket framing, control events, sample rates
│   │   ├── metrics.py              # Generation ownership & structured latency metrics
│   │   └── turnsense/              # Implemented in M4: state, decision, adaptive endpointing
│   ├── api/                        # Implemented in M2–M3: auth, orgs, agents, knowledge, voice
│   ├── rag/                        # Implemented in M3: pdfplumber/Gemini ingest + RRF retrieval
│   └── tools/                      # Planned in M5: dental booking + property search
└── tests/                          # pytest unit & integration tests (mocked providers)
```

---

## 4. Voice pipeline and session lifecycle

### Pipeline flow (Milestone 1 baseline)

```mermaid
sequenceDiagram
    participant B as Browser
    participant F as FastAPI /ws
    participant S as SessionManager
    participant P as Pipecat Pipeline
    participant D as Deepgram STT (nova-3, en)
    participant G as Groq (gpt-oss-20b)
    participant T as Deepgram TTS (Aura EN)

    B->>F: WSS connect (+ JWT in M2+)
    F->>S: Acquire slot (MAX_CONCURRENT_SESSIONS=1)
    alt Slot unavailable
        S-->>B: Close with error event (server busy)
    else Slot acquired
        F->>P: Build pipeline & load agent config
        B->>P: Binary Int16 PCM frames
        P->>D: Stream audio
        D-->>P: Interim & final transcripts
        P->>G: Stream conversation context (+ RAG/tools in M3/M5)
        G-->>P: Token stream / tool call deltas
        P->>T: Sentence-segmented text
        T-->>P: Raw PCM audio chunks
        P-->>B: Binary Int16 PCM + JSON events (transcript, timing, state)
        Note over B,P: Disconnect, error, or 180s cap
        B--xF: Close WebSocket
        F->>P: Cancel task & close STT/TTS sockets
        F->>S: Release slot
    end
```

### Audio & control framing contract (Milestone 1.3.2)

- **Inbound binary frames (client → server):** Raw signed 16-bit little-endian mono PCM (`linear16`) at **16 kHz** (recommended 640 bytes / 20 ms; browser-side resampling to avoid CPU-intensive resampling on Render Free 0.1 CPU).
- **Outbound binary frames (server → client, `audio_framing="gen_id_u32_be_pcm16"`, `protocol_version="1.3.2"`):** 4-byte unsigned `uint32` big-endian `generation_id` header followed by raw signed 16-bit little-endian mono PCM at **24 kHz** (no WAV header). Used consistently whether `ENABLE_INTERRUPTION` is `true` or `false`.
- **Text (JSON) frames:** Control and observability messages (`session_ready`, `transcript`, `turn_started`, `turn_completed`, `interruption`, `error`, `session_end`). `session_ready` includes `protocol_version`, `audio_framing`, and `interruption_enabled`.
- **WebSocket origin validation:** Explicitly validate the `Origin` header against `FRONTEND_URL` when the voice WebSocket endpoint is added (CORS middleware does not protect WebSocket upgrades).
- **Basic latency instrumentation:** Capture basic turn timings starting in Milestone 1 (STT finalization, LLM first token, TTS first byte) before full dashboard measurement in Milestone 6.
- **Session cleanup:** On WebSocket disconnect, unhandled exception, or `MAX_SESSION_DURATION_SECONDS` expiry, execute `task.cancel()`, explicitly close Deepgram STT/TTS connections, clear session buffers, and release the concurrency slot in a `finally` block.

---

## 5. Initial-release language scope (English-only)

- **STT:** `DeepgramSTTService` configured with `model="nova-3"`, `language="en"`, `smart_format=True`, `punctuate=True`. Validate recognition with Indian-accented English.
- **LLM:** Prompt templates instruct `openai/gpt-oss-20b` to respond in natural spoken English, keep replies concise, avoid markdown/special symbols, and format numbers/currencies cleanly for TTS.
  - Because `gpt-oss-20b` is a reasoning model, set `reasoning_effort="low"` for real-time voice turns to protect TTFT.
- **TTS:** Deepgram Aura (`aura-asteria-en`) via `DeepgramTTSService` at 24 kHz mono PCM16 LE.
- **Deferred:** Hindi and Hinglish support, automatic language switching, multilingual knowledge retrieval, multilingual interruption commands, and dynamic multilingual TTS routing are deferred to future development.

---

## 6. Interruption and turn detection strategy

- **Milestone 1 (implemented locally):** Supports Deepgram STT endpointing and optional server-side Silero VAD (`ENABLE_VAD`, using a shared stateless ONNX `InferenceSession` with isolated per-session mutable state), generation-owned audio framing, and immediate browser playback cancellation on barge-in (`ENABLE_INTERRUPTION=true`). `ENABLE_SMART_TURN` remains `false`.
- **Feasibility gate (passed in Milestone 1.6):** Silero VAD resource usage was benchmarked inside the 512 MiB / 0.1 vCPU Docker container and met the `< 450 MiB` ceiling with shared ONNX session reuse. Actual Render deployment validation remains pending.
- **Milestone 4 (full barge-in & VAD):**
  - Gate `SileroVADAnalyzer` behind `ENABLE_VAD`. Measure RAM/CPU overhead inside the 512 MB / 0.1 CPU container.
  - Assign monotonic `turn_id` to every user/assistant turn.
  - On barge-in: send an immediate JSON `interrupt` event so the browser clears scheduled Web Audio buffers, cancel active LLM generation and TTS synthesis in Pipecat, discard late audio tagged with stale `turn_id`, and mark the assistant message as interrupted in session history.
  - Process each new utterance exactly once; never auto-replay a write tool call (such as a booking).
  - **Optional experiment:** Benchmark Pipecat Smart Turn (`ENABLE_SMART_TURN`) against silence timeout on mid-sentence pauses and keep it only if it stays within the memory and CPU budget.

---

## 7. Multi-tenancy and authorization (Milestone 2 — Complete locally; live Supabase verified)

- **Ownership model:** Each organization has one owner (`organizations.owner_id`, referencing `auth.users(id) ON DELETE CASCADE` on Supabase). Every voice agent belongs to one organization (`agents.organization_id`, `ON DELETE CASCADE`). Two synthetic owner accounts are used for verification (dental clinic and real estate agency).
- **Authentication:** Browser signs in with Supabase Auth and sends a short-lived JWT (`Authorization: Bearer <token>`) to FastAPI REST endpoints (`/api/*`) and in the initial WebSocket `authenticate` JSON frame (`{"type":"authenticate","access_token":"...","agent_id":"..."}`). FastAPI verifies asymmetric JWT signatures (`ES256`/`RS256`/`EdDSA`) via Supabase JWKS (`{SUPABASE_URL}/auth/v1/.well-known/jwks.json`) with TTL caching and single refresh on key rotation (optional `HS256` fallback only when `SUPABASE_JWT_SECRET` is set).
- **Database roles:**
  - `MIGRATION_DATABASE_URL` (privileged role) is used **only** for Alembic migrations (`uv run alembic upgrade head`) and role provisioning (`backend/scripts/provision_runtime_role.sql`). It is excluded from the application runtime container.
  - `DATABASE_URL` connects as `aerovoice_runtime` (`LOGIN`, `NOSUPERUSER`, `NOCREATEDB`, `NOCREATEROLE`, `NOREPLICATION`, `NOBYPASSRLS`, `NOINHERIT`), with only `USAGE` on `public` and `SELECT, INSERT, UPDATE, DELETE` on `public.organizations` and `public.agents`. Direct privileges for `PUBLIC`, `anon`, and `authenticated` are revoked.
- **Transaction-local identity & RLS enforcement:** Every authenticated request calls `set_transaction_identity(session, user_id)`, which executes `set_config('app.current_user_id', :uid, true)` and `set_config('request.jwt.claims', :claims, true)`. Because `is_local = true`, PostgreSQL automatically clears both settings on commit or rollback, preventing tenant leakage across pooled connections. Missing or empty identity evaluates to `NULL` and fails closed under RLS.
- **Authenticated WebSocket & dynamic `AgentConfig` lifecycle:**
  1. `GET /ws` validates `Origin` (and TLS in `staging`/`production`), accepts the upgrade, and waits for the first JSON `authenticate` message within `WS_AUTH_TIMEOUT_SECONDS`.
  2. JWT verification and agent ownership/active-status checks run **before** any paid provider connection or concurrency slot is acquired.
  3. The agent row is loaded into an immutable `AgentConfig` snapshot inside a short transaction; the SQLAlchemy session and DB connection are **closed before** building the Pipecat pipeline or streaming audio.
  4. `SessionManager` tracks the active `agent_id` (preventing deletion of an in-use agent with HTTP 409) and enforces `MAX_CONCURRENT_SESSIONS=1`.
  5. `session_ready` includes `agent_id`, `agent_name`, and `voice_id`. Optional static `greeting_message` is queued once via `TTSSpeakFrame` (no LLM request required) and respects interruption.
- **Driver & pool tuning:** `asyncpg` uses `statement_cache_size=0` and `prepared_statement_cache_size=0` (Supavisor transaction-pooler compatible), SSL for non-local hosts, automatic percent-encoding of special characters in database credentials, and bounded pooling (`pool_size=2`, `max_overflow=1`, `pool_timeout=5`, `pool_pre_ping=True`).
- **Isolation:** Prompts, greetings, voice IDs, transcripts, and (in M3/M5) retrieved chunks and allowlisted tools are loaded per session and never shared across agents or organizations.

---

## 8. RAG and document ingestion architecture (Milestone 3+)

```mermaid
flowchart TD
    Upload["Upload TXT / PDF (<= 5 MB, <= 10 pages)"] --> Store["Save Original in Supabase Storage (private)"]
    Store --> Status["DB Record: status = processing"]
    Status --> Parse{"File Type / Complexity"}
    Parse -->|TXT| Direct["Direct UTF-8 Read"]
    Parse -->|Digital PDF| PdfPlumber["pdfplumber Text & Table Extraction"]
    Parse -->|Complex / Pricing Table| GeminiDoc["gemini-3.5-flash-lite Extraction"]
    Direct --> Chunk["Semantic Chunking (350-500 tokens, 50 overlap)"]
    PdfPlumber --> Chunk
    GeminiDoc --> Chunk
    Chunk --> Meta["Attach page number, table headers, currency, units"]
    Meta --> Embed["gemini-embedding-2 (output_dimensionality=768)"]
    Embed --> Save["Insert into document_chunks (pgvector + tsvector)"]
    Save --> Ready["status = ready (or failed with manual retry)"]
```

- **Ingestion constraints:** Process one file at a time to stay inside 512 MB RAM. Validate extracted prices against the source PDF before indexing; flag unreadable rows instead of guessing.
- **Hybrid retrieval (query time):**
  - Skip retrieval for greetings and simple acknowledgments.
  - Run cosine similarity search (`pgvector`, 768-d, scoped by `organization_id` and assigned `document_id`) and PostgreSQL full-text search (`tsvector`).
  - Merge ranked results with Reciprocal Rank Fusion (RRF) and pass the top 3–5 distinct chunks with page references to the LLM.
  - If evidence is absent, instruct the model to state that the information is not available.
  - Soft/hard-deleted documents are immediately excluded from retrieval queries.

---

## 9. Tool calling architecture (Milestone 5+)

- Tools are typed, allowlisted per agent in the database, and validated server-side with Pydantic before execution.
- Every tool invocation logs `session_id`, `turn_id`, tool name, redacted arguments, outcome, and latency.
- **Dental receptionist tools:**
  - `get_available_slots` (read-only) — queries live Supabase availability.
  - `book_appointment` (write) — requires explicit user confirmation (invalidated if service, date, or time changes), uses a unique constraint on slot + idempotency key, rechecks availability in a transaction, and reports success only after commit.
- **Real estate assistant tools:**
  - `search_properties` (read-only) — filters live listings by location, bedrooms, budget, and availability.
  - `get_property` (read-only) — fetches current listing details by ID.
- Agent tool boundaries are enforced server-side (e.g., the real estate agent cannot invoke dental tools).

---

## 10. Database design (planned Supabase schema)

```mermaid
erDiagram
    organizations ||--o{ agents : owns
    organizations ||--o{ documents : owns
    organizations ||--o{ sessions : owns
    organizations ||--o{ appointment_slots : defines
    organizations ||--o{ properties : lists
    agents ||--o{ agent_documents : accesses
    documents ||--o{ agent_documents : assigned_to
    documents ||--o{ document_chunks : split_into
    agents ||--o{ sessions : handles
    sessions ||--o{ turns : records
    sessions ||--o{ tool_calls : executes
    appointment_slots ||--o| bookings : reserves

    organizations {
        uuid id PK
        uuid owner_user_id UK
        text name
        timestamptz created_at
    }
    agents {
        uuid id PK
        uuid organization_id FK
        text name
        text system_prompt
        text greeting
        text voice_id
        text language_mode
        text_array allowed_tools
        timestamptz updated_at
    }
    documents {
        uuid id PK
        uuid organization_id FK
        text filename
        text storage_path
        text status
        int page_count
        timestamptz created_at
    }
    document_chunks {
        uuid id PK
        uuid organization_id FK
        uuid document_id FK
        text content
        int page_number
        text embedding_model
        vector_768 embedding
        tsvector fts
    }
    sessions {
        uuid id PK
        uuid organization_id FK
        uuid agent_id FK
        text status
        timestamptz started_at
        timestamptz ended_at
    }
    turns {
        uuid id PK
        uuid session_id FK
        int turn_index
        text role
        text content
        bool interrupted
        jsonb citations
        jsonb metrics
        timestamptz created_at
    }
    tool_calls {
        uuid id PK
        uuid session_id FK
        uuid turn_id FK
        text tool_name
        jsonb arguments_redacted
        jsonb result
        text status
        int duration_ms
    }
```

- All tenant-owned tables carry `organization_id` and RLS policies scoped to `auth.uid()`.
- `document_chunks` uses `vector(768)` (matching `gemini-embedding-2` with `output_dimensionality=768`) plus an HNSW or IVFFlat index as row count warrants, and a GIN index on `fts`.
- `bookings` enforces a unique constraint on `slot_id` (for active bookings) and `idempotency_key`.

---

## 11. Observability and deployment strategy

- **Logging:** Structured JSON/key-value logs with `session_id`, `turn_id`, event type, and latency. No raw audio or secrets.
- **Latency metrics (Milestone 6):**
  - Browser clock: speech-end → first audible playback; barge-in onset → playback stop.
  - Server clock: STT finalization, LLM first token (TTFT), TTS first byte (TTFB), tool duration.
  - Separate cold-start timings from warm sessions.
- **Health check:** `GET /health` returns service status and active session count (without hitting paid AI APIs).
- **Deployment:**
  - Frontend: Vercel (HTTPS, `NEXT_PUBLIC_BACKEND_URL` pointing to Render WSS backend, Supabase anon/publishable key only).
  - Backend: Render Free Docker web service (512 MB RAM, 0.1 vCPU, `--workers 1`, HTTPS/WSS, explicit CORS allowed origins matching the Vercel frontend).

---

## 12. Migration and rollback strategy

1. **Preserve legacy baseline:** Legacy Node.js and Faster-Whisper directories remain preserved on `main` and in an external backup archive. The active FastAPI + Pipecat backend lives at `backend/` on `feature/cloud-platform`.
2. **Benchmark gate (Milestone 1.6 — passed locally):** Benchmarked inside Docker with `--memory=512m --memory-swap=512m --cpus=0.1`. Verified peak RAM `< 130 MiB`, stable English conversations, shared stateless Silero ONNX session (`+0.043 MiB/cycle` over 50 mocked cycles), and zero leaking sockets across 5 live reconnects. See [docs/benchmarks/milestone-1-6.md](benchmarks/milestone-1-6.md). Actual Render deployment validation remains pending.
3. **Fallback option:** If Pipecat exceeds the 512 MB / 0.1 CPU budget on Render Free during deployment validation, restore the legacy Node.js cloud orchestrator from `main`/external backup after fixing its socket leaks and run only one deployed backend.
4. **Rollback:** If a production deployment on `feature/cloud-platform` regresses, revert Render/Vercel to the previous known-good deployment/commit on `main`. Database migrations are additive and forward-compatible where possible.
