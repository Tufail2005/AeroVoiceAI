# AGENTS.md

Project-wide instructions for AI coding agents and contributors working in **AeroVoiceAI**.

## Source of truth & current status

- Roadmap: [docs/roadmap.md](docs/roadmap.md) (branch: `feature/cloud-platform`).
- Architecture: [docs/architecture.md](docs/architecture.md).
- **Active runtime:** `frontend/` (Next.js 16 + TypeScript) and `backend/` (FastAPI + Python 3.12 + `uv` + open-source Pipecat, migrated from `cloud-backend/` in Milestone 1.7). Legacy Node.js and Faster-Whisper directories were archived outside the repository during consolidation. Milestone 1 is complete locally (English-only voice pipeline with Silero VAD using a shared stateless ONNX session and isolated per-session mutable state, interruption handling, session lifecycle resilience, cold-start timeout handling, and resource-constrained Docker benchmarking). Milestone 2 (SQLAlchemy 2.x async + Alembic, organizations/agents schema, Supabase JWT verification, transaction-local RLS with `aerovoice_runtime`, agent CRUD APIs, authenticated `/ws` + dynamic `AgentConfig` + static greeting, and frontend Auth/Agents/Playground) is complete locally with live Supabase integration verified. Milestone 3 (document knowledge base, private `agent-knowledge` Storage, `0002_documents_and_rag` pgvector + GIN FTS + RLS, PDF/TXT extraction + selective Gemini 3.5 Flash-Lite scanned-PDF parsing, structure-aware chunking, `gemini-embedding-2` 768-d embeddings, single-TX hybrid RRF retrieval with evidence-aware grounding rules, Pipecat RAG integration, Knowledge UI + source references, bidirectional admission control, live RAG voice + Groq grounding verification, isolated Playwright 8/8 screenshots, and real-workload Docker `512 MiB` / `0.1 vCPU` benchmark peaking at `279.98 MiB`) is **complete locally** (see [docs/benchmarks/milestone-3.md](docs/benchmarks/milestone-3.md)). **Milestone 4** (TurnSense: context-aware interruption decision engine with 300 ms delayed pause, reversible cursor-tracked browser playback recovery, adaptive English endpointing, Smart Turn V3 feasibility assessment with `ENABLE_SMART_TURN=false`, 51-scenario synthetic evaluation harness, separated retrieval cancellation metrics, isolated Playwright Chromium event-driven playback acknowledgement verification, real Silero `stop_secs` comparison, manual human microphone review, and 305s constrained Docker endurance + 5-reconnect benchmark peaking at `164.39 MiB` under `512 MiB` / `0.1 vCPU` with mocked providers) is **complete locally** (see [docs/turnsense.md](docs/turnsense.md) and [docs/benchmarks/milestone-4.md](docs/benchmarks/milestone-4.md)). **Milestone 5** (business tools) is the next development target. Observed manual RAG latency, real-world acoustic/backchannel reliability, deployment-region latency, and Render validation remain open for deployment benchmarking (Milestone 7). Milestone 1.4 (multilingual support) is deferred. Business tools (Milestone 5) have not been implemented yet.

Do not mark any feature or milestone complete until it has been run and verified against its acceptance criteria.

## Architecture boundaries

- **Frontend (`frontend/`):** Next.js 16, React 19, TypeScript, Tailwind CSS 4. Deployed on Vercel. Communicates with the backend over HTTPS/WSS. Reuse compatible browser audio/UI logic; avoid adding server-side voice orchestration to Next.js.
- **Backend (`backend/`):** Python 3.12, `uv`, FastAPI, single Uvicorn worker, open-source Pipecat (`==1.19.0`). Deployed on Render Free.
  - STT: Deepgram Nova-3 (`language=en`).
  - LLM: Groq `openai/gpt-oss-20b` (streaming, tool calling, `reasoning_effort="low"` for voice latency).
  - TTS: Deepgram Aura (`aura-asteria-en`) for English-only initial release. (Hindi, Hinglish, and dynamic language routing are deferred.)
  - Database, Auth, Storage: Supabase PostgreSQL + `pgvector`, Supabase Auth, Supabase Storage.
  - Embeddings: `gemini-embedding-2` (768 dimensions).
  - Document parsing: `pdfplumber` + `gemini-3.5-flash-lite` for complex/pricing tables.
- **Forbidden in `backend/`:** Local Whisper, Kokoro, llama.cpp, CUDA/cuDNN DLLs, local transformer embedding models (`@xenova/transformers` / `sentence-transformers`), or paid voice orchestration platforms.

## Coding conventions

- **Smallest complete change:** Prefer standard library, existing repo patterns, and installed dependencies over custom wrappers or speculative abstractions.
- **Python (`backend/`):**
  - Python 3.12 managed by `uv` (`pyproject.toml` + `uv.lock`).
  - Full type hints, `async`/`await` for all network and I/O paths; never block the asyncio event loop with CPU-heavy parsing or synchronous HTTP calls.
  - Use Pipecat's current `Settings` classes (e.g., `DeepgramSTTService.Settings`, `DeepgramTTSService.Settings`) rather than deprecated `LiveOptions`.
  - Keep structured logging concise and scoped with a `session_id` and `turn_id`. Never log raw audio, secrets, or sensitive tool arguments.
- **TypeScript (`frontend/`):**
  - Strict TypeScript (`strict: true`). Keep browser WebSocket and Web Audio state in refs when accessed inside audio callbacks to avoid stale closures.
  - Do not introduce new LiveKit dependencies; legacy LiveKit packages should be cleaned up only in a scoped change.
- **Data & SQL:**
  - Always derive tenant/organization identity from the verified Supabase Auth JWT on the server—never trust client-supplied `organization_id` or `owner_id`.
  - Enforce Supabase Row-Level Security (RLS) on all tenant tables and private storage buckets.
  - Use parameterized queries exclusively; never interpolate strings into SQL.

## Security and environment rules

- **Secrets:** Never expose, print, log, overwrite, or commit `.env` files, API keys, service role keys, or tokens. Inspect variable names only.
- **Environment files:**
  - Preserve existing `backend/.env` and `frontend/.env`.
  - Keep `backend/.env.example` updated with empty/safe placeholder values whenever a new environment variable is added.
  - Keep all real `.env` and `.env.*` files excluded from Git.
- **Server-side credentials:** Provider API keys (`DEEPGRAM_API_KEY`, `GROQ_API_KEY`, `GEMINI_API_KEY`, `SUPABASE_SECRET_KEY`, `DATABASE_URL`) live exclusively in the backend environment—never in `NEXT_PUBLIC_*` frontend variables.
- **Untrusted inputs:** Validate WebSocket payloads, file uploads (type, size ≤ 5 MB, PDF page count ≤ 10), tool arguments, and agent ownership at every trust boundary.

## Resource constraints (Render Free)

- Memory limit: **512 MB RAM** (target peak RSS **< 450 MB** with headroom).
- CPU limit: **0.1 vCPU**.
- Process model: **Single Uvicorn worker** (`--workers 1`).
- Concurrency: **1 active voice session** initially (`MAX_CONCURRENT_SESSIONS=1`); reject additional connections cleanly with a clear error/close code.
- Call duration cap: **180 seconds** (`MAX_SESSION_DURATION_SECONDS=180`), temporarily raised only for local endurance tests.
- Memory hygiene: Always close provider WebSockets/HTTP streams and cancel Pipecat tasks on disconnect, error, or timeout. Do not keep unbounded conversation histories or raw audio in RAM.
- Heavy optional ML models (e.g., Silero VAD, Smart Turn) must be gated behind feature flags (`ENABLE_VAD`, `ENABLE_SMART_TURN`) and benchmarked under container limits before enabling by default.

## Testing requirements

- Every non-trivial change (new branches, parsers, tool validation, auth/RLS checks, session lifecycle) must include automated tests or a deterministic self-check script.
- Backend tests run with `pytest` via `uv run pytest` without requiring live paid APIs (mock external providers where possible).
- Frontend checks: `npm run lint` and `npm run build` in `frontend/`.
- Resource validation for Milestone 1 must run inside Docker with hard limits (`--memory=512m --memory-swap=512m --cpus=0.1`) and verify:
  - Peak memory < 450 MB.
  - Stable bidirectional audio playback for English conversations (including Indian-accented English).
  - Clean disconnect and zero accumulating provider sockets across 5 consecutive reconnects.
- Keep live provider smoke tests manual and minimal to avoid unnecessary quota usage.

## Milestone execution rules

- Work strictly one milestone at a time on `feature/cloud-platform`.
- Do not implement features belonging to future milestones.
- Do not commit, push, or deploy automatically without explicit user approval.
- Do not modify existing Render/Vercel deployment configs or delete legacy code until explicitly approved after Milestone 1 verification.
- Document known gaps and unverified items explicitly rather than assuming they pass.

## Definition of done

A task or milestone is done only when:

1. All milestone acceptance checks in [docs/roadmap.md](docs/roadmap.md) are executed and pass.
2. Code conforms to architecture boundaries and security/resource rules above.
3. No secrets are committed, logged, or exposed; `.env.example` reflects any new config keys.
4. Tests, linting/type checks, and (where applicable) resource-constrained Docker benchmarks pass with recorded metrics.
5. Documentation accurately distinguishes implemented vs. planned behavior.
