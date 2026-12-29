# AGENTS.md

Project-wide instructions for AI coding agents and contributors working in **AeroVoiceAI**.

## Source of truth & current status

- Roadmap: [docs/roadmap.md](docs/roadmap.md) (branch: `feature/cloud-platform`).
- Architecture: [docs/architecture.md](docs/architecture.md).
- **Active runtime:** `frontend/` (Next.js 16 + TypeScript) and `backend/` (FastAPI + Python 3.12 + `uv` + open-source Pipecat, migrated from `cloud-backend/` in Milestone 1.7). Legacy Node.js and Faster-Whisper directories were archived outside the repository during consolidation. Milestones 1–6 and **Milestone 7.1** (production readiness: idle session timeout, proxy-aware per-user rate limiting, non-consuming daily quota checks, `session_end` close-ordering fix in `GenerationOwnedWebsocketTransport`, decoupled telemetry finalization, lazy Pipecat imports, non-root dynamic-`$PORT` Dockerfile, `render.yaml` Blueprint with `autoDeployTrigger: off`, Next.js security headers & strict prod URL validation, 307s Docker endurance pass, cold-start full lifecycle benchmark, and 3 live M6 voice-to-dashboard sessions + 9 verified screenshots) are **complete locally** on `feature/cloud-platform`. See [docs/deployment.md](docs/deployment.md), [docs/production-checklist.md](docs/production-checklist.md), and [docs/benchmarks/milestone-7-1.md](docs/benchmarks/milestone-7-1.md).

Do not mark any feature or milestone complete until it has been run and verified against its acceptance criteria.

## Architecture boundaries

- **Frontend (`frontend/`):** Next.js 16, React 19, TypeScript, Tailwind CSS 4. Deployed on Vercel. Communicates with the backend over HTTPS/WSS. Reuse compatible browser audio/UI logic; avoid adding server-side voice orchestration to Next.js.
- **Backend (`backend/`):** Python 3.12, `uv`, FastAPI, single Uvicorn worker, open-source Pipecat (`==1.19.0`). Deployed on Render Free.
  - STT: Native Pipecat `DeepgramSTTService` (`nova-3`, `language=en-IN` configured via `.env`/`render.yaml`, `STT_PRIMARY_PROVIDER=deepgram`, `STT_FALLBACK_ENABLED=false`, bypassing `ResilientSTTService`/`GeminiLiveSTTService`). Optional Gemini Live STT remains disabled in `backend/app/voice/stt_provider.py`.
  - LLM: Configurable failover chain (`ResilientLLMService` via OpenAI-compatible APIs, `max_retries=0`) — default `gemini` `gemini-3.5-flash-lite` (`reasoning_effort="minimal"`) → `gemini` `gemini-3.1-flash-lite` (`reasoning_effort="minimal"`) → `groq` `openai/gpt-oss-20b` (`reasoning_effort="low"`) → deterministic spoken apology. Groq-only compatibility is preserved when `LLM_PRIMARY_PROVIDER` is unset.
  - TTS: Deepgram Aura-2 (`aura-2-vesta-en`, optional `DEEPGRAM_TTS_SPEED=1.0`; legacy `aura-asteria-en` supported) for English-only initial release. (Hindi, Hinglish, and dynamic language routing are deferred.)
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
