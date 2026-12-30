# AeroVoiceAI

Real-time English voice assistant built with a Next.js frontend and a FastAPI + Pipecat streaming backend over WebSockets.

> **Current status:** Milestones 1–6 and **Milestone 7.1 (Production Readiness)** are **complete locally** on `feature/cloud-platform` (not yet deployed). See [docs/deployment.md](docs/deployment.md), [docs/production-checklist.md](docs/production-checklist.md), [docs/observability.md](docs/observability.md), and [docs/benchmarks/milestone-7-1.md](docs/benchmarks/milestone-7-1.md). Milestone 1.4 (multilingual support) is **deferred**.

## Implemented Features

- **Streaming English voice loop:** Browser `AudioWorklet` (16 kHz mono PCM16 LE) → WebSocket (`/ws`) → Deepgram Nova-3 (`language=en`) → Groq `openai/gpt-oss-20b` (`reasoning_effort="low"`) → Deepgram Aura (`aura-asteria-en`, 24 kHz mono PCM16 LE) → Web Audio playback.
- **Generation-owned audio framing:** 4-byte big-endian `generation_id` header on outbound PCM frames plus JSON control events (`session_ready`, `turn_started`, `turn_completed`, `interruption`, `playback_completed`, `error`, `session_end`).
- **Turn handling & interruption:** Optional server-side Silero VAD (`ENABLE_VAD=true`) with a shared stateless ONNX `InferenceSession` and isolated per-session mutable VAD state; immediate browser playback cancellation on barge-in.
- **Session lifecycle resilience:** Single-worker concurrency cap (`MAX_CONCURRENT_SESSIONS=1`), call duration cap (`MAX_SESSION_DURATION_SECONDS=180`), sanitized provider error mapping, bounded backpressure, origin validation, and idempotent cleanup.
- **Cold-start reliability:** Separate WebSocket handshake (`60 s`) and `session_ready` (`30 s`) timeouts with distinct UI states (`Connecting to server…`, `Initializing voice engine…`).
- **Multi-tenancy & agents (Milestone 2):** Supabase Auth (email/password JWT verification via JWKS with optional HS256 fallback), single-owner `organizations` and `agents` schema (Alembic + SQLAlchemy 2.x async), transaction-local RLS enforced via the least-privileged `aerovoice_runtime` role, authenticated REST CRUD (`/api/me`, `/api/voices`, `/api/organizations`, `/api/agents`), authenticated `/ws` loading immutable `AgentConfig` snapshots (DB session closed before streaming), optional static greetings via `TTSSpeakFrame`, and Auth/Agents/Playground UI.
- **Privacy-safe logging:** Structured JSON logs scoped by `session_id` / `turn_id` without logging raw audio, transcripts (unless `ENABLE_DIAGNOSTIC_LOGS=true`), or secrets.

### Planned (Not Yet Implemented)

- **Milestone 7 (Next):** Render and Vercel deployment validation, region co-location, and full 18-scenario live browser checklist.
- **Deferred:** Hindi / Hinglish multilingual support (deferred from Milestone 1.4).

## Architecture

```mermaid
flowchart LR
    Browser["Browser (Next.js 16)<br/>AudioWorklet 16 kHz + Web Audio 24 kHz"]
    API["FastAPI + Uvicorn (single worker)<br/>Pipecat 1.19.0 Pipeline"]
    DG_STT["Deepgram Nova-3 STT<br/>(+ VAD / TurnSense)"]
    LLM["ResilientLLMService<br/>(Native Tool Calling)"]
    TOOLS["ToolExecutor<br/>(4 Dental Tools + Isolated Real Estate)"]
    SIM["In-Memory AppointmentSimulator<br/>(Rolling 7-Day Demo Schedule)"]
    RAG["Hybrid RAG<br/>(pgvector + FTS + RRF)"]
    DG_TTS["Deepgram Aura-2 Streaming TTS"]

    Browser <-->|"HTTPS / WSS (/ws)<br/>Binary PCM + JSON events"| API
    API --> DG_STT --> LLM
    LLM <-->|"optional native tool calls"| TOOLS
    TOOLS --> SIM
    TOOLS --> RAG
    LLM --> DG_TTS --> Browser
```

### LLM-Driven Native Tool Calling

The LLM owns conversational understanding, intent recognition, context tracking, caller/patient distinction, and tool selection. Pre-LLM deterministic conversational routing and regex extraction have been removed.

Exactly four dental tools are exposed when enabled:

- `search_knowledge` — Authorized hybrid RAG lookup (`pgvector` + FTS + RRF) over tenant documents.
- `check_appointment_availability` — Filters optional (`date`, `doctor`, `service`, `period`); returns up to 3 verified future slots with stable `slot_id`.
- `book_appointment` — Two-phase approval (`confirmation_required` → explicit caller approval → atomic booking). Never accepts `confirmed=true` from model arguments.
- `cancel_appointment` — Cancels only appointments created in the current voice session after separate explicit approval (`cancellation_confirmation_required`).

Real-estate tools (`search_properties`, `get_property_details`, `check_property_availability`) remain isolated and unchanged.

### Temporary Appointment Simulator (`backend/app/tools/appointment_simulator.py`)

For demonstration, dental appointment inventory runs in memory with an `asyncio.Lock` for atomic allocation:

- Rolling 7-calendar-day schedule in the business timezone (`Asia/Kolkata` by default).
- Providers: **Dr. Priya Nair**, **Dr. Arjun Rao**. Services: **General consultation**, **Dental cleaning**, **Root canal**.
- Hours: Mon–Fri 9 AM–7 PM, Sat 9 AM–3 PM, Sun closed.
- Isolated per `(organization_id, agent_id)`; expired slots and past bookings are pruned on every operation while future bookings remain preserved until restart.
- Appointments reset when the backend process restarts. No database migrations or external schedulers are required.

## Technology Stack

| Layer | Technology |
|---|---|
| Frontend | Next.js 16, React 19, TypeScript, Tailwind CSS 4, `AudioWorklet`, Web Audio API |
| Backend | Python 3.12, `uv`, FastAPI, Uvicorn (`--workers 1`), `pipecat-ai==1.19.0`, `onnxruntime` |
| STT / TTS | Deepgram Nova-3 (`en`) / Deepgram Aura (`aura-asteria-en`) |
| LLM | Groq `openai/gpt-oss-20b` (`reasoning_effort="low"`) |
| Container | Docker (`python:3.12-slim` + `uv`) |

## Repository Structure

```text
AeroVoiceAI/
├── AGENTS.md                       # Contributor & coding-agent guidelines
├── README.md
├── docs/
│   ├── architecture.md             # System design and target architecture
│   ├── roadmap.md                  # Milestone roadmap and acceptance criteria
│   └── benchmarks/
│       └── milestone-1-6.md        # Docker memory, CPU, and latency report
├── backend/                        # FastAPI + Pipecat cloud voice backend
│   ├── app/
│   │   ├── config.py               # Typed pydantic-settings config
│   │   ├── main.py                 # FastAPI app, lifespan, /health
│   │   ├── session_manager.py      # Concurrency and duration guard
│   │   ├── api/voice.py            # WebSocket /ws endpoint
│   │   └── voice/
│   │       ├── metrics.py          # Session/turn timing & generation state
│   │       ├── pipeline.py         # Pipecat pipeline & shared Silero ONNX
│   │       └── serializer.py       # Framed PCM + JSON control serializer
│   ├── scripts/
│   │   ├── smoke_voice.py          # Manual live WebSocket smoke test
│   │   └── validate_lifecycle.py   # 12-cycle mocked lifecycle validator
│   ├── tests/
│   │   └── fixtures/audio/         # English 16 kHz PCM16 test fixtures
│   ├── Dockerfile
│   ├── .dockerignore
│   ├── .env.example
│   ├── pyproject.toml
│   └── uv.lock
└── frontend/                       # Next.js 16 voice client
    ├── public/audio/capture-worklet.js
    └── src/
        ├── app/
        ├── components/VoiceClient.tsx
        ├── hooks/useVoiceSession.ts
        └── lib/voice/              # Protocol, resampler, playback & tests
```

## Prerequisites

- **Python 3.12** and [`uv`](https://docs.astral.sh/uv/)
- **Node.js 20+** and `npm`
- **Docker** (for container builds and resource-constrained testing)
- API keys for **Deepgram** and **Groq**

## Setup

### 1. Backend (`backend/`)

```bash
cd backend
cp .env.example .env   # Fill in DEEPGRAM_API_KEY and GROQ_API_KEY
uv sync --locked
uv run uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1
```

Health check:

```bash
curl http://localhost:8000/health
```

### 2. Frontend (`frontend/`)

```bash
cd frontend
npm install
# Set NEXT_PUBLIC_BACKEND_URL=http://localhost:8000 in frontend/.env
npm run dev
```

Open `http://localhost:3000`, click **Connect**, and grant microphone permission.

## Environment Configuration

Copy `backend/.env.example` to `backend/.env` and configure values locally. Never commit `.env` files or expose backend keys in `NEXT_PUBLIC_*` variables.

| Variable | Default | Description |
|---|---|---|
| `PORT` | `8000` | Backend HTTP/WebSocket port |
| `FRONTEND_URL` | `http://localhost:3000` | Allowed CORS/WebSocket origin(s) |
| `DEEPGRAM_API_KEY` | *(required)* | Deepgram STT/TTS API key |
| `DEEPGRAM_STT_MODEL` | `nova-3` | STT model |
| `DEEPGRAM_LANGUAGE` | `en` | STT language |
| `DEEPGRAM_TTS_EN_MODEL` | `aura-asteria-en` | English TTS voice |
| `GROQ_API_KEY` | *(required)* | Groq LLM API key |
| `GROQ_MODEL` | `openai/gpt-oss-20b` | LLM model |
| `ENABLE_INTERRUPTION` | `true` | Enable barge-in cancellation |
| `ENABLE_VAD` | `false` | Enable server-side Silero VAD (set `true` for VAD barge-in) |
| `VAD_CONFIDENCE` / `VAD_START_SECS` / `VAD_STOP_SECS` / `VAD_MIN_VOLUME` | `0.65` / `0.20` / `0.60` / `0.60` | Silero VAD parameters |
| `MAX_CONCURRENT_SESSIONS` | `1` | Active voice session limit |
| `MAX_SESSION_DURATION_SECONDS` | `180` | Maximum call length in seconds |
| `NEXT_PUBLIC_BACKEND_URL` | `http://localhost:8000` | Frontend backend base URL (`frontend/.env`) |

## Docker

Build and run with a `512 MiB` / `0.1 vCPU` approximation:

```bash
docker build -t aerovoice-pipecat backend
docker run --rm --name aero-bench --memory=512m --memory-swap=512m --cpus=0.1 \
  --env-file backend/.env -e ENABLE_VAD=true -p 8000:8000 aerovoice-pipecat
```

Test fixtures, `.env` files, caches, and `.artifacts/` are excluded from the image by `backend/.dockerignore`.

## Testing

```bash
# Backend unit & integration tests (offline, fail on RuntimeWarning)
cd backend
uv run pytest -W error::RuntimeWarning
PYTHONPATH=. uv run python scripts/validate_lifecycle.py

# Manual live WebSocket smoke test (requires running server)
uv run python scripts/smoke_voice.py \
  --wav tests/fixtures/audio/turn1_en.wav \
  --wav2 tests/fixtures/audio/turn2_en.wav \
  --output .artifacts/audio/reply_24k.wav

# Frontend tests, typecheck, lint & production build
cd ../frontend
npm run test:voice
npx tsc --noEmit
npm run lint
npm run build
```

## Measured Benchmark Highlights (Milestone 1.6)

Tested in Docker under `--memory=512m --memory-swap=512m --cpus=0.1` (full report: [docs/benchmarks/milestone-1-6.md](docs/benchmarks/milestone-1-6.md)):

- **5-minute live endurance call (`ENABLE_VAD=true`):** Peak memory `126.3 MiB`, `7/7` turns completed, `0` external sockets after disconnect.
- **50-cycle controlled VAD isolation (post-fix, mocked providers):** Peak memory `121.65 MiB` (down from `221.10 MiB` pre-fix), post-warm-up growth `+0.043 MiB/cycle` (down from `+1.731 MiB/cycle`), `50.87%` average utilization of `0.1 vCPU`.
- **5 live reconnects (post-fix):** `125.0 → 125.1 MiB` (`+0.1 MiB` total), warm `vad_initialized` `0.05–0.12 ms`, `0` leaked external sockets.
- **Warm client first audio after speech end:** `1.67–1.81 s` (`turn_commit_to_first_audio` `572–690 ms`, internal `tts_to_sent` `~1.1 ms`).

## Current Limitations

- English-only pipeline; no RAG, business tools, or session history dashboard yet.
- Single Uvicorn worker, `MAX_CONCURRENT_SESSIONS=1`.
- First cold-start HTTP/voice startup latency under `0.1 vCPU` (`~35–37 s` cold HTTP `/health` and `~16–18 s` cold `session_ready` with VAD; warm reconnects are much faster).
- VAD false interruptions (backchannel and noise optimization deferred to Milestone 4).
- Physical audio quality requires human evaluation (automated checks use WAV fixtures and Playwright fake media streams).
- Not yet deployed or validated on Render Free (scheduled for Milestone 7).
- `pipecat-ai` is pinned to `1.19.0` because shared ONNX session reuse touches internal Silero fields guarded by regression tests.

## Documentation

- [Roadmap](docs/roadmap.md)
- [Architecture](docs/architecture.md)
- [Database & RLS Design](docs/database.md)
- [Supabase Setup Guide](docs/supabase-setup.md)
- [Milestone 1.6 Benchmark Report](docs/benchmarks/milestone-1-6.md)
- [Milestone 2 Verification Report](docs/benchmarks/milestone-2.md)
- [Agent & Contributor Guidelines](AGENTS.md)
