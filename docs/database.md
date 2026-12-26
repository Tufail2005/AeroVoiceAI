# AeroVoiceAI Database & Multi-Tenant Architecture (Milestone 2)

## Overview

AeroVoiceAI uses **Supabase PostgreSQL** with **SQLAlchemy 2.x async (`asyncpg`)** and **Alembic** for schema migrations. Every tenant-owned table enforces **Row Level Security (RLS)** backed by a least-privileged runtime database role (`aerovoice_runtime`).

- **Driver:** `asyncpg` (`statement_cache_size=0`, `prepared_statement_cache_size=0` for Supabase Supavisor transaction-pooler compatibility, SSL enabled for non-local hosts).
- **Pool:** Bounded for single-worker 512 MiB / 0.1 vCPU hosting (`pool_size=2`, `max_overflow=1`, `pool_timeout=5`, `pool_pre_ping=True`).
- **Voice streaming invariant:** Agent configuration is loaded into an immutable `AgentConfig` snapshot in a short transaction and the DB session is **closed before** acquiring the Pipecat pipeline or streaming audio.

## Entity Relationship Diagram

```mermaid
erDiagram
    organizations ||--o{ agents : owns

    organizations {
        uuid id PK
        uuid owner_id UK "FK -> auth.users.id (when present)"
        text name "1..120 chars"
        timestamptz created_at
        timestamptz updated_at
    }

    agents {
        uuid id PK
        uuid organization_id FK "ON DELETE CASCADE"
        text name "1..80 chars"
        text system_prompt "1..4000 chars"
        text greeting_message "nullable, <= 300 chars"
        text voice_id "allowlisted English Aura voice"
        boolean is_active "default true"
        timestamptz created_at
        timestamptz updated_at
    }
```

## Authenticated Voice Session Sequence

```mermaid
sequenceDiagram
    participant B as Browser (Next.js)
    participant A as Supabase Auth
    participant F as FastAPI /ws
    participant DB as PostgreSQL (RLS)
    participant SM as SessionManager
    participant P as Pipecat Pipeline

    B->>A: Sign in (email/password)
    A-->>B: Short-lived JWT access token
    B->>F: WSS connect (Origin checked)
    B->>F: JSON {"type":"authenticate","access_token":"...","agent_id":"..."}
    F->>F: Verify JWT (JWKS / HS256 fallback)
    F->>DB: Short TX: set_config('app.current_user_id', uid, true)
    DB-->>F: Immutable AgentConfig snapshot (owner + active verified)
    Note over F,DB: DB session & transaction CLOSED before pipeline init
    F->>SM: Acquire slot (MAX_CONCURRENT_SESSIONS=1, agent_id tracked)
    F->>P: Build pipeline (dynamic prompt + voice_id)
    P-->>B: JSON session_ready (+ optional static greeting via TTSSpeakFrame)
    B<<->>P: Binary PCM16 audio + JSON control events
    B--xF: Disconnect / end_session / sign-out
    F->>P: Cancel task & close STT/LLM/TTS sockets
    F->>SM: Release slot
```

## Least-Privileged Runtime Role

`aerovoice_runtime` is created via [`backend/scripts/provision_runtime_role.sql`](../backend/scripts/provision_runtime_role.sql):

- `LOGIN`, `NOSUPERUSER`, `NOCREATEDB`, `NOCREATEROLE`, `NOREPLICATION`, `NOBYPASSRLS`, `NOINHERIT`.
- Granted only `USAGE` on `public` and `SELECT, INSERT, UPDATE, DELETE` on `public.organizations` and `public.agents`.
- `PUBLIC`, `anon`, and `authenticated` have all privileges on `organizations` and `agents` revoked so browser clients cannot bypass FastAPI via Supabase Data API.

## Transaction-Local Identity

After validating the Supabase JWT, `set_transaction_identity(session, user_id)` executes:

```sql
SELECT set_config('app.current_user_id', :uid, true);
SELECT set_config('request.jwt.claims', :claims, true);
```

Because `is_local = true`, PostgreSQL automatically clears both settings on commit or rollback, preventing identity leakage across pooled connections. Missing or empty identity evaluates to `NULL` and fails closed under RLS.

## Alembic Commands

```bash
cd backend
# Set MIGRATION_DATABASE_URL in environment or backend/.env (never in alembic.ini)
uv run alembic upgrade head
uv run alembic downgrade base
uv run alembic current
```

Migrations are **never** run automatically during FastAPI startup.
