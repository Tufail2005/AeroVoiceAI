# Milestone 2 — Resource & Isolation Verification

## Environment

- **Docker Engine:** `28.5.1` (`python:3.12-slim` + `uv 0.6`, `--workers 1`)
- **Resource limits:** `--memory=512m --memory-swap=512m --cpus=0.1`
- **Container env:** `ENABLE_VAD=true`, `ENABLE_INTERRUPTION=true`, `ENABLE_SMART_TURN=false`, `MAX_CONCURRENT_SESSIONS=1`
- **Image:** `aerovoice-pipecat:m2`
- **PostgreSQL RLS test:** Disposable `postgres:16-alpine` container, migrated with `0001_organizations_and_agents`, running as restricted `aerovoice_runtime` role (`NOSUPERUSER`, `NOBYPASSRLS`).

## Container Measurements vs. Milestone 1

| Metric | Milestone 1 (Baseline) | Milestone 2 (Measured) |
|---|---|---|
| Idle cgroup memory | `95.00–96.31 MiB` | `94.78 MiB` |
| Peak cgroup memory (startup/idle) | `97.38 MiB` (no VAD) / `121.65 MiB` (50 VAD cycles) | `96.46 MiB` (startup/idle) |
| `docker stats` memory / CPU | — | `93 MiB / 512 MiB`, `0.12%` CPU |
| `OOMKilled` | `false` | `false` |
| Cold HTTP `/health` readiness (`0.1 vCPU`) | — | `35.29 s` (imports `pipecat` via `serializer.py`) |
| `GET /ready` (without `DATABASE_URL`) | N/A | `HTTP 503` (`{"status":"not_ready","database":"unconfigured"}`) |
| `GET /api/agents` (unauthenticated) | N/A | `HTTP 401` |

## Real PostgreSQL 16 RLS Verification

- `alembic upgrade head` (`0001_organizations_and_agents`): **PASS**
- `scripts/provision_runtime_role.sql` (`aerovoice_runtime`): **PASS**
- `tests/test_rls_postgres.py::test_rls_cross_tenant_isolation_and_pool_reuse`: **PASS** (`0.82 s`, single pooled connection `pool_size=1, max_overflow=0`)
- `alembic downgrade base` → `alembic upgrade head`: **PASS**

## Live Supabase Docker Benchmark (5 Authenticated Reconnects)

- **Image:** `aerovoice-pipecat:m2-live` (`--memory=512m --memory-swap=512m --cpus=0.1`)
- **Env:** `ENABLE_VAD=true`, `ENABLE_INTERRUPTION=true`, `ENABLE_SMART_TURN=false`, `MAX_CONCURRENT_SESSIONS=1`, `MIGRATION_DATABASE_URL` and `SUPABASE_SECRET_KEY` explicitly excluded.
- **Cold HTTP `/health` readiness (`0.1 vCPU`):** `37.25 s`
- **Idle cgroup memory:** `196.70 MiB` (`peak 197.34 MiB`, `established_tcp=0`)
- **`GET /ready` (live `aerovoice_runtime`):** `HTTP 200` (`{"status":"ready","database":"ok"}`), `after_db=197.91 MiB` (`established_tcp=1` pooled DB connection)
- **5 authenticated reconnect cycles (`SmileCare`, `aura-asteria-en`, static greeting):**
  - Cycle 1 (cold VAD): `ready_ms=18081.5`, `during=287.81 MiB`, `after=288.72 MiB`, `after_tcp=1`, `active_sessions=0`
  - Cycle 2: `ready_ms=2914.5`, `during=288.64 MiB`, `after=288.73 MiB`, `after_tcp=1`, `active_sessions=0`
  - Cycle 3: `ready_ms=2922.7`, `during=288.66 MiB`, `after=288.92 MiB`, `after_tcp=1`, `active_sessions=0`
  - Cycle 4: `ready_ms=2920.5`, `during=288.48 MiB`, `after=289.22 MiB`, `after_tcp=1`, `active_sessions=0`
  - Cycle 5: `ready_ms=2984.6`, `during=289.48 MiB`, `after=289.27 MiB`, `after_tcp=1`, `active_sessions=0`
- **Growth across Cycles 1→5:** `+0.55 MiB` (flat)
- **Final peak cgroup memory:** `290.12 MiB / 512 MiB` (`~160 MiB` below `450 MiB` ceiling)
- **External TCP sockets after disconnect:** `1` (reusable SQLAlchemy pool connection; `0` leaking provider sockets)
- **`OOMKilled`:** `false`

## Memory Investigation Breakdown (`--memory=512m --cpus=0.1`)

Controlled incremental import measurement inside `aerovoice-pipecat:m2-live`:

| Layer | `VmRSS` (MiB) | `cgroup.current` (MiB) | `anon` (MiB) | `file` cache (MiB) | `inactive_file` (MiB) | Threads |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `1_base_python` | `14.61` | `9.28` | `8.61` | `0.00` | `0.00` | 1 |
| `2_fastapi_pydantic_httpx` | `50.02` | `36.70` | `35.32` | `0.00` | `0.00` | 1 |
| `3_sqlalchemy_asyncpg` | `66.50` | `51.63` | `50.23` | `0.00` | `0.00` | 1 |
| `4_jwt_cryptography` | `74.50` | `54.91` | `53.12` | `0.23` | `0.14` | 1 |
| `5_pipecat_frames` | `88.63` | `75.60` | `60.57` | `12.85` | `11.82` | 8 |
| `6_app_main` | `115.72` | `113.03` | `84.13` | `25.99` | `22.36` | 8 |
| `7_db_engine_init` | `115.72` | `113.03` | `84.15` | `25.99` | `22.36` | 8 |
| `8_onnxruntime_import` | `135.60` | `136.54` | `93.13` | `40.26` | `36.58` | 9 |
| `9_silero_session_init` | `184.74` | `196.80` | `133.30` | `58.88` | `52.65` | 9 |

### Findings & Optimization

- **Root cause:** Milestone 2 did **not** leak memory from SQLAlchemy (`+14.91 MiB anon`), PyJWT/cryptography (`+2.89 MiB anon`), or `DatabaseManager` init (`+0.00 MiB`). The difference between M1 (`96.31 MiB`, `file=0.0`) and M2 (`196.70 MiB` / `290.12 MiB` peak) is driven by:
  1. Reclaimable container `file` page cache (`~59 MiB`, `52.65 MiB` `inactive_file`) on cold container startup.
  2. `onnxruntime` + Silero ONNX session initialization (`+83.77 MiB` cgroup combined).
  3. An unnecessary `uv run --no-sync uvicorn` parent wrapper process (`PID 1`, `17.0 MiB` `VmRSS`, 2 threads).
- **Applied change (`backend/Dockerfile`):** Changed `CMD` from `["uv", "run", "--no-sync", "uvicorn", ...]` to `["/app/.venv/bin/uvicorn", ...]`. Verified single process (`PID 1`), 8 threads, `CG cur=93.82 MiB` (`ENABLE_VAD=false`, `file=0.09 MiB`), direct `SIGTERM` delivery. *(Note: because this spot-check ran with `ENABLE_VAD=false`, it is not a matched A/B comparison against the `ENABLE_VAD=true` baseline and does not quantify memory reduction from removing the `uv` wrapper.)*

## Live Greeting Interruption Verification

- **Method:** Backend simulated audio (`verify_greeting_interrupt.py` via WebSocket, `UrbanNest` long static greeting + `turn1_en.wav` barge-in after `600 ms`). Physical human microphone testing remains manual.
- **Results:** `greeting_gen_id=1`, `interrupt_event_count=1` (`reason="vad_speech_onset"`, `generation_id=1`), `late_greeting_audio_after_interrupt=0`, `assistant_replies_after_interrupt=1` (`generation_id=2` in real-estate persona context), `active_sessions_after=0`.

## Browser Verification (Playwright Chromium)

- **Scope:** Isolated headless Chromium (`1280×720` desktop & `390×844` mobile) with fake media stream. Screenshots stored in Git-ignored `backend/.artifacts/screenshots/` (`01_login.png` – `10_mobile_playground.png`).
- **Verified:** Protected redirects, signup/login, org onboarding, auth persistence after refresh, empty/populated agents list, create/edit agent + voice selection, activate/deactivate toggle, custom `role="dialog"` delete confirmation, playground load, active authenticated WS conversation (`TempHelper` greeting rendered), agent switching, cross-tenant `/agents/<other_id>` isolation, mobile no-overflow, sign-out redirect, no protected content on back-navigation.
- **Defect fixed:** Tightened responsive header spacing in `frontend/src/components/AppShell.tsx` after mobile screenshot showed `Playground` overlapping `Sign out` at `390 px` width; re-verified (`PASS mobile_header_no_overlap`).

## Known Remaining Limitations & Checks

- **English-only pipeline** (Hindi/Hinglish deferred).
- **One concurrent voice session** (`MAX_CONCURRENT_SESSIONS=1`, single Uvicorn worker).
- **Cold startup latency:** `app/voice/serializer.py` imports Pipecat frame classes at module load time, contributing to ~35–37 s cold HTTP `/health` readiness and ~16–18 s cold `session_ready` with VAD under `0.1 vCPU`.
- **VAD false interruptions:** Backchannel and noise optimization deferred to Milestone 4.
- **Physical audio quality requires human evaluation** (automated checks use simulated WAV fixtures and Playwright fake media streams).
- **Render Free deployment validation** remains scheduled for Milestone 7 (`DATABASE_URL` only; exclude `MIGRATION_DATABASE_URL` and `SUPABASE_SECRET_KEY`).
