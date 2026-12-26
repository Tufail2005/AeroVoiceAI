# Supabase Setup Guide (Milestone 2)

This guide covers the manual configuration needed to connect AeroVoiceAI to a dedicated Supabase project.

## 1. Environment Variables

### Backend (`backend/.env`)

- `SUPABASE_URL` — Project URL (`https://<project-ref>.supabase.co`).
- `SUPABASE_PUBLISHABLE_KEY` — Project publishable/anon key.
- `MIGRATION_DATABASE_URL` — Privileged PostgreSQL connection string used **only** by Alembic migrations and role provisioning.
- `DATABASE_URL` — Least-privileged runtime connection string for `aerovoice_runtime` (must **not** be `postgres` / superuser).
- `SUPABASE_JWT_SECRET` *(optional)* — Only required if your project uses legacy HS256 JWTs instead of asymmetric JWKS signing keys.

### Frontend (`frontend/.env`)

Only public variables are allowed in the browser:

- `NEXT_PUBLIC_SUPABASE_URL`
- `NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY`
- `NEXT_PUBLIC_BACKEND_URL`

## 2. Apply Schema Migration

```bash
cd backend
uv run alembic upgrade head
```

Only `public.organizations` and `public.agents` are created. Supabase-managed schemas are never modified.

## 3. Provision Runtime Role

Run [`backend/scripts/provision_runtime_role.sql`](../backend/scripts/provision_runtime_role.sql) using your privileged `MIGRATION_DATABASE_URL`:

```bash
psql "$MIGRATION_DATABASE_URL" -v ON_ERROR_STOP=1 -f backend/scripts/provision_runtime_role.sql
```

Then set a strong random password interactively (never commit it):

```sql
ALTER ROLE aerovoice_runtime WITH PASSWORD '<STRONG_RANDOM_PASSWORD>';
```

Set `backend/.env`'s `DATABASE_URL` to connect as `aerovoice_runtime` (Direct or Supavisor session/transaction pooler).

## 4. Verify Live Readiness & Isolation

1. Start backend and confirm `GET /ready` returns `{"status":"ready","database":"ok"}`.
2. Run the opt-in **live Supabase** integration test (real Auth users, FK intact, `aerovoice_runtime` role, API + RLS + WS isolation; cleans up only the two synthetic users it creates):
   ```powershell
   cd backend
   $env:RUN_LIVE_SUPABASE_TESTS="1"
   uv run pytest -W error::RuntimeWarning tests/test_live_supabase.py -v
   ```
   *(For disposable PostgreSQL without Supabase's `auth.users` FK, run `tests/test_rls_postgres.py` with `RLS_TEST_DATABASE_URL` instead.)*
3. Start the frontend (`npm run dev`), sign up two separate accounts, initialize an organization for each, create agents, and verify cross-tenant isolation in Agents and Playground.
