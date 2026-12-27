-- Provision least-privileged runtime database role for AeroVoiceAI FastAPI backend.
-- Run this as the database owner / migration role AFTER running Alembic migrations.
-- NEVER hardcode a password in source control. Replace <STRONG_RANDOM_PASSWORD> interactively
-- or via psql variable: psql "$MIGRATION_DATABASE_URL" -v runtime_password="'...'" -f scripts/provision_runtime_role.sql

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'aerovoice_runtime') THEN
        CREATE ROLE aerovoice_runtime
            LOGIN
            NOSUPERUSER
            NOCREATEDB
            NOCREATEROLE
            NOREPLICATION
            NOBYPASSRLS
            NOINHERIT;
    END IF;
END $$;

-- Grant only the minimum required schema and table privileges (no DDL, no ownership).
GRANT USAGE ON SCHEMA public TO aerovoice_runtime;
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE public.organizations TO aerovoice_runtime;
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE public.agents TO aerovoice_runtime;
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE public.documents TO aerovoice_runtime;
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE public.document_chunks TO aerovoice_runtime;
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE public.agent_tools TO aerovoice_runtime;
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE public.appointment_slots TO aerovoice_runtime;
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE public.appointments TO aerovoice_runtime;
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE public.properties TO aerovoice_runtime;
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE public.voice_sessions TO aerovoice_runtime;
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE public.voice_turns TO aerovoice_runtime;
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE public.voice_generations TO aerovoice_runtime;
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE public.voice_retrieval_events TO aerovoice_runtime;
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE public.voice_tool_events TO aerovoice_runtime;
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE public.voice_interruption_events TO aerovoice_runtime;

-- Ensure Data API roles cannot access AeroVoiceAI tables directly.
REVOKE ALL ON TABLE public.organizations, public.agents, public.documents, public.document_chunks, public.agent_tools, public.appointment_slots, public.appointments, public.properties, public.voice_sessions, public.voice_turns, public.voice_generations, public.voice_retrieval_events, public.voice_tool_events, public.voice_interruption_events FROM PUBLIC;
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'anon') THEN
        REVOKE ALL ON TABLE public.organizations, public.agents, public.documents, public.document_chunks, public.agent_tools, public.appointment_slots, public.appointments, public.properties, public.voice_sessions, public.voice_turns, public.voice_generations, public.voice_retrieval_events, public.voice_tool_events, public.voice_interruption_events FROM anon;
    END IF;
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'authenticated') THEN
        REVOKE ALL ON TABLE public.organizations, public.agents, public.documents, public.document_chunks, public.agent_tools, public.appointment_slots, public.appointments, public.properties, public.voice_sessions, public.voice_turns, public.voice_generations, public.voice_retrieval_events, public.voice_tool_events, public.voice_interruption_events FROM authenticated;
    END IF;
END $$;

-- Set password separately using a secret generated outside Git:
-- ALTER ROLE aerovoice_runtime WITH PASSWORD '<STRONG_RANDOM_PASSWORD>';
