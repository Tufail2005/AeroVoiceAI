# AeroVoiceAI — Cloud voice agent roadmap

[AeroVoiceAI](https://github.com/Tufail2005/AeroVoiceAI) · Target branch `feature/cloud-platform`

AeroVoiceAI will let organizations configure voice agents with their own prompts, documents and tools. The first release targets two workflows. A dental receptionist answers questions from a pricing PDF and books an available slot. A real estate assistant searches live listings. Both agents support spoken interruptions, source references and response timing.

## Milestones

| Milestone | Scope | Acceptance check |
|---|---|---|
| 1 | English cloud voice pipeline, lifecycle and hosting test | Complete English conversations, recover from failures, disconnect cleanly and validate resource usage |
| 2 | Supabase Auth, ownership, RLS and configurable agents | Two owners see only their own agents and can configure prompts and voices |
| 3 | PDF/TXT ingestion, hybrid retrieval and RAG | Retrieve accurate answers, extract pricing tables and cite the correct page |
| 4 | Silero VAD, Smart Turn and advanced barge-in | Interrupt spoken replies, discriminate backchannels, handle natural pauses and evaluate reversible interruption / TurnSense |
| 5 | Business tools and live data | Confirm a booking and query an updated property listing |
| 6 | Agents, Playground and Sessions screens | Configure agents and inspect transcripts, evidence, tool results and latency |
| 7 | Deployment and release validation | Verify English conversations, retrieval accuracy, interruption handling and resource consumption |

## Architecture and scope

- **Cloud only.** Reuse the existing Next.js frontend on Vercel. Run one FastAPI service with open-source Pipecat on Render Free if it meets the hosting targets. Use Supabase for Auth, PostgreSQL, pgvector and private document storage.
- **One voice pipeline per call.** Load the agent’s settings when a call starts. Keep only recent turns and the pending action in session memory. Persist transcripts for review.
- **Two small fixtures.** Prepare a clinic PDF with one pricing table, a TXT policy, a few appointment slots and a handful of property listings. Use two owner accounts. No team management.
- **One write action.** Dental bookings require confirmation and duplicate prevention. Property search is read-only.
- **Protect the budget.** Use available provider quotas, cap demo calls at three minutes, reject additional calls gracefully and keep credentials server-side. Show an unavailable message when quota runs out.
- **Release priorities.** Tenant isolation, reliable interruptions and confirmed bookings take priority over Smart Turn experiments, additional voices and visual refinements.

## 1. Cloud voice pipeline and hosting *(complete locally; Render validation pending)*

- [x] Start from a clean, up-to-date `main` and create `feature/cloud-platform`. Keep local Whisper, llama.cpp and Kokoro out of the new runtime. Leave the existing deployment intact.
- [x] Build the smallest browser → WebSocket → Deepgram STT → Groq → Deepgram TTS → browser loop. Use Nova-3 (`language=en`), GPT-OSS-20B (`reasoning_effort="low"`), and Aura (`aura-asteria-en`) for the English-only initial release. Use Python 3.12, uv, FastAPI, Pipecat, explicit serialization, and a single Uvicorn worker.
- [x] Agree on audio framing (16 kHz mono PCM16 LE mic input with browser-side resampling, 24 kHz mono PCM16 LE playback output, binary audio + JSON control events), WebSocket origin validation, and basic latency instrumentation. Reuse compatible browser code. Verify mute stops outbound audio. Close provider sockets on disconnect and trace any unexpected Deepgram reconnections by session ID.
  - **1.3.1** Conversation correctness and generation correlation (prompt tuning, bounded incomplete-turn wait, per-session `turn_id`/`generation_id` ownership, ordered context history, corrected latency attribution, privacy-safe logging). *(Completed)*
  - **1.3.2** Basic interruption and playback cancellation. *(Completed)*
  - **1.3.3** Browser conversation validation. *(Completed)*
  - **1.4** Multilingual support — *Deferred to future development.*
  - **1.5** Session lifecycle and failure resilience — atomic concurrency limits, duration caps, sanitized provider error handling, idempotent cleanup, playback acknowledgement resilience, bounded backpressure, fault-injection tests, and repeated session validation. *(Completed)*
  - **1.6** Resource-constrained Docker benchmarking — five-minute call, 30/50-cycle VAD-on vs VAD-off memory isolation, shared stateless Silero ONNX session fix, 5 live reconnects, and Node.js comparison. *(Completed — see [docs/benchmarks/milestone-1-6.md](benchmarks/milestone-1-6.md))*
  - **1.7** Backend migration, cold-start reliability and repository consolidation *(Completed locally)* — checkpoint commit, legacy archive, `cloud-backend/` → `backend/` migration, Pipecat version pin, separate handshake/`session_ready` timeouts (unified via `createConnectionLifecycle()`), startup prewarm evaluation, and documentation update.

> **Next target:** Milestone 3 (Document ingestion and grounded answers). Actual Render Free deployment validation remains scheduled for Milestone 7.

For a local approximation of the target limits, run the built image with the following settings. Keep the environment file out of Git.

```bash
docker run --rm --name aero-bench --memory=512m --memory-swap=512m \
  --cpus=0.1 --env-file .env -p 8000:8000 aerovoice-pipecat
# In a second terminal
docker stats aero-bench
```

**Backend selection** — Target peak memory below 450 MB under container memory and CPU throttling (including Silero VAD resource feasibility testing), stable playback and no accumulating sockets. Validate these targets on Render. Legacy backends remain preserved until feasibility is confirmed. If Pipecat exceeds the resource budget, retain the Node.js cloud orchestrator and run Silero in the browser if needed. Deploy only one backend.

## 2. Organization isolation and agent configuration *(complete locally; live Supabase verified)*

- [x] Add Supabase sign-in (`@supabase/supabase-js`) and Alembic migrations (`0001_organizations_and_agents`) for single-owner `organizations` and `agents`.
- [x] Apply row-level security (`app.current_user_id` transaction-local identity) and least-privileged `aerovoice_runtime` role provisioning; revoke direct `PUBLIC`/`anon`/`authenticated` table grants. Re-verify agent ownership and active status on every WebSocket session open.
- [x] Implement authenticated `GET /api/me`, `GET /api/voices`, `GET/POST/PATCH /api/organizations`, and `GET/POST/PATCH/DELETE /api/agents` endpoints with strict Pydantic validation and server-controlled English voice allowlist.
- [x] Load immutable `AgentConfig` snapshots per call (closing DB session before streaming), compose platform voice rules with agent system prompts, and speak optional static greetings once via `TTSSpeakFrame` without invoking the LLM.
- [x] Verify end-to-end against live dedicated Supabase project (`DATABASE_URL` configured as `aerovoice_runtime`) and two real Supabase accounts.

**Pass when** changing an agent’s prompt affects its next call without redeployment, and the other owner cannot read, change or connect to that agent using its ID.

## 3. Document ingestion and grounded answers *(complete locally)*

- [x] Limit uploads to small demo files (`MAX_UPLOAD_SIZE_MB=5`, `MAX_DOCUMENT_PAGES=30`). Save originals privately in `agent-knowledge`. Track `pending`, `processing`, `ready`, `failed`, and `deleting` states. Process one file at a time with atomic bidirectional admission control and manual retry.
- [x] Read TXT directly and extract digital PDF text with pdfplumber (page-by-page cache flush). Use Gemini 3.5 Flash-Lite selectively for complex/scanned pages with strict JSON schema and numerical integrity checks.
- [x] Split on headings, paragraphs, sentences, FAQ pairs, and table rows (350–500 target tokens, 50 overlap within section). Repeat table headers, section, and page number with each row.
- [x] Generate one 768-dimensional vector per chunk with `gemini-embedding-2` REST API (lifespan-managed pooled `httpx.AsyncClient`). Store text, model provenance, page, document, agent, and organization in Supabase `pgvector` (`0002_documents_and_rag`) with RLS and `app.current_agent_id` scoping.
- [x] Search authorized chunks through exact cosine similarity and PostgreSQL full-text search (GIN `search_vector`) in a single transaction. Merge ranks using Reciprocal Rank Fusion (RRF, `k=60`) and inject top 3–5 distinct chunks ephemerally per turn with explicit evidence-aware grounding rules (absence of info ≠ "no"). Emit generation-scoped `knowledge_sources` events for Playground UI.
- [x] Skip retrieval for greetings/fillers/pause commands/no ready docs. Expand short follow-ups using recent context. Handle insufficient evidence, cancellation on interruption, and exclude deleted documents immediately.
- [x] Verify live RAG voice call, live Groq grounding, isolated Playwright (8/8 screenshots), and real-workload Docker `512 MiB` / `0.1 vCPU` benchmark (`cgroup_peak=279.98 MiB`, `oom=0`; see [docs/benchmarks/milestone-3.md](benchmarks/milestone-3.md)).

**Pass when** “How much is a root canal?” returns the fixture’s exact price, “How long does it take?” retrieves the matching duration, and an unsupported question produces no invented answer.

## 4. Turn detection and interruptions *(complete locally)*

- [x] Add Silero VAD speech onset + TurnSense speculative interruption candidate state machine (`backend/app/voice/turnsense/`). Tune short speech, repeated-letter backchannels (`hmm`, `hmmmm`, `uh-huh`, `mm-hmm`, `okay`, `yeah`, `i see`, `got it`), context-aware question answers, and standalone pause commands (`stop`, `wait`, `pause`, `hold on`, `stop talking`, `let me finish`, `please stop`, `give me a second`).
- [x] Assign turn/generation/candidate IDs. Implement reversible cursor-tracked browser playback (`playback_pause` / `playback_resume` without suspending the shared microphone `AudioContext`), exact sample preservation, and confirmed interruption cancellation rejecting late PCM and old resumes.
- [x] Adopt `TURNSENSE_PAUSE_DELAY_MS=300` delayed pause (`-87.2%` unnecessary simulated silence, `10/12` uninterrupted synthetic backchannels, `0/2` uninterrupted holdout backchannels) and sustained-speech confirmation at `TURNSENSE_MAX_PAUSE_MS=750`.
- [x] Implement adaptive English endpointing heuristics (`complete_short_question`, `short_answer`, `incomplete_phrase`, `continuation_number_or_address`, `hesitation`) with inactivity-only caps.
- [x] Benchmark bundled Pipecat Smart Turn V3 (`smart-turn-v3.2-cpu.onnx`, 8.28 MB) with shared stateless ONNX session support behind `ENABLE_SMART_TURN=false`.
- [x] Build reproducible evaluation harness (`backend/scripts/eval_turnsense.py`) and 51-scenario versioned fixture (`39` interruption + `12` endpointing; `13` holdout).
- [x] Complete manual microphone review, Interruption B timing investigation, separated retrieval cancellation metrics (`retrieval_cancel_requested`, `retrieval_task_cancelled`, `retrieval_result_invalidated`, `retrieval_cleanup_completed`), isolated Playwright Chromium event-driven playback acknowledgement verification, and 305s Docker endurance benchmark (`164.39 MiB` peak, mocked providers). See [docs/benchmarks/milestone-4.md](benchmarks/milestone-4.md).

**Pass when** the caller can interrupt during generation and playback, change a requested date and hear the corrected response without old audio resuming. Record any remaining false interruptions. *(Next target: Milestone 5 — Business tools and live data.)*

## 5. Business tools and live data

- [ ] Define typed, allowlisted tools. Validate ownership, arguments and permissions on the server. Store each outcome against the session and turn.
- [ ] **Dental receptionist** — Seed appointment slots in Supabase. Implement `get_available_slots` and `book_appointment`. Read back the service, date, time and timezone. Require explicit confirmation, and invalidate it when details change.
- [ ] Prevent duplicate bookings with a unique slot constraint and idempotency key. Recheck availability at write time. Report success only after the database confirms it.
- [ ] **Real estate assistant** — Implement `search_properties` and `get_property` for location, bedroom count, budget, ID and availability. Retrieve current prices and availability from the database.
- [ ] Answer policies from documents and current business facts from tools. If a lookup fails, explain that the current value cannot be verified.

**Pass when** repeated confirmation creates one booking, a changed listing appears without re-uploading a PDF, and the property agent cannot call clinic tools.

## 6. Agent dashboard and latency measurement

- [ ] **Agents** — Create or edit an agent, choose a voice, enter a prompt, upload documents, inspect processing status and select tools.
- [ ] **Playground** — Connect, mute, interrupt and disconnect. Display the live transcript, speaking state, retrieved page or row, and tool outcome. Explain cold starts and unavailable microphones.
- [ ] **Sessions** — Show previous turns, interrupted replies, cited sources, tool results and timing. Scope history to the signed-in owner. Avoid raw audio storage and redact sensitive arguments.
- [ ] Measure speech end to first audible playback and interruption onset to playback stop using one browser clock. Record server-side STT finalization, LLM first token and TTS first byte separately. Label estimated timings and separate cold starts.
- [ ] Add a lightweight TurnSense comparison table for the tested turn strategies. Include sample counts, premature responses, missed interruptions and latency. Leave untested configurations blank.

**Pass when** the session view shows how a spoken question led to a document lookup or tool call, what the agent said and when playback began.

## 7. Deployment and release validation

- [ ] Deploy the selected backend to Render and the frontend to Vercel. Configure HTTPS/WSS, allowed origins, environment variables and database migrations. Verify free-tier limits and quota availability.
- [ ] Run the checklist below from a clean browser. Record failures, fix blockers and rerun affected tests.
- [ ] Document the tested stack, setup, example workflows, measured results, limitations and rollback procedure in the README.

### Release checklist — 18 scenarios

| # | Scenario | Expected result |
|---|---|---|
| 1 | Open a cold deployment | Visible startup state, then a successful call |
| 2 | Deny microphone permission | Clear recovery instructions |
| 3 | Mute and unmute | No outgoing microphone audio while muted |
| 4 | Disconnect and reconnect five times | No accumulating provider connections |
| 5 | Edit the greeting | Next session uses the new configuration |
| 6 | Use another owner’s agent or document ID | Access denied |
| 7 | Ask for a treatment price | Correct amount and source row |
| 8 | Follow up about duration | Correct treatment retained |
| 9 | Ask about an undocumented service | No fabricated details |
| 10 | Remove a source and start a new session | Removed knowledge stays unavailable |
| 11 | Pause mid-sentence | Record whether the assistant responds prematurely |
| 12 | Interrupt during generation | Stale answer never plays |
| 13 | Interrupt during playback | Playback stops and the correction is handled once |
| 14 | Say “hmm” or introduce background noise | Record any false interruptions |
| 15 | Change the date before confirmation | No premature write and only the new date is offered |
| 16 | Confirm twice or retry the booking | Exactly one reservation |
| 17 | Change a listing and request it again | Current value returned and clinic tools inaccessible |
| 18 | Simulate unavailable provider or exhausted quota | Clear error, clean disconnect and no false booking success |

### End-to-end verification

1. Open the clinic agent and show its prompt and uploaded pricing PDF.
2. Ask for a treatment price, follow up about duration and point to the evidence.
3. Request a slot, interrupt to change the date, confirm once and show the booking record.
4. Switch to the second owner’s real estate agent. Filter listings by budget and show a live inventory change.
5. Open Sessions. Explain one measured latency result, one failure found during testing and why the selected backend fits the available budget.

**Release criteria** — Block release on cross-organization data exposure, incorrect bookings, broken playback or stale audio. Document any remaining limitations alongside the verified results.

## Future enhancements

| Area | Deferred work |
|---|---|
| Multilingual (deferred from M1.4) | Hindi and Hinglish support, automatic language switching, multilingual knowledge retrieval, multilingual interruption commands, dynamic multilingual TTS routing |
| Platform | Member invitations, advanced RBAC, agent versioning, publishing and rollback, billing and subscriptions |
| Knowledge | Website crawling, DOCX/XLSX, advanced OCR, parent-child retrieval, automatic document replacement and durable job workers |
| Memory and caching | Long-term summaries, exact query-embedding cache after profiling, then semantic caching for stable FAQs only. Scope by tenant and agent, invalidate after knowledge or prompt changes, and exclude bookings, personal data and live information. |
| Integrations | Google Calendar, public web search, telephony, embeddable widget, rescheduling and cancellation workflows |
| Reliability | Automatic provider failover, multi-call load tests, extensive endurance tests and background infrastructure |
| Evaluation | Full 100-sample voice and retrieval suites, advanced analytics, custom turn models and reranking experiments |

## Implementation references

- [Pipecat installation and self-hosting](https://docs.pipecat.ai/pipecat/get-started/introduction) · [Transports](https://docs.pipecat.ai/pipecat/learn/transports) · [Speech input and turn detection](https://docs.pipecat.ai/pipecat/learn/speech-input)
- [Render Free limitations](https://render.com/docs/free) · [Compute specifications](https://render.com/docs/blueprint-spec)
- [Gemini embeddings](https://ai.google.dev/gemini-api/docs/embeddings) · [Document understanding](https://ai.google.dev/gemini-api/docs/document-processing) · [Pricing and free-tier data use](https://ai.google.dev/gemini-api/docs/pricing)
- [pdfplumber table extraction](https://github.com/jsvine/pdfplumber#extracting-tables)
