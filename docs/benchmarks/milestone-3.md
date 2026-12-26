# AeroVoiceAI — Milestone 3 Final Verification Report

## Summary

Milestone 3 (Document Knowledge Base, Hybrid RAG, and Grounded Voice Responses) is **complete locally** with live Supabase (`eu-west-1`, `pgvector 0.8.2`, private Storage `agent-knowledge`, `aerovoice_runtime` RLS), live Gemini (`gemini-embedding-2` 768-d, `gemini-3.5-flash-lite` on a real scanned PDF), live Groq (`openai/gpt-oss-20b`), live Deepgram Nova-3 + Aura + Silero VAD, isolated Playwright Chromium (all 8 desktop + mobile screenshots), and real-workload Docker (`512 MiB` / `0.1 vCPU`) verification.

## Final Verification Matrix

| Gate | Status | Evidence |
|---|---|---|
| Real PDF/TXT extraction & scanned Gemini PDF | **PASS** | `smilecare_dental.pdf` (`pdfplumber`), `urbannest_realestate.pdf` (`pdfplumber`), `smilecare_scanned_pricing.pdf` (`gemini_flash_lite`, 4 `table_row` chunks + 1 text chunk) |
| Live retrieval eval (19 answerable + 6 routing/insufficient) | **PASS** | Semantic: Hit@1 `89.47%` / Hit@3 `100%` / MRR `0.9474`. FTS: Hit@1 `94.74%` / Hit@3 `100%` / MRR `0.9737`. **Hybrid (RRF): Hit@1 `94.74%` / Hit@3 `100%` / MRR `0.9737`** (identical to FTS on this fixture set). Routing: `100%`. Cross-tenant chunks: `0`. |
| Optimized retrieval latency & DB `EXPLAIN ANALYZE` | **PASS** | Vector SQL server time: `0.258 ms`; FTS SQL server time: `0.199 ms`. Pooled `SELECT 1`: `1,345.64 ms`. Single-TX hybrid `total_p50=2,571.67 ms` (`p95=3,332.76 ms`), down 42% from `4,422.3 ms` (`p95=5,110.8 ms`). Single-query CTE: `p50=2,316.59 ms` (`15/15` top-1 agreement; retained simpler single-TX). Deployment-region latency verification is scheduled for Milestone 7. |
| Unsupported negative claims fix (live Groq probe) | **PASS** | Added explicit evidence-aware rules in `format_knowledge_context()` (absence of info ≠ "no"). Live Groq 6/6: `"free dental implants"`, `"XYZ Health"`, and `"helipad"` return `"I couldn't find that information in the available documents."`; explicit `"Closed on Sundays"` and `"excludes crown"` preserved. |
| RAG interruption & cancellation | **PASS** | Controlled-delay regression test confirms invalidation during active retrieval discards stale results, emits no stale `knowledge_sources` event, sends no duplicate LLM call, and lets the next turn succeed. |
| Bidirectional admission race safety | **PASS** | Added `try_reserve_upload()` / `release_upload()` + `/ws` `knowledge_ingestion_active` guard. 25-repetition synchronized barrier race test: **PASS** (zero mutual-exclusion violations, zero permanent busy state). |
| Live authenticated RAG voice smoke test (`/ws`, `ENABLE_VAD=true`) | **PASS** | 6/6 turns over real `/ws`; Agent A (`Rs 4,500`, `Rs 6,000 separately`, `Rs 500`, turn 5 `"Thank you."` skipped RAG) and Agent B (`₹7,500` conflicting isolation). |
| Real-workload Docker (`512 MiB` / `0.1 vCPU`, no `MIGRATION_DATABASE_URL`) | **PASS** | Digital PDF + scanned Gemini PDF + live RAG voice inside container: **`cgroup_peak=279.98 MiB`** (`VmRSS=212.07 MiB`), `oom=0`, `active_sessions_after=0`. |
| Isolated Playwright desktop + mobile (8/8 screenshots) | **PASS** | `01_knowledge_empty.png`–`08_mobile_playground.png` captured (`mobile_overflow=false`). `06_expanded_sources.png` verified via explicitly labelled `routeWebSocket` simulated event stream on the real production Playground UI. |
| Final automated regressions | **PASS** | Backend: `210 passed, 3 skipped, 0 failed` (`uv run pytest -W error::RuntimeWarning`), 12-cycle lifecycle **PASS**. Frontend: `17/17`, `tsc`, `eslint`, `next build` clean. |

## Turn 5 (`0.3 ms`) Latency Anomaly Root Cause

In the initial voice smoke script, `turn_start = time.perf_counter()` was captured **after** streaming the entire `turn5_thank_you.wav` (1.38 s) **plus** 1.0 s of trailing silence. Because `"Thank you."` bypassed RAG, Groq + Deepgram replied during the trailing silence and the first audio frame was already buffered in the client WebSocket queue when `turn_start` was recorded (`ws.recv()` returned in `0.3 ms`). This was a smoke-script timestamping artifact, not server latency.

## Remaining Limitations

- Deployment-region DB RTT verification (backend hosted near Supabase `eu-west-1`) is scheduled for Milestone 7; local Windows-to-Supabase RTT contributes substantially to observed `~2.57 s` retrieval p50.
- `06_expanded_sources.png` used an explicitly labelled deterministic `routeWebSocket` simulation rather than live microphone audio in Playwright.
- `pipecat-ai` 1.19.0 deprecation warnings for `PipelineTask`/`PipelineRunner` remain unchanged from Milestones 1–2.
