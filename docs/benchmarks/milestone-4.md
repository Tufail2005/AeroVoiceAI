# AeroVoiceAI — Milestone 4 Verification & Benchmark Report (TurnSense)

## Summary

Milestone 4 (TurnSense: Advanced Turn Detection, Natural Interruptions, False-Interruption Recovery, and Conversational Evaluation) is **complete locally** on `feature/cloud-platform` (baseline checkpoint `1bdfb3a`). **Milestone 5** (business tools) is the next development target.

## Strategy Comparison (`backend/scripts/eval_turnsense.py`)

Synthetic curated fixture set (`backend/tests/fixtures/turnsense/scenarios.json`, `n=51`: 39 interruption scenarios + 12 endpointing scenarios; holdout split `n=13`).

| Metric | M3 Baseline (`all`, n=51) | TurnSense Heuristics (`all`, n=51) | M3 Baseline (`holdout`, n=13) | TurnSense Heuristics (`holdout`, n=13) |
|---|---:|---:|---:|---:|
| TP / FP / TN / FN | 22 / 17 / 0 / 0 | **22 / 0 / 17 / 0** | 6 / 4 / 0 / 0 | **6 / 0 / 4 / 0** |
| Interruption Precision | 56.41% | **100.0%** | 60.0% | **100.0%** |
| Interruption Recall | 100.0% | **100.0%** | 100.0% | **100.0%** |
| False Interruption Rate | 100.0% | **0.0%** | 100.0% | **0.0%** |
| Missed Interruption Rate | 0.0% | **0.0%** | 0.0% | **0.0%** |
| Backchannel Preservation | 0/12 (0.0%) | **12/12 (100.0%)** | 0/2 (0.0%) | **2/2 (100.0%)** |
| Temp Pauses / False Pause Recovery | 0 / 0.0% | 39 / **100.0%** | 0 / 0.0% | 10 / **100.0%** |
| Premature Turn Rate | 2/12 (16.67%) | **0/12 (0.0%)** | 1/3 (33.33%) | **0/3 (0.0%)** |

> **Important caveats:** These results are from **deterministic synthetic transcript/event sequences**, not real human microphone recordings. Acoustic scenarios (cough, typing, echo) are labeled `simulated=true`.

## Smart Turn V3 Feasibility & Docker Resource Benchmark

Tested inside `aerovoice-pipecat:m4` under hard limits (`--memory=512m --memory-swap=512m --cpus=0.1`).

| Stage | Init / Inference Time | VmRSS (MiB) | Cgroup Current (MiB) | Cgroup Peak (MiB) |
|---|---:|---:|---:|---:|
| Process start | — | 30.11 | 65.30 | 65.30 |
| After Silero VAD load | 1,194.3 ms | 149.25 | 219.43 | 219.43 |
| 200 TurnSense evaluations | **0.0084 ms** median (p95: 0.0163 ms) | 149.25 (+0.00) | 219.43 (+0.00) | 219.43 (+0.00) |
| After Smart Turn V3 load (`8.28 MB` ONNX) | 602.3 ms | 159.72 (+10.47) | 238.29 (+18.86) | 238.29 (+18.86) |
| Smart Turn V3 inference (3 × 2s audio) | **894.4 ms** median (`[1397.7, 894.4, 799.1]`) | 197.09 (+47.84) | 276.07 (+56.64) | 276.07 (+56.64) |

`cpu.stat`: `nr_periods=449`, `nr_throttled=449` (100% throttled), `throttled_usec=46,351,726`.

**Decision:** Keep **`ENABLE_SMART_TURN=false`** by default. Under `0.1 vCPU`, Smart Turn V3 adds `~894 ms` median latency per turn end and `+56.6 MiB` peak cgroup memory on top of Silero VAD while fully saturating the CPU quota. TurnSense adaptive heuristics add `0.0084 ms` and `0.00 MiB`.

## Automated Verification Summary

- Backend `pytest`: **234 passed, 3 skipped, 0 failed** (`uv run pytest -W error::RuntimeWarning`; 24 new Milestone 4 tests).
- Lifecycle validation: **PASS** (12/12 cycles, `active=0`, `open_providers=0`).
- Frontend `npm run test:voice`: **20/20 passed** (3 new reversible playback tests verifying exact sample cursor preservation, no replay, no loss, stale resume rejection, and session cleanup).
- Frontend `npx tsc --noEmit`, `npm run lint`, `npm run build`: **PASS**.
- Docker image `aerovoice-pipecat:m4` build & `512 MiB` / `0.1 vCPU` probe: **PASS** (no OOM).
- `backend/scripts/smoke_voice.py`: fixed to record monotonic `speech_onset_tx_at`, `speech_endpoint_tx_at`, `end_of_tx_at`, and `first_audio_rx_at` concurrently without clamping negative values, and to acknowledge `playback_pause` / `playback_resume` / `interruption`.

## Recommended Production Configuration

```env
ENABLE_VAD=true
ENABLE_INTERRUPTION=true
ENABLE_TURNSENSE=true
ENABLE_SMART_TURN=false
VAD_CONFIDENCE=0.65
VAD_START_SECS=0.15
VAD_STOP_SECS=0.60
VAD_MIN_VOLUME=0.60
TURNSENSE_CANDIDATE_TIMEOUT_MS=350
TURNSENSE_MAX_PAUSE_MS=750
TURNSENSE_MIN_SPEECH_MS=150
```

## Remaining Unverified Items & Limitations

- **Synthetic vs. human accuracy:** All evaluation harness figures (`51` synthetic scenarios: `39` interruption + `12` endpointing; `13` holdout) measure **deterministic synthetic transcript/event sequences**, not real human speech accuracy. Do not generalize synthetic precision/recall or `10/12` uninterrupted synthetic backchannels (`0/2` holdout) to real-world human backchannel reliability without physical recordings.
- **Acoustic noise validation:** Real cough, keyboard typing, room echo, and natural human `"hmm"` prosody remain unverified in controlled acoustic tests. Note: synthetic Windows SAPI `"hmm."` was transcribed by Deepgram Nova-3 as `"I'm..."` in live test `5.2`.
- **Manual RAG latency:** Observed RAG retrieval cancellation/cleanup latency during live manual testing (~`976 ms` between `generation_invalidated` and `retrieval_cancelled`) reflects remote HTTP/Supabase TLS transaction unwinding and remains a performance limitation to benchmark in the deployment region (Milestone 7).
- **Docker endurance run** used mocked STT/LLM/TTS providers with real Silero VAD + TurnSense (`305s`, 61 TurnSense ops, 5 reconnect cycles, peak `164.39 MiB`, `9.71%` CPU throttle ratio, `7.35 ms` max loop lag, `0` OOM, `1` shared Silero instance, Smart Turn V3 not loaded).

## Manual Human Microphone Session & Closure Investigations

### Observed Sequences

- **Interruption A (accepted):** `07:03:35.000 vad_speech_started` → `07:03:35.001 interruption_candidate_started` → `07:03:35.296 playback_pause_requested` → `07:03:35.300 playback_pause_confirmed` → `07:03:35.669 interruption_confirmed` → `07:03:35.670 generation_invalidated` → `07:03:35.672 playback_cleared` (~`296 ms` delayed pause, ~`669 ms` total to confirm).
- **Interruption B (during active RAG retrieval):** `07:04:06.578 vad_speech_started` → `07:04:06.578 interruption_candidate_started` → `07:04:06.789 unstable_interim` → `07:04:06.876 playback_pause_requested` → `07:04:06.876 playback_pause_confirmed` → `07:04:07.770 meaningful_speech` / `interruption_confirmed` / `generation_invalidated` → `07:04:07.773 playback_cleared` → `07:04:08.746 retrieval_cancelled`.

### Finding 1: Interruption B Timing (~1,192 ms vs. `TURNSENSE_MAX_PAUSE_MS=750`)

- Deterministic replay against `evaluate_candidate()` confirms:
  - Both `deadline_at` and Phase 2 `remaining_to_max` are anchored strictly to `cand.vad_onset_at` (`07:04:06.578`), **not** `playback_pause_requested` or `unstable_interim`.
  - Unstable interims never reset, modify, or postpone the deadline or timer.
  - `_candidate_timer()` runs as an independent `asyncio.Task` inside `_InboundEventProcessor`, outside `_PreLLMEventProcessor.process_frame()`, and `OutputTransportMessageUrgentFrame` bypasses blocked `LLMContextFrame` queues (confirmed by `07:04:06.876` pause request/confirm in `<1 ms`).
  - At `vad_onset_at + 750 ms` (`07:04:07.328`), `evaluate_candidate()` **always** returns a terminal decision (`confirm_interrupt / sustained_speech` if `vad_stopped=False`, or `reject_resume / insufficient_evidence` if `vad_stopped=True`). A raw VAD stop is not required to confirm sustained speech.
- Therefore, the ~`442 ms` overrun past `07:04:07.328` was not caused by TurnSense decision logic; it indicates event-loop scheduling delay/jitter during active RAG I/O (note: per-turn `httpx.AsyncClient()` creation measured `113.99 ms` cold / `~11 ms` warm on Windows) allowing the queued `meaningful_speech` frame to execute before the delayed timer callback resumed.
- Regression tests added: `test_interruption_b_deadline_anchored_to_vad_onset_not_interim_or_pause` and `test_candidate_timer_fires_during_active_rag_retrieval`.

### Finding 2: Retrieval Cancellation Delay (~976 ms)

- In Pipecat `1.19.0`, `FrameProcessor._start_interruption()` cancels the processor task executing `self._retriever.retrieve(...)` and **awaits** its completion before propagating `InterruptionFrame` downstream.
- Previously, `_PreLLMEventProcessor` emitted a single `retrieval_cancelled` event only **after** `retrieve()` finished unwinding (HTTP close + SQLAlchemy/asyncpg transaction rollback over remote TLS to Supabase), conflating dispatch, cancellation, invalidation, and cleanup.
- `_PreLLMEventProcessor` now emits separated metrics without abandoning DB transactions: `retrieval_cancel_requested`, `retrieval_task_cancelled`, `retrieval_result_invalidated`, and `retrieval_cleanup_completed` (with `duration_ms` and `cancel_to_cleanup_ms`).
- Browser `playback_cleared` still completed in **`3 ms`** (`07:04:07.773`) because the `interruption` control event is dispatched as an urgent `SystemFrame` before `broadcast_interruption()`.

### Event-Driven Browser Acknowledgement Verification (Playwright Chromium)

- Verified real compiled `PCMPlaybackManager` inside isolated Chromium (`--use-fake-device-for-media-stream`, `0` console errors) using event-driven completion checks with bounded deadlines (no arbitrary fixed `250 ms` wait):
  - Normal generation `1`: `playback_completed` ack emitted **exactly once** (`gen1AckCount=1`).
  - Cancelled generation `2`: zero completion acks (`gen2AckSeen=false`), `lateResume2Applied=false`, `latePcm2Accepted=false`, `micActiveDuringPause=true`.
  - Resumed generation `3`: `micActiveDuringPause3=true`, `resume3Applied=true`, `playback_completed` ack emitted **exactly once** (`gen3AckCount=1`).
  - Final ack sequence: **`[1, 3]`** (`PLAYWRIGHT_ACK_VERIFICATION=PASS`).

## Mandatory Live Verification Results

### Temporary Pause Investigation & Timing Config (`n=39` interruption scenarios)

- Every VAD onset immediately emits `playback_pause` before STT evidence arrives: **17/17 (100.0%) temporary false pause rate**, **0/12 (0.0%) completely uninterrupted backchannels**, `p50=280.0 ms`, `p95=400.0 ms`, `5,060 ms` total unnecessary silence (`0/17` irreversible false cancellations).
- `DEEPGRAM_TTFS_P99 = 0.35s` in Pipecat `1.19.0`. `VAD_STOP_SECS=0.60` triggers both Pipecat warnings (`!= 0.2` and `>= 0.35`) because `SpeechTimeoutUserTurnStopStrategy` collapses its STT safety-net wait to `0s` and relies on TurnSense's adaptive `user_speech_timeout`.
- **Defect fixed:** TurnSense candidate timers were not cancelled immediately on browser `playback_completed` ack (`_on_playback_completed` in `backend/app/voice/pipeline.py` now cancels any active candidate matching the completed `generation_id`).

### Real Silero VAD `stop_secs` Benchmark (`n=5` complete, `n=30` incomplete pauses, `14.32s` continuous speech)

| `VAD_STOP_SECS` | Speech End → VAD Stop (p50 / p95) | Premature Splits (`n=30`) | Splits at `100/200/300/500/750/1000 ms` (of 5) | 14.32s Speech Splits | Lost Turns |
|---|---:|---:|---|---:|---:|
| `0.20` | 208.0 / 260.0 ms | 21/30 (70.0%) | `1 / 4 / 4 / 4 / 4 / 4` | 3 | 0 |
| `0.30` | 304.0 / 356.0 ms | 18/30 (60.0%) | `1 / 1 / 4 / 4 / 4 / 4` | 3 | 0 |
| `0.45` | 464.0 / 516.0 ms | 12/30 (40.0%) | `0 / 0 / 0 / 4 / 4 / 4` | 1 | 0 |
| **`0.60` (kept)** | **624.0 / 676.0 ms** | **10/30 (33.3%)** | **`0 / 0 / 0 / 2 / 4 / 4`** | **1** | **0** |

### Live Provider-Backed TurnSense Run (Supabase + Deepgram Nova-3 + Groq + Aura + Gemini RAG)

- `5.1` Ordinary (greeting + 2-turn memory + RAG): **PASS** (`greeting_count=1`, `"Hi Alex, the consultation fee for a new patient is $80."` → `"Alex."`, `0` stale audio).
- `5.2` Backchannel `"hmm"` (SAPI synthetic): **STT quirk** — Deepgram transcribed SAPI `"hmm."` as `"I'm..."`, so TurnSense legitimately interrupted (`0` stale audio).
- `5.3` Compound `"Okay, but what does the crown cost?"`: **PASS** (interim `"Okay."` arrived `+23 ms`, resumed at `+752.5 ms`, cancelled once `"Okay. But what does the crown"` arrived, grounded RAG reply `"A porcelain crown costs $1,200 per tooth."`, `0` stale audio).
- `5.4` Explicit pause `"Wait."` + follow-up: **PASS** (`reason="stop_command"`, no unnecessary LLM reply, follow-up answered `"We’re open Monday through Saturday, from 9 AM to 6 PM."`, `0` stale audio).
- `5.5` Meaningful interruption `"Actually, I meant the consultation fee."`: **PASS** (first interim arrived `+938 ms` after VAD onset, safe `max_pause_timeout` resume then cancel, grounded RAG reply `"The consultation fee for a new patient is $80."`, `0` stale audio).
- `5.7` RAG interruption: **PASS** (gen 2 cancelled, gen 3 retrieved fresh `S1` and answered `"A root canal treatment costs $950, excluding the crown."`, `0` stale audio).
- `5.9` Disconnect while paused + reconnect: **PASS** (`active_sessions=0`, reconnect succeeded, final `active_sessions=0`).
- All temporary Supabase users, orgs, agents, documents, and Storage objects were cleaned up.

### Active Docker Endurance (305s) & 5-Reconnect Benchmark (`aerovoice-pipecat:m4-verified`)

Hard limits: `--memory=512m --memory-swap=512m --cpus=0.1` (`ENABLE_VAD=true`, `ENABLE_INTERRUPTION=true`, `ENABLE_TURNSENSE=true`, `ENABLE_SMART_TURN=false`, mocked STT/LLM/TTS providers):

| Phase | `VmRSS` (MiB) | Cgroup Current (MiB) | Cgroup Peak (MiB) | `anon` / `file` (MiB) | CPU Throttle Ratio | Active Tasks |
|---|---:|---:|---:|---:|---:|---:|
| Idle | 109.27 | 113.33 | 115.05 | 88.30 / 21.38 | 1.0000 (init) | 1 |
| Endurance (305s, 61 ops) | 152.23 | 163.65 | **164.39** | 110.18 / 49.32 | **0.0971** | 1 |
| Reconnects 1–5 | 152.36–152.48 | 163.55–163.85 | **164.39** | 110.11 / 49.32 | **0.0929** | 1 |

`max_loop_lag_ms=7.35`, `oom=0`, `oom_kill=0`, `shared_silero_instances=1`, `smart_turn_loaded=false`, `timer_alive_after_reset=false` on all cycles.

### Final TurnSense Optimization (Delayed Pause `300 ms` + Sustained Speech + Unstable Fragment)

- **Comparison (`n=39` interruption scenarios):**
  - Immediate pause (`0 ms`): `17/17 (100.0%)` temp false pauses, `0/12 (0.0%)` uninterrupted backchannels, `5,060 ms` unnecessary silence.
  - **Delayed pause (`300 ms`, selected):** **`4/17 (23.5%)`** temp false pauses, **`10/12 (83.3%)`** uninterrupted backchannels, **`650 ms`** unnecessary silence (`-87.2%`), `0/17` irreversible false cancels, `310/450 ms` meaningful p50/p95, `200 ms` stop p50, **0** extra WebSocket protocol events.
  - Adaptive ducking (simulated): identical accuracy/pause/silence metrics to `300 ms` delayed pause, while adding `39` ducking events (`140 ms` median attenuated assistant speech) and extra frontend/protocol complexity — rejected in favor of delayed pause.
  - Holdout split (`n=10`): `0/4` irreversible false cancels, `3/4` temp false pauses, `0/2` uninterrupted backchannels (`bc_11=310ms`, `bc_12=340ms`), unnecessary silence dropped `1,210 → 150 ms` (`-87.6%`).
- **Sustained-speech fix:** `_InboundEventProcessor` now observes raw `VADUserStoppedSpeakingFrame`/`VADUserStartedSpeakingFrame` broadcast upstream by `LLMUserAggregator`, and `evaluate_candidate()` confirms `sustained_speech` when VAD stays active past `max_pause_ms` without a backchannel (instead of prematurely resuming mid-sentence).
- **Live re-verification (`TURNSENSE_PAUSE_DELAY_MS=300`):** `5.6` (`"Yeah."` after direct question), `5.8` (consecutive interruptions), `retest_5.5` (confirmed `reason="sustained_speech"` with **0 premature resumes**), and `retest_5.4` (`reason="stop_command"` with **0 pauses/resumes**) all **PASS** with `0` stale audio.
- **Playwright Chromium playback matrix:** real `PCMPlaybackManager` inside headless Chromium (`0` console errors) verified `normal_playback`, `reversible_pause`, `stale_candidate_rejected`, `playback_resume`, `confirmed_cancel`, `latePcmAccepted=false`, `agent_switch_while_paused`, and `logout_disconnect_cleanup`.
- **Final Docker check (`aerovoice-pipecat:m4-final`, `--memory=512m --memory-swap=512m --cpus=0.1`):** `VmRSS=153.18 MiB`, cgroup peak `219.74 MiB` (`anon=109.82 MiB`, `file=104.48 MiB`), `shared_silero_instances=1`, `smart_turn_loaded=false`, `oom=0`, flat across 5 reconnects.

### Final Regression Checks

- `uv sync --locked`: **PASS**
- `uv run pytest -W error::RuntimeWarning`: **239 passed, 3 skipped, 0 failed** (including 3 new closure regression tests)
- `scripts/validate_lifecycle.py`: **PASS** (12/12 cycles, `active=0`, `open_providers=0`)
- `scripts/eval_turnsense.py --split all`: **PASS** (`51` scenarios: `39` interruption + `12` endpointing, `0` failures)
- `scripts/eval_turnsense.py --split holdout`: **PASS** (`13` scenarios, `0` failures)
- `npm run test:voice`: **20/20 passed**
- `npx tsc --noEmit`, `npm run lint`, `npm run build`: **PASS**
- Isolated Playwright Chromium event-driven playback acks: **PASS** (`totalAcks=[1, 3]`, `0` console errors)
- `docker build -t aerovoice-pipecat:m4-final .`: **PASS** (unchanged runtime behavior since benchmark; 5-minute endurance run not repeated)
