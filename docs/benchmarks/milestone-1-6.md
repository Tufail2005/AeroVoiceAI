# Milestone 1.6 — Resource-Constrained Docker Benchmark & Reconnect Memory Stabilization

> **Path note (Milestone 1.7):** During these benchmarks the FastAPI + Pipecat service lived at `cloud-backend/`. It was migrated to `backend/` in Milestone 1.7; historical measurements and commands below are preserved verbatim.

## Environment & Versions

- **Host OS:** Windows (Docker Desktop `desktop-linux`, Cgroup v2, `cgroupfs`)
- **Docker Engine / Client:** `28.5.1 / 28.5.1`
- **Container runtime:** `python:3.12-slim` with `uv 0.6` (`--workers 1`)
- **Key package versions:** Python `3.12.13` (host) / `3.12.16` (image), `pipecat-ai 1.19.0`, `onnxruntime 1.32.0`, `numpy 2.5.5`
- **Resource limits (all benchmark containers):** `--memory=512m --memory-swap=512m --cpus=0.1`
- **Target memory ceiling:** `< 450 MiB` peak RSS/cgroup memory
- **Audio fixtures (host-only, excluded from image):** `cloud-backend/tests/fixtures/audio/turn1_en.wav` (`3.82 s`, 16 kHz mono PCM16), `turn2_en.wav` (`2.88 s`, 16 kHz mono PCM16)
- **Generated audio / raw JSON artifacts (ignored by Git):** `cloud-backend/.artifacts/`

---

## 1. Initial Live Benchmarks (Pre-Fix)

### 1.1 Five-Minute Endurance Call *(live Deepgram Nova-3 + Groq + Deepgram Aura)*

- **Container config:** `DEEPGRAM_LANGUAGE=en`, `ENABLE_INTERRUPTION=true`, `ENABLE_VAD=true`, `VAD_START_SECS=0.15`, `VAD_STOP_SECS=0.60`, `ENABLE_SMART_TURN=false`, `MAX_SESSION_DURATION_SECONDS=360` (temporarily raised from 180 s).
- **Duration:** `~305 s` continuous WebSocket call, **7/7 live turns completed**.
- **Baseline idle memory:** `66.57 MiB / 512 MiB` (`ext_tcp=0`).
- **Peak memory:** `126.3 MiB` (flat `125.7–126.3 MiB` across all 7 turns).
- **Average reported CPU:** `6.61%` (Docker stats scale).
- **`session_ready` cold start:** `16.28 s` (under `0.1 vCPU`).
- **Client first-audio-after-speech-end:** Turn 1 (cold) `3090.0 ms`; warm turns 2–7 `1700.0–2270.4 ms`.
- **Server-side warm timings (Turns 2–4):** LLM TTFT `263–425 ms`, TTS TTFB `255–263 ms`, `turn_commit_to_first_audio` `572–690 ms`, internal `tts_to_sent` `1.05–1.11 ms`.
- **External sockets after disconnect:** `0` (`active_sessions=0`).
- **Embedded RIFF header detected:** No.

### 1.2 Initial Five-Reconnect Test *(live, pre-fix)*

- **External sockets after disconnect:** `0` on all 5/5 cycles (`active_sessions=0`).
- **Client first-audio-after-speech-end:** `1663.3–1810.1 ms`.
- **Memory trend:** `125.4 → 137.2 → 148.0 → 151.2 → 159.6 → 170.1 MiB` (**+44.7 MiB** across 5 reconnects, `~9 MiB/session`).

---

## 2. Controlled Memory & CPU Isolation *(mocked STT/LLM/TTS, real FastAPI + WS + Pipecat + SessionManager + Silero)*

Both configurations ran in fresh Docker containers (`--memory=512m --memory-swap=512m --cpus=0.1`) with identical `turn1_en.wav` workloads and `1.5 s` post-cleanup settle intervals.

| Metric | Config A (`ENABLE_VAD=false`, 30 cycles) | Config B Pre-Fix (`ENABLE_VAD=true`, 30 cycles) | Config B Post-Fix (`ENABLE_VAD=true`, 50 cycles) |
|---|---|---|---|
| Baseline cgroup memory | `96.31 MiB` (`anon 92.18, file 0.0`) | `95.00 MiB` (`anon 91.10, file 0.0`) | `96.27 MiB` (`anon 92.18, file 0.0`) |
| Cycle 1 | `95.99 MiB` | `145.11 MiB` | `118.25 MiB` |
| Cycle 5 (warm-up) | `96.31 MiB` | `177.40 MiB` | `119.17 MiB` |
| Cycle 10 | `96.55 MiB` | `198.79 MiB` | `119.99 MiB` |
| Cycle 20 | `96.73 MiB` | `207.60 MiB` | `120.24 MiB` |
| Cycle 30 | `97.00 MiB` | `220.67 MiB` | `120.30 MiB` |
| Cycle 50 | — | — | `121.09 MiB` |
| **Max / Peak cgroup memory** | `97.12 / 97.38 MiB` | `220.67 / 221.10 MiB` | **`121.32 / 121.65 MiB`** |
| **Final / Max Python RSS** | `118.25 / 118.25 MiB` | `235.95 / 235.95 MiB` | **`164.31 / 164.31 MiB`** |
| **Post-warm-up growth** | `+0.028 MiB/cycle` | **`+1.731 MiB/cycle`** | **`+0.043 MiB/cycle`** |
| Live ONNX `InferenceSession`s | `0` | Up to **`7`** | **Always `1`** |
| Threads / Open FDs / Pending tasks | `1 / 15 / 4` | `1 / 18 / 4` | `1 / 18 / 4` |
| Warm `session_ready` | `~95 ms` | `~300–600 ms` | **`~12–100 ms`** |
| **Overall CPU budget util (`0.1 vCPU`)** | `31.79%` (avg `31.67%`, peak `37.87%`) | `50.61%` (avg `52.22%`, peak `67.04%`) | `50.87%` (avg `50.72%`, peak `74.41%`) |
| **Throttle ratio (`nr_throttled / nr_periods`)** | `12.15%` | `18.42%` | **`14.65%`** |
| Max event-loop lag | `555.62 ms` | `1046.67 ms` (first load) | `1057.59 ms` (first load; warm `~155–455 ms`) |
| Replies completed / OOMKilled | `30/30` / `false` | `29/30` / `false` | **`50/50`** / `false` |

### Root Cause Confirmed

1. **Primary cause (native ONNX Runtime allocation):** `build_voice_pipeline()` instantiated a fresh `SileroVADAnalyzer` per session, creating a new `onnxruntime.InferenceSession` each time.
2. **Amplifier (cyclic GC deferral):** Pipecat's `Pipeline`/`PipelineTask` sit in a temporary cyclic reference group until Python's generational GC sweeps them (every ~4–8 sessions). With `ENABLE_VAD=true`, that reference cycle held up to **7 concurrent `SileroVADAnalyzer` + ONNX `InferenceSession` objects** alive simultaneously, ratcheting up native arena memory (`145 → 177 → 199 → 208 → 221 MiB`).
3. **Why isolated `del a` looked smaller:** In an isolated loop that immediately freed each `SileroVADAnalyzer` (`A_create_dispose`), RSS settled at `93.62 MiB`, whereas reusing a single model session (`B_shared_model`) stayed completely flat at `95.25 MiB` across all 30 iterations with zero model-reload CPU cost.

### Minimal Verified Fix

Added `_get_shared_silero_session()` and `create_session_silero_vad_analyzer()` in `cloud-backend/app/voice/pipeline.py`:
- Lazily caches **only** the stateless, read-only `onnxruntime.InferenceSession` when `ENABLE_VAD=true` (`ENABLE_VAD=false` still never imports `onnxruntime`).
- Allocates a fresh `SileroOnnxModel` (`reset_states()`), `SileroVADAnalyzer`, `VADAnalyzer`, `_vad_buffer`, `_volume_tracker`, `_prev_volume`, `_vad_state`, `_vad_starting_count`, `_vad_stopping_count`, `_windows_since_reset`, and `_low_confidence_windows` per session.
- Added regression test `test_shared_silero_onnx_session_isolates_per_session_state` in `cloud-backend/tests/test_milestone_1_3_3b.py`.
- No unconditional `gc.collect()` added, no `.venv` edits, no new dependencies.

---

## 3. Live Regression Verification *(post-fix, 5 sequential live sessions)*

| Cycle | Before-fix `after_mem` | Post-fix `after_mem` | `vad_initialized` | First audio after speech end | `after_ext_tcp` | `active_sessions` |
|---|---|---|---|---|---|---|
| 1 | `137.2 MiB` | `125.0 MiB` | `901.29 ms` (cold) | `2910.1 ms` | `0` | `0` |
| 2 | `148.0 MiB` | `125.1 MiB` | `0.12 ms` | `1725.5 ms` | `0` | `0` |
| 3 | `151.2 MiB` | `125.1 MiB` | `0.05 ms` | `1782.2 ms` | `0` | `0` |
| 4 | `159.6 MiB` | `125.1 MiB` | `0.07 ms` | `1669.1 ms` | `0` | `0` |
| 5 | `170.1 MiB` | `125.1 MiB` | `0.05 ms` | `1722.0 ms` | `0` | `0` |

- `OOMKilled=false`, `had_error: false` on all `provider_disconnected` logs (`stt`/`tts` closed in `0.02–0.04 ms`).
- Total memory growth across 5 live reconnects dropped from **`+44.7 MiB`** to **`+0.1 MiB`**.

---

## 4. VAD Stop Timing Comparison (`VAD_STOP_SECS=0.60` vs `0.30`)

*Offline deterministic analysis on `turn1_en.wav` and `turn2_en.wav` using `create_session_silero_vad_analyzer` (the live `smoke_voice.py` probe for `0.30` timed out at its 15 s `session_ready` cold-start wait under `0.1 vCPU`).*

| Setting | Fixture | Duration | Mid-utterance pause handling | Final `QUIET` after fixture end | Premature stops |
|---|---|---|---|---|---|
| `0.60 s` | `turn1_en.wav` | `3.82 s` | No pause | `+280.0 ms` (`4.10 s`) | `0` |
| `0.60 s` | `turn2_en.wav` | `2.88 s` | Bridges `1.52→1.64 s` (`120 ms`) pause | `+420.0 ms` (`3.30 s`) | `0` |
| `0.30 s` | `turn1_en.wav` | `3.82 s` | No pause | `-40.0 ms` (`3.78 s`) | `0` |
| `0.30 s` | `turn2_en.wav` | `2.88 s` | Bridges `1.52→1.64 s` (`180 ms` margin left) | `+100.0 ms` (`2.98 s`) | `0` |

**Decision:** Retain `VAD_STOP_SECS=0.60` for now. `0.30 s` saves `~320 ms` at turn end but halves mid-sentence pause tolerance; proper multi-pause tuning belongs to Milestone 4.

---

## 5. RuntimeWarning Resolution

- **Root cause:** `test_tombstone_never_arrives_cleared_at_interruption_fence` in `tests/test_milestone_1_3_3b.py` passed `InterruptionFrame` directly to `_PostTTSEventProcessor` without calling `setup(FrameProcessorSetup(...))`, so Pipecat raised `TaskManager is not initialized` before awaiting `__process_frame_task_handler`.
- **Fix:** Initialized `FrameProcessorSetup(clock=SystemClock(), task_manager=TaskManager(), pipeline_worker=None)` and called `await proc.cleanup()` in `finally`.
- **Verification:** `uv run pytest -W error::RuntimeWarning` → **`147 passed, 19 warnings`** (zero `RuntimeWarning`s; only Pipecat 1.3.0 `DeprecationWarning`s for `PipelineTask`, `PipelineRunner`, and `WorkerRunner.run` remain).

---

## 6. Legacy Node.js Comparison Limitations

- Ran in `node:22-slim` with identical Docker limits (`--memory=512m --memory-swap=512m --cpus=0.1`) by compiling `backend/src/` to scratch space without modifying `backend/` (its checked-in `dist/` was stale and referenced `livekit-server-sdk`).
- Idle baseline RAM was lower (`31.53–32.78 MiB`).
- After 5 reconnects with `backend/.env`, Groq returned `401 Invalid API Key`, `DeepgramSTT` repeatedly reconnected inside its `open` handler, and **4 external TCP sockets leaked** (`est=4, ext=4, tw=7`). A 1-turn follow-up using `cloud-backend/.env` also returned `0` audio bytes.

---

## 7. Reproduction Commands

```bash
# Build production image (no test fixtures or .env copied)
docker build -t aerovoice-pipecat cloud-backend

# Run with Render Free approximation limits
docker run -d --name aero-bench --memory=512m --memory-swap=512m --cpus=0.1 \
  --env-file cloud-backend/.env -e ENABLE_VAD=true -e MAX_SESSION_DURATION_SECONDS=360 \
  -p 8000:8000 aerovoice-pipecat

# Host live smoke check
cd cloud-backend
uv run python scripts/smoke_voice.py \
  --wav tests/fixtures/audio/turn1_en.wav \
  --wav2 tests/fixtures/audio/turn2_en.wav \
  --output .artifacts/audio/reply_24k.wav

# Backend tests (fail on RuntimeWarning) & lifecycle validation
uv run pytest -W error::RuntimeWarning
PYTHONPATH=. uv run python scripts/validate_lifecycle.py
```

---

## 8. Known Limitations & Recommendation

- **Known limitations:**
  - `cloud-backend/.env` line 32 still has `ENABLE_VAD=false` (left untouched per policy); Docker tests explicitly passed `-e ENABLE_VAD=true`.
  - Cold-start `session_ready` under `0.1 vCPU` is `~16 s` on the first session after container start (warm reconnects are `12–100 ms`).
  - Pipecat's `Pipeline`/`PipelineTask` cyclic references still delay Python object collection by several sessions (harmless once the ONNX session is shared, as shown by `+0.043 MiB/cycle` over 50 sessions).
  - Live `VAD_STOP_SECS=0.30` timing comparison was not repeated past the 15 s cold-start timeout; offline analysis was recorded instead.
- **Final recommendation:** **Adopt FastAPI + Pipecat (`aerovoice-pipecat`)** with stateless Silero ONNX session reuse. It meets the `< 450 MiB` memory ceiling with `~325 MiB` of headroom (`121.65 MiB` peak over 50 VAD-enabled cycles, `125.1 MiB` flat over 5 live reconnects), stays within `~51%` of a `0.1 vCPU` budget, and closes all provider sockets cleanly. Legacy backends remain preserved untouched until Render deployment validation is complete.
