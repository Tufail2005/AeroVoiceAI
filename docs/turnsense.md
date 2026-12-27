# TurnSense — Turn Detection, Interruption Handling & Evaluation

TurnSense is AeroVoiceAI's integrated, deterministic turn-detection and interruption-management subsystem built inside `backend/app/voice/turnsense/` and integrated with Pipecat `1.19.0` and the browser `PCMPlaybackManager`.

> **Note:** TurnSense is a deterministic, rule- and state-machine-based engineering subsystem (no extra hosted LLM classifier and no custom trained proprietary model).

## Architecture

TurnSense separates pure decision logic from Pipecat frame processing and Web Audio transport:

- `backend/app/voice/turnsense/state.py` — per-session `TurnSenseSessionState` and `InterruptionCandidate` records.
- `backend/app/voice/turnsense/decision.py` — context-aware backchannel detection, standalone pause-command detection, and `evaluate_candidate()`.
- `backend/app/voice/turnsense/endpointing.py` — adaptive English endpointing heuristics (`complete_short_question`, `short_answer`, `complete_statement`, `incomplete_phrase`, `continuation_number_or_address`, `hesitation`).
- `frontend/src/lib/voice/playback.ts` — cursor-tracked reversible playback (`pauseGeneration` / `resumeGeneration`) that never suspends the shared microphone `AudioContext`.
- `backend/scripts/eval_turnsense.py` — reproducible evaluation harness exercising the real production logic against `backend/tests/fixtures/turnsense/scenarios.json`.

## Interruption State Machine

```mermaid
stateDiagram-v2
    [*] --> idle
    idle --> assistant_active: generation_started
    assistant_active --> playback_paused: VAD onset (TurnSense)
    playback_paused --> interruption_confirmed: meaningful / stop command
    playback_paused --> interruption_rejected: backchannel / VAD stop / timeout
    interruption_rejected --> resuming: emit playback_resume
    resuming --> assistant_active: browser resumes cursor
    interruption_confirmed --> cancelled: invalidate gen & cancel RAG/LLM/TTS
    cancelled --> idle: browser clears playback
```

## Reversible Interruption Sequence

```mermaid
sequenceDiagram
    participant U as User / Browser
    participant B as Backend (Pipecat + TurnSense)
    participant P as Providers (RAG / Groq / Aura)

    B->>U: Binary PCM (gen=1)
    U->>B: VAD speech onset
    B->>U: playback_pause (gen=1, cand=1)
    Note over U: Pauses playback cursor; keeps mic AudioWorklet active
    alt Backchannel ("hmm") or noise-only VAD stop
        B->>U: playback_resume (gen=1, cand=1)
        Note over U: Resumes exact unplayed PCM samples (no replay, no loss)
        Note over P: No new LLM request; generation preserved
    else Meaningful interruption ("Wait, I meant tomorrow.")
        B->>U: interruption (gen=1, cand=1)
        B->>P: Cancel RAG, LLM stream, and TTS context
        Note over U: Clears scheduled & paused audio; rejects late gen=1 PCM
    end
```

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `ENABLE_TURNSENSE` | `true` (`.env.example`) / `false` (`Settings` default) | Enable speculative pause, backchannel recovery, and adaptive endpointing. Set `false` for M3 baseline. |
| `ENABLE_SMART_TURN` | `false` | Optional Pipecat `LocalSmartTurnAnalyzerV3` endpointing (shared stateless ONNX session). |
| `TURNSENSE_CANDIDATE_TIMEOUT_MS` | `350` | Initial evidence window before evaluating an ambiguous candidate. |
| `TURNSENSE_PAUSE_DELAY_MS` | `300` | Unpaused evidence window after VAD onset before emitting `playback_pause` (prevents pausing on brief backchannels/noise). Set `0` for immediate pause. |
| `TURNSENSE_MAX_PAUSE_MS` | `750` | Hard cap on speculative playback pause anchored to `vad_onset_at` (candidate creation time), never reset by unstable interims. Confirms `sustained_speech` if VAD remains active, or safely resumes if VAD stopped. |
| `TURNSENSE_MIN_SPEECH_MS` | `150` | Minimum speech window before rejecting empty VAD stops. |

## Timing Semantics & Retrieval Cancellation Instrumentation

- **Deadline anchor:** `deadline_at` and Phase 2 `remaining_to_max` are anchored strictly to `cand.vad_onset_at` (candidate creation time), **not** to `playback_pause_requested` or `unstable_interim`.
- **Unstable interims:** Transcript revisions update candidate evidence fields only and never reset, postpone, or cancel `_timer_task`.
- **Independence from RAG:** `_candidate_timer()` runs as an independent `asyncio.Task` inside `_InboundEventProcessor`, outside `_PreLLMEventProcessor.process_frame()`. `OutputTransportMessageUrgentFrame` is a Pipecat `SystemFrame` and bypasses any in-flight `LLMContextFrame` retrieval wait.
- **Separated retrieval cancellation events:** When an `InterruptionFrame` interrupts an in-flight RAG lookup in `_PreLLMEventProcessor`, four distinct events are emitted without abandoning DB transaction safety:
  - `retrieval_cancel_requested` — when `InterruptionFrame` arrives while retrieval is active.
  - `retrieval_task_cancelled` — when `asyncio.CancelledError` is observed inside the retrieval coroutine.
  - `retrieval_result_invalidated` — when a late retrieval result returns after generation invalidation and is discarded.
  - `retrieval_cleanup_completed` — in `finally`, recording `duration_ms` and `cancel_to_cleanup_ms` once HTTP/DB cleanup completes.

## Running the Evaluation Harness

```bash
cd backend
PYTHONPATH=. uv run python scripts/eval_turnsense.py --split all
PYTHONPATH=. uv run python scripts/eval_turnsense.py --split holdout
```
