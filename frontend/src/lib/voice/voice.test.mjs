import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import vm from "node:vm";
import { fileURLToPath, pathToFileURL } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const TEST_DIST_DIR = path.resolve(
  __dirname,
  "../../../.voice-test-dist",
);

const {
  AUDIO_FRAMING,
  PCM_FRAME_BYTES,
  PCM_FRAME_SAMPLES,
  SESSION_READY_TIMEOUT_MS,
  WS_HANDSHAKE_TIMEOUT_MS,
  applyToolExecutionEvent,
  applyTranscriptEvent,
  createConnectionLifecycle,
  mapErrorCodeToMessage,
  markTranscriptInterrupted,
  normalizeWebSocketUrl,
  parseServerEvent,
} = await import(pathToFileURL(path.join(TEST_DIST_DIR, "protocol.js")).href);

const { StreamingPCMResampler, float32ToInt16 } = await import(
  pathToFileURL(path.join(TEST_DIST_DIR, "resampler.js")).href
);

const { PCMPlaybackManager, decodeFramedPCM, decodePCM16LEToFloat32 } =
  await import(pathToFileURL(path.join(TEST_DIST_DIR, "playback.js")).href);

function frameWithGeneration(generationId, pcmInt16) {
  const payload = new Uint8Array(pcmInt16.buffer);
  const out = new Uint8Array(4 + payload.byteLength);
  const view = new DataView(out.buffer);
  view.setUint32(0, generationId, false);
  out.set(payload, 4);
  return out.buffer;
}

function rms(samples) {
  let sum = 0;
  for (let i = 0; i < samples.length; i++) {
    sum += samples[i] * samples[i];
  }
  return Math.sqrt(sum / Math.max(1, samples.length));
}

function createFakeAudioContext() {
  let currentTime = 1.0;
  const createdNodes = [];
  return {
    get currentTime() {
      return currentTime;
    },
    set currentTime(val) {
      currentTime = val;
    },
    state: "running",
    destination: { kind: "destination" },
    createdNodes,
    createBuffer(channels, length, sampleRate) {
      return {
        numberOfChannels: channels,
        length,
        sampleRate,
        duration: length / sampleRate,
        data: null,
        copyToChannel(src) {
          this.data = new Float32Array(src);
        },
      };
    },
    createBufferSource() {
      const node = {
        buffer: null,
        onended: null,
        startedAt: null,
        stopped: false,
        disconnected: false,
        connect() {},
        disconnect() {
          this.disconnected = true;
        },
        start(when = 0) {
          this.startedAt = when;
        },
        stop() {
          this.stopped = true;
        },
      };
      createdNodes.push(node);
      return node;
    },
  };
}

// --- Protocol & URL tests ---

test("normalizeWebSocketUrl handles http, https, ws, wss, trailing slashes and rejects bad URLs", () => {
  assert.equal(normalizeWebSocketUrl("http://localhost:8000"), "ws://localhost:8000/ws");
  assert.equal(normalizeWebSocketUrl("http://localhost:8000/"), "ws://localhost:8000/ws");
  assert.equal(normalizeWebSocketUrl("http://localhost:8000/ws"), "ws://localhost:8000/ws");
  assert.equal(normalizeWebSocketUrl("http://localhost:8000/ws/"), "ws://localhost:8000/ws");
  assert.equal(normalizeWebSocketUrl("https://api.example.com"), "wss://api.example.com/ws");
  assert.equal(normalizeWebSocketUrl("ws://127.0.0.1:8000/ws"), "ws://127.0.0.1:8000/ws");
  assert.equal(normalizeWebSocketUrl("wss://api.example.com/"), "wss://api.example.com/ws");

  assert.throws(() => normalizeWebSocketUrl(""), /empty/i);
  assert.throws(() => normalizeWebSocketUrl("ftp://example.com"), /protocol/i);
  assert.throws(() => normalizeWebSocketUrl("http://user:pass@localhost:8000"), /credentials/i);
  assert.throws(
    () => normalizeWebSocketUrl("http://localhost:8000", "https:"),
    /Insecure ws:\/\//i,
  );
  assert.throws(
    () => normalizeWebSocketUrl("ws://localhost:8000", "https:"),
    /Insecure ws:\/\//i,
  );
});

test("parseServerEvent validates control events and rejects malformed payloads", () => {
  assert.equal(parseServerEvent("not json"), null);
  assert.equal(parseServerEvent("{}"), null);
  assert.equal(parseServerEvent(JSON.stringify({ type: "unknown", session_id: "s1" })), null);
  assert.equal(
    parseServerEvent(JSON.stringify({ type: "transcript", session_id: "s1", role: "user" })),
    null,
  );

  const ready = parseServerEvent(
    JSON.stringify({
      type: "session_ready",
      session_id: "s1",
      audio_in_sample_rate: 16000,
      audio_out_sample_rate: 24000,
      interruption_enabled: false,
    }),
  );
  assert.equal(ready.type, "session_ready");
  assert.equal(ready.session_id, "s1");

  const errorEvent = parseServerEvent(
    JSON.stringify({ type: "error", session_id: "s1", code: "server_busy", message: "busy" }),
  );
  assert.equal(errorEvent.code, "server_busy");
  assert.match(mapErrorCodeToMessage("server_busy"), /already active/i);
});

test("applyTranscriptEvent deduplicates user interim/final and handles assistant streaming", () => {
  let entries = [];
  entries = applyTranscriptEvent(entries, {
    type: "transcript",
    session_id: "s1",
    turn_id: 1,
    role: "user",
    text: "hel",
    is_final: false,
  });
  entries = applyTranscriptEvent(entries, {
    type: "transcript",
    session_id: "s1",
    turn_id: 1,
    role: "user",
    text: "hello there",
    is_final: true,
  });
  // Late interim should never overwrite final.
  entries = applyTranscriptEvent(entries, {
    type: "transcript",
    session_id: "s1",
    turn_id: 1,
    role: "user",
    text: "stale",
    is_final: false,
  });
  assert.equal(entries.length, 1);
  assert.equal(entries[0].text, "hello there");
  assert.equal(entries[0].isFinal, true);

  // Assistant streaming deltas append; final replaces cleanly.
  entries = applyTranscriptEvent(entries, {
    type: "transcript",
    session_id: "s1",
    turn_id: 1,
    role: "assistant",
    text: "Hi ",
    is_final: false,
  });
  entries = applyTranscriptEvent(entries, {
    type: "transcript",
    session_id: "s1",
    turn_id: 1,
    role: "assistant",
    text: "there!",
    is_final: false,
  });
  assert.equal(entries.length, 2);
  assert.equal(entries[1].text, "Hi there!");

  entries = applyTranscriptEvent(entries, {
    type: "transcript",
    session_id: "s1",
    turn_id: 1,
    role: "assistant",
    text: "Hi there!",
    is_final: true,
  });
  assert.equal(entries.length, 2);
  assert.equal(entries[1].text, "Hi there!");
  assert.equal(entries[1].isFinal, true);
});

// --- Audio resampling & PCM tests ---

test("float32ToInt16 clamps clipping and non-finite samples safely", () => {
  assert.equal(float32ToInt16(0), 0);
  assert.equal(float32ToInt16(1), 32767);
  assert.equal(float32ToInt16(2.5), 32767);
  assert.equal(float32ToInt16(-1), -32768);
  assert.equal(float32ToInt16(-3.0), -32768);
  assert.equal(float32ToInt16(Number.NaN), 0);
  assert.equal(float32ToInt16(Number.POSITIVE_INFINITY), 0);
});

test("resampler converts 48000 Hz and 44100 Hz to 16000 Hz exact 640-byte frames with no drift", () => {
  for (const inputRate of [48000, 44100]) {
    const resampler = new StreamingPCMResampler(inputRate, 16000, PCM_FRAME_SAMPLES);
    const seconds = 10;
    const totalInput = inputRate * seconds;
    const frames = [];

    // Feed 128-sample Web Audio render quanta.
    for (let offset = 0; offset < totalInput; offset += 128) {
      const len = Math.min(128, totalInput - offset);
      const chunk = new Float32Array(len);
      for (let i = 0; i < len; i++) {
        chunk[i] = 0.5 * Math.sin((2 * Math.PI * 1000 * (offset + i)) / inputRate);
      }
      resampler.process(chunk, (frame) => frames.push(frame));
    }

    const expectedOutput = 16000 * seconds;
    const drift = Math.abs(resampler.emittedOutputSamples - expectedOutput);
    assert.ok(drift <= 2, `Rate ${inputRate}: drift ${drift} exceeded 2 samples over ${seconds}s`);
    assert.ok(frames.length > 0);
    for (const frame of frames) {
      assert.equal(frame.length, PCM_FRAME_SAMPLES);
      assert.equal(frame.byteLength, PCM_FRAME_BYTES);
    }
  }
});

test("resampler anti-aliases high-frequency content above 8 kHz Nyquist", () => {
  const inputRate = 48000;
  const runTone = (freqHz) => {
    const r = new StreamingPCMResampler(inputRate, 16000, PCM_FRAME_SAMPLES);
    const total = inputRate; // 1 second
    const chunk = new Float32Array(total);
    for (let i = 0; i < total; i++) {
      chunk[i] = 0.8 * Math.sin((2 * Math.PI * freqHz * i) / inputRate);
    }
    const samples = [];
    r.process(chunk, (frame) => {
      for (let i = 0; i < frame.length; i++) samples.push(frame[i] / 32768);
    });
    // Skip initial filter transient.
    return rms(samples.slice(64));
  };

  const passbandRms = runTone(1000);
  const stopbandRms = runTone(14000);
  assert.ok(passbandRms > 0.4, `Expected strong 1 kHz passband, got ${passbandRms}`);
  assert.ok(
    stopbandRms < passbandRms * 0.05,
    `Expected >26 dB stopband attenuation (14 kHz rms=${stopbandRms}, 1 kHz rms=${passbandRms})`,
  );
});

// --- AudioWorklet script test ---

test("capture-worklet emits 640-byte frames, stops on mute, and flushes partial buffer", () => {
  let RegisteredProcessor = null;
  const posted = [];
  const context = {
    sampleRate: 48000,
    AudioWorkletProcessor: class {
      constructor() {
        this.port = {
          onmessage: null,
          postMessage: (msg) => posted.push(msg),
        };
      }
    },
    registerProcessor(_name, ctor) {
      RegisteredProcessor = ctor;
    },
  };

  const scriptPath = path.resolve(
    __dirname,
    "../../../public/audio/capture-worklet.js",
  );
  vm.runInNewContext(fs.readFileSync(scriptPath, "utf8"), context);
  assert.ok(RegisteredProcessor, "Processor was not registered");

  const proc = new RegisteredProcessor();
  // Drop initial { type: "ready" } message.
  posted.length = 0;

  const quantum = new Float32Array(128).fill(0.25);
  const outputQuantum = new Float32Array(128).fill(1.0);
  for (let i = 0; i < 12; i++) {
    proc.process([[quantum]], [[outputQuantum]]);
  }
  assert.ok(outputQuantum.every((s) => s === 0), "Worklet output must stay silent");
  assert.ok(posted.length >= 1, "Expected at least one emitted frame");
  assert.equal(posted[0].byteLength, PCM_FRAME_BYTES);

  // Mute stops emission immediately and clears partial buffer.
  const countBeforeMute = posted.length;
  proc.port.onmessage({ data: { type: "set_muted", muted: true } });
  const loudQuantum = new Float32Array(128).fill(0.9);
  for (let i = 0; i < 20; i++) {
    proc.process([[loudQuantum]], [[outputQuantum]]);
  }
  assert.equal(posted.length, countBeforeMute, "No frames may be emitted while muted");

  // Unmuting with silence must NOT replay the loud muted audio.
  proc.port.onmessage({ data: { type: "set_muted", muted: false } });
  const silentQuantum = new Float32Array(128).fill(0);
  for (let i = 0; i < 20; i++) {
    proc.process([[silentQuantum]], [[outputQuantum]]);
  }
  assert.ok(posted.length > countBeforeMute);
  for (let i = countBeforeMute; i < posted.length; i++) {
    const view = new Int16Array(posted[i]);
    assert.ok(view.every((s) => s === 0), "Unmuted silence must not contain buffered muted audio");
  }
});

// --- Playback manager tests ---

test("PCMPlaybackManager schedules continuous audio, ignores stale sessions, tracks underruns and clears cleanly", () => {
  const ctx = createFakeAudioContext();
  const states = [];
  const underruns = [];
  const manager = new PCMPlaybackManager({
    onPlaybackStateChange: (playing) => states.push(playing),
    onUnderrun: (ms) => underruns.push(ms),
  });
  manager.attachContext(ctx);
  manager.setSession("sess-1");

  // 2400 samples = 100 ms at 24 kHz
  const chunk = new Int16Array(2400);
  chunk.fill(16384);
  const decoded = decodePCM16LEToFloat32(chunk.buffer);
  assert.ok(Math.abs(decoded[0] - 0.5) < 0.001);

  // Stale session chunk must be ignored.
  assert.equal(manager.enqueue(chunk.buffer, "old-session"), false);
  assert.equal(manager.activeNodeCount, 0);

  // First two chunks schedule continuously back-to-back without overlap/gap.
  assert.equal(manager.enqueue(chunk.buffer, "sess-1"), true);
  assert.equal(manager.enqueue(chunk.buffer, "sess-1"), true);
  assert.equal(manager.activeNodeCount, 2);
  assert.deepEqual(states, [true]);

  const [n1, n2] = ctx.createdNodes;
  assert.ok(Math.abs(n2.startedAt - (n1.startedAt + 0.1)) < 1e-6);

  // Simulate underrun by advancing clock past scheduled end.
  ctx.currentTime = n2.startedAt + 0.25;
  assert.equal(manager.enqueue(chunk.buffer, "sess-1"), true);
  assert.equal(underruns.length, 1);

  // clearPlayback stops & disconnects all scheduled nodes immediately.
  manager.clearPlayback();
  assert.equal(manager.activeNodeCount, 0);
  assert.ok(n1.stopped && n1.disconnected);
  assert.ok(n2.stopped && n2.disconnected);
  assert.deepEqual(states, [true, false]);

  // Normal onended completion sets speaking=false only when last node finishes.
  assert.equal(manager.enqueue(chunk.buffer, "sess-1"), true);
  assert.equal(manager.enqueue(chunk.buffer, "sess-1"), true);
  const lastTwo = ctx.createdNodes.slice(-2);
  lastTwo[0].onended();
  assert.equal(states[states.length - 1], true);
  lastTwo[1].onended();
  assert.equal(states[states.length - 1], false);
});

// --- Milestone 1.3.2 framing & interruption tests ---

test("decodeFramedPCM parses 4-byte uint32 BE header and rejects malformed frames", () => {
  const samples = new Int16Array([1000, -1000, 2000, -2000]);
  const framed = frameWithGeneration(9, samples);
  const parsed = decodeFramedPCM(framed);
  assert.ok(parsed);
  assert.equal(parsed.generationId, 9);
  assert.equal(parsed.pcm.byteLength, samples.byteLength);

  assert.equal(decodeFramedPCM(new ArrayBuffer(2)), null);
  assert.equal(decodeFramedPCM(frameWithGeneration(0, samples)), null);
  assert.equal(decodeFramedPCM(new ArrayBuffer(5)), null);
});

test("parseServerEvent parses interruption and session_ready audio_framing", () => {
  const ready = parseServerEvent(
    JSON.stringify({
      type: "session_ready",
      session_id: "s1",
      protocol_version: "1.3.2",
      audio_framing: AUDIO_FRAMING,
      interruption_enabled: true,
    }),
  );
  assert.equal(ready.audio_framing, AUDIO_FRAMING);
  assert.equal(ready.interruption_enabled, true);

  const intr = parseServerEvent(
    JSON.stringify({
      type: "interruption",
      session_id: "s1",
      turn_id: 2,
      generation_id: 3,
      reason: "user_speech",
    }),
  );
  assert.equal(intr.type, "interruption");
  assert.equal(intr.generation_id, 3);
  assert.equal(intr.reason, "user_speech");
});

test("markTranscriptInterrupted freezes interrupted entry against late deltas", () => {
  let entries = applyTranscriptEvent([], {
    type: "transcript",
    session_id: "s1",
    turn_id: 1,
    generation_id: 1,
    role: "assistant",
    text: "Hello ",
    is_final: false,
  });
  entries = markTranscriptInterrupted(entries, "s1", 1);
  assert.equal(entries[0].isInterrupted, true);
  assert.equal(entries[0].isFinal, true);

  entries = applyTranscriptEvent(entries, {
    type: "transcript",
    session_id: "s1",
    turn_id: 1,
    generation_id: 1,
    role: "assistant",
    text: "late tail",
    is_final: false,
  });
  assert.equal(entries[0].text, "Hello ");
});

test("PCMPlaybackManager rejects late cancelled audio, handles rapid interruptions, and ignores delayed old interruption", () => {
  const ctx = createFakeAudioContext();
  const states = [];
  const manager = new PCMPlaybackManager({
    onPlaybackStateChange: (playing) => states.push(playing),
  });
  manager.attachContext(ctx);
  manager.setSession("sess-int");

  const chunk = new Int16Array(2400).fill(8192);
  assert.equal(manager.enqueue(chunk.buffer, "sess-int", 1), true);
  const g1Node = ctx.createdNodes[0];

  // Interrupt generation 1 immediately.
  const res1 = manager.handleInterruption(1);
  assert.equal(res1.applied, true);
  assert.equal(res1.clearedNodes, 1);
  assert.equal(g1Node.stopped, true);
  assert.equal(manager.activeNodeCount, 0);
  assert.equal(states[states.length - 1], false);

  // Rapid duplicate interruption of generation 1 is safe.
  assert.equal(manager.handleInterruption(1).applied, true);

  // Late chunk for cancelled generation 1 is rejected.
  assert.equal(manager.enqueue(chunk.buffer, "sess-int", 1), false);
  assert.equal(manager.staleFramesRejected, 1);

  // Generation 2 plays cleanly.
  assert.equal(manager.enqueue(chunk.buffer, "sess-int", 2), true);
  assert.equal(manager.activeNodeCount, 1);
  const g2Node = ctx.createdNodes[1];

  // Delayed old interruption for generation 1 MUST NOT stop generation 2!
  const staleIntr = manager.handleInterruption(1);
  assert.equal(staleIntr.clearedNodes, 0);
  assert.equal(g2Node.stopped, false);
  assert.equal(manager.activeNodeCount, 1);

  // Stale onended callback from g1Node must not affect g2 state.
  if (g1Node.onended) g1Node.onended();
  assert.equal(manager.activeNodeCount, 1);
});

test("PCMPlaybackManager sends playback_completed ack once after last node ends and suppresses on interruption", () => {
  const ctx = createFakeAudioContext();
  const acks = [];
  const manager = new PCMPlaybackManager({
    onGenerationPlaybackCompleted: (genId) => acks.push(genId),
  });
  manager.attachContext(ctx);
  manager.setSession("sess-ack");

  const chunk = new Int16Array(2400).fill(4096);
  assert.equal(manager.enqueue(chunk.buffer, "sess-ack", 1), true);
  assert.equal(manager.enqueue(chunk.buffer, "sess-ack", 1), true);
  const [n1, n2] = ctx.createdNodes;

  // End boundary received while audio is still playing -> NO ack yet!
  manager.markGenerationEndReceived(1);
  assert.deepEqual(acks, []);

  // First node finishes -> still waiting for second node.
  n1.onended();
  assert.deepEqual(acks, []);

  // Last node finishes -> ack sent ONCE.
  n2.onended();
  assert.deepEqual(acks, [1]);

  // Duplicate end boundary does not send a second ack.
  manager.markGenerationEndReceived(1);
  assert.deepEqual(acks, [1]);

  // Generation 2 interrupted before completion -> never sends playback_completed ack.
  assert.equal(manager.enqueue(chunk.buffer, "sess-ack", 2), true);
  const res = manager.handleInterruption(2);
  assert.ok(res.scheduledDurationSecondsBeforeClear > 0);
  manager.markGenerationEndReceived(2);
  assert.deepEqual(acks, [1]);

  // Generation 3 with ZERO audio chunks -> MUST NEVER emit playback_completed ack (M7.4.3.4).
  manager.markGenerationEndReceived(3);
  assert.deepEqual(acks, [1]);
});

function createFakeTimers() {
  let nextId = 1;
  const tasks = new Map();
  return {
    setTimeout(cb, ms) {
      const id = nextId++;
      tasks.set(id, { cb, ms, cleared: false });
      return id;
    },
    clearTimeout(id) {
      const t = tasks.get(id);
      if (t) t.cleared = true;
    },
    fireAll(predicate = () => true) {
      for (const [id, t] of [...tasks.entries()]) {
        if (!t.cleared && predicate(t.ms)) {
          tasks.delete(id);
          t.cb();
        }
      }
    },
    pendingCount() {
      let count = 0;
      for (const t of tasks.values()) {
        if (!t.cleared) count += 1;
      }
      return count;
    },
    tasks,
  };
}

test("connection lifecycle enforces separate handshake and session_ready timeouts", () => {
  assert.equal(WS_HANDSHAKE_TIMEOUT_MS, 60_000);
  assert.equal(SESSION_READY_TIMEOUT_MS, 30_000);

  // 1. Handshake timeout
  const t1 = createFakeTimers();
  const states1 = [];
  const timeouts1 = [];
  const lc1 = createConnectionLifecycle(t1, {
    onStateChange: (s) => states1.push(s),
    onTimeout: (phase) => timeouts1.push(phase),
  });
  const a1 = lc1.beginHandshake();
  assert.equal(lc1.state, "connecting");
  t1.fireAll((ms) => ms === 60_000);
  assert.deepEqual(timeouts1, ["handshake"]);
  assert.equal(lc1.state, "error");
  // Late onopen after timeout must be ignored.
  assert.equal(lc1.handleSocketOpen(a1), false);
  assert.equal(lc1.state, "error");

  // 2. Session initialization timeout after socket.onopen
  const t2 = createFakeTimers();
  const timeouts2 = [];
  const lc2 = createConnectionLifecycle(t2, {
    onStateChange: () => {},
    onTimeout: (phase) => timeouts2.push(phase),
  });
  const a2 = lc2.beginHandshake();
  assert.equal(lc2.handleSocketOpen(a2), true);
  assert.equal(lc2.state, "initializing");
  // Handshake timer cleared; only session_ready timer pending.
  assert.equal(t2.pendingCount(), 1);
  t2.fireAll((ms) => ms === 30_000);
  assert.deepEqual(timeouts2, ["session_ready"]);
  assert.equal(lc2.state, "error");
  // Late session_ready after timeout must not revive session.
  assert.equal(lc2.handleSessionReady(a2), false);
  assert.equal(lc2.state, "error");
});

test("connection lifecycle handles slow init, disconnect during init, stale timers, and reconnect", () => {
  const t = createFakeTimers();
  const timeouts = [];
  const lc = createConnectionLifecycle(t, {
    onStateChange: () => {},
    onTimeout: (phase) => timeouts.push(phase),
  });

  // 3. Disconnect during initialization clears timer and blocks late callbacks.
  const a1 = lc.beginHandshake();
  assert.equal(lc.handleSocketOpen(a1), true);
  assert.equal(lc.state, "initializing");
  lc.cancel("idle");
  assert.equal(t.pendingCount(), 0);
  assert.equal(lc.handleSessionReady(a1), false);
  assert.equal(lc.state, "idle");

  // 4. Stale timer from timed-out attempt cannot terminate a newer reconnect.
  const a2 = lc.beginHandshake();
  const oldHandshakeCb = [...t.tasks.values()][0].cb;
  t.fireAll((ms) => ms === 60_000);
  assert.deepEqual(timeouts, ["handshake"]);
  assert.equal(lc.state, "error");

  // 5. Reconnect succeeds cleanly after timeout.
  const a3 = lc.beginHandshake();
  assert.ok(a3 > a2);
  assert.equal(lc.handleSocketOpen(a3), true);
  oldHandshakeCb(); // stale callback from a2 must be ignored
  assert.equal(lc.state, "initializing");

  // 6. Successful slow initialization clears session_ready timer.
  assert.equal(lc.handleSessionReady(a3), true);
  assert.equal(lc.state, "ready");
  assert.equal(t.pendingCount(), 0);
  assert.deepEqual(timeouts, ["handshake"]);

  // 7. Repeated disconnect cleanup is idempotent and leaves zero timers.
  lc.cancel("idle");
  lc.cancel("idle");
  assert.equal(lc.state, "idle");
  assert.equal(t.pendingCount(), 0);
  assert.equal(lc.isStale(a3), true);
  assert.equal(lc.handleSessionReady(a3), false);
});

test("parseServerEvent handles Milestone 2 agent metadata and auth error codes", () => {
  const ready = parseServerEvent(
    JSON.stringify({
      type: "session_ready",
      session_id: "s-m2",
      protocol_version: "1.3.2",
      audio_framing: AUDIO_FRAMING,
      agent_id: "11111111-1111-1111-1111-111111111111",
      agent_name: "Dental Receptionist",
      voice_id: "aura-luna-en",
    }),
  );
  assert.equal(ready.agent_id, "11111111-1111-1111-1111-111111111111");
  assert.equal(ready.agent_name, "Dental Receptionist");
  assert.equal(ready.voice_id, "aura-luna-en");

  assert.match(mapErrorCodeToMessage("auth_required"), /sign in/i);
  assert.match(mapErrorCodeToMessage("token_expired"), /expired/i);
  assert.match(mapErrorCodeToMessage("auth_timeout"), /timed out/i);
  assert.match(mapErrorCodeToMessage("agent_inactive"), /inactive/i);
  assert.match(mapErrorCodeToMessage("agent_not_found"), /not be found|access/i);
});

test("parseServerEvent validates Milestone 3 knowledge_sources events", () => {
  const evt = parseServerEvent(
    JSON.stringify({
      type: "knowledge_sources",
      session_id: "s-m3",
      turn_id: 2,
      generation_id: 4,
      evidence_status: "sufficient",
      source_count: 1,
      sources: [
        {
          source_id: "S1",
          document_id: "doc-1",
          document_title: "SmileCare Pricing",
          page_start: 3,
          page_end: 3,
          section_title: "Dental Pricing",
          excerpt: "Root canal costs ₹4,500.",
          chunk_type: "table_row",
          verified: false,
        },
        { bad: true },
      ],
    }),
  );
  assert.equal(evt.type, "knowledge_sources");
  assert.equal(evt.generation_id, 4);
  assert.equal(evt.evidence_status, "sufficient");
  assert.equal(evt.sources.length, 1);
  assert.equal(evt.sources[0].document_title, "SmileCare Pricing");
  assert.equal(evt.sources[0].page_start, 3);
  assert.equal(evt.sources[0].verified, false);
});

// --- Milestone 4 TurnSense reversible playback tests ---

test("parseServerEvent validates Milestone 4 playback_pause and playback_resume events", () => {
  const pause = parseServerEvent(
    JSON.stringify({
      type: "playback_pause",
      session_id: "s-m4",
      turn_id: 1,
      generation_id: 2,
      candidate_id: 5,
      reason: "vad_speech_onset",
    }),
  );
  assert.equal(pause.type, "playback_pause");
  assert.equal(pause.generation_id, 2);
  assert.equal(pause.candidate_id, 5);

  const resume = parseServerEvent(
    JSON.stringify({
      type: "playback_resume",
      session_id: "s-m4",
      turn_id: 1,
      generation_id: 2,
      candidate_id: 5,
      reason: "backchannel",
    }),
  );
  assert.equal(resume.type, "playback_resume");
  assert.equal(resume.candidate_id, 5);
});

test("PCMPlaybackManager pauses and resumes from exact cursor without replay or loss", () => {
  const ctx = createFakeAudioContext();
  const acks = [];
  const states = [];
  const manager = new PCMPlaybackManager({
    onPlaybackStateChange: (p) => states.push(p),
    onGenerationPlaybackCompleted: (g) => acks.push(g),
  });
  manager.attachContext(ctx);
  manager.setSession("sess-m4");

  // 2400 samples = 100 ms ramp so every sample index is uniquely identifiable.
  const ramp = new Int16Array(2400);
  for (let i = 0; i < ramp.length; i++) ramp[i] = i + 1;

  assert.equal(manager.enqueue(ramp.buffer, "sess-m4", 1), true);
  const firstNode = ctx.createdNodes[0];

  // Advance clock 50 ms into the 100 ms chunk (1200 samples consumed).
  ctx.currentTime = firstNode.startedAt + 0.05;
  const paused = manager.pauseGeneration(1, 10);
  assert.equal(paused.applied, true);
  assert.equal(paused.stoppedNodes, 1);
  assert.equal(firstNode.stopped, true);
  assert.equal(manager.isPaused, true);
  assert.equal(paused.retainedSamples, 1200);

  // Incoming chunk + turn_completed while paused must buffer and defer ack.
  const tail = new Int16Array(1200);
  for (let i = 0; i < tail.length; i++) tail[i] = 3000 + i;
  assert.equal(manager.enqueue(tail.buffer, "sess-m4", 1), true);
  assert.equal(manager.retainedSamplesCount, 2400);
  manager.markGenerationEndReceived(1);
  assert.deepEqual(acks, []);

  // Mismatched candidate resume is rejected.
  assert.equal(manager.resumeGeneration(1, 999).applied, false);
  assert.equal(manager.isPaused, true);

  // Valid resume schedules exact unplayed samples only (starting at sample 1201).
  const resumed = manager.resumeGeneration(1, 10);
  assert.equal(resumed.applied, true);
  assert.equal(resumed.resumedSamples, 2400);
  assert.equal(resumed.scheduledNodes, 2);
  const [resumedFirst, resumedSecond] = ctx.createdNodes.slice(-2);
  const firstSampleVal = Math.round(resumedFirst.buffer.data[0] * 32767);
  assert.equal(firstSampleVal, 1201);

  // Ack fires exactly once only after both resumed nodes finish.
  resumedFirst.onended();
  assert.deepEqual(acks, []);
  resumedSecond.onended();
  assert.deepEqual(acks, [1]);
});

test("PCMPlaybackManager blocks old resume after confirmed interruption and clears on session change", () => {
  const ctx = createFakeAudioContext();
  const manager = new PCMPlaybackManager();
  manager.attachContext(ctx);
  manager.setSession("sess-race");

  const chunk = new Int16Array(2400).fill(4096);
  assert.equal(manager.enqueue(chunk.buffer, "sess-race", 1), true);
  assert.equal(manager.pauseGeneration(1, 1).applied, true);

  // Confirmed interruption clears paused buffer and cancels generation 1.
  manager.handleInterruption(1);
  assert.equal(manager.isPaused, false);
  assert.equal(manager.retainedSamplesCount, 0);

  // Late resume for cancelled generation 1 MUST be rejected.
  assert.equal(manager.resumeGeneration(1, 1).applied, false);
  assert.equal(manager.activeNodeCount, 0);

  // Repeated pause/resume on new generation works cleanly and clears on session switch.
  assert.equal(manager.enqueue(chunk.buffer, "sess-race", 2), true);
  assert.equal(manager.pauseGeneration(2, 2).applied, true);
  assert.equal(manager.resumeGeneration(2, 2).applied, true);
  assert.equal(manager.pauseGeneration(2, 3).applied, true);
  manager.setSession("sess-new");
  assert.equal(manager.isPaused, false);
  assert.equal(manager.retainedSamplesCount, 0);
  assert.equal(manager.activeNodeCount, 0);
});

// --- Milestone 5 business tool & booking confirmation event tests ---

test("parseServerEvent validates tool_started, tool_completed, tool_failed, confirmation_required, and confirmation_resolved", () => {
  assert.equal(
    parseServerEvent(JSON.stringify({ type: "tool_started", session_id: "s-m5" })),
    null,
  );

  const started = parseServerEvent(
    JSON.stringify({
      type: "tool_started",
      session_id: "s-m5",
      turn_id: 1,
      generation_id: 2,
      tool_call_id: "call_1",
      tool_display_name: "Check appointment availability",
      status: "running",
    }),
  );
  assert.equal(started.type, "tool_started");
  assert.equal(started.tool_call_id, "call_1");
  assert.equal(started.status, "running");

  const confirmReq = parseServerEvent(
    JSON.stringify({
      type: "confirmation_required",
      session_id: "s-m5",
      turn_id: 2,
      generation_id: 3,
      tool_call_id: "call_2",
      tool_display_name: "Prepare appointment booking",
      status: "confirmation_required",
      summary: "General consultation · Monday, 28 December at 2:00 PM",
      confirmation: {
        confirmation_id: "cfm_abc",
        service_name: "General consultation",
        provider_name: "Dr. Priya Nair",
        local_date: "Monday, 28 December",
        local_time: "2:00 PM",
        booking_reference: null,
      },
    }),
  );
  assert.equal(confirmReq.type, "confirmation_required");
  assert.equal(confirmReq.confirmation.confirmation_id, "cfm_abc");
  assert.equal(confirmReq.confirmation.service_name, "General consultation");

  const booked = parseServerEvent(
    JSON.stringify({
      type: "confirmation_resolved",
      session_id: "s-m5",
      turn_id: 3,
      generation_id: 4,
      tool_call_id: "cfm_abc",
      tool_display_name: "Confirm appointment booking",
      status: "booked",
      duration_ms: 142.5,
      summary: "Reference: AV-7K3M9P",
      booking_reference: "AV-7K3M9P",
      confirmation_state: "completed",
    }),
  );
  assert.equal(booked.type, "confirmation_resolved");
  assert.equal(booked.status, "booked");
  assert.equal(booked.booking_reference, "AV-7K3M9P");
  assert.equal(booked.confirmation_state, "completed");

  const declined = parseServerEvent(
    JSON.stringify({
      type: "confirmation_resolved",
      session_id: "s-m5",
      turn_id: 3,
      generation_id: 5,
      tool_call_id: "cfm_def",
      tool_display_name: "Confirm appointment booking",
      status: "declined",
      summary: "Booking cancelled",
      confirmation_state: "declined",
    }),
  );
  assert.equal(declined.status, "declined");
  assert.equal(declined.booking_reference, null);

  const failed = parseServerEvent(
    JSON.stringify({
      type: "tool_failed",
      session_id: "s-m5",
      turn_id: 4,
      generation_id: 6,
      tool_call_id: "call_err",
      tool_display_name: "Search properties",
      status: "failed",
      summary: "Lookup failed",
      duration_ms: 55.2,
    }),
  );
  assert.equal(failed.type, "tool_failed");
  assert.equal(failed.status, "failed");
});

test("applyToolExecutionEvent enforces session scope, generation scope, deduplication, and terminal immutability", () => {
  let state = {};
  const started = {
    type: "tool_started",
    session_id: "s-m5",
    generation_id: 2,
    tool_call_id: "call_1",
    tool_display_name: "Search properties",
    status: "running",
  };
  const completed = {
    ...started,
    type: "tool_completed",
    status: "found",
    summary: "2 matching properties",
    duration_ms: 91,
  };

  // Rejects wrong-session or missing-generation events
  state = applyToolExecutionEvent(state, { ...started, session_id: "other" }, "s-m5");
  assert.deepEqual(state, {});
  state = applyToolExecutionEvent(state, { ...started, generation_id: undefined }, "s-m5");
  assert.deepEqual(state, {});

  // Updates in place by tool_call_id within generation
  state = applyToolExecutionEvent(state, started, "s-m5");
  assert.equal(state[2].length, 1);
  assert.equal(state[2][0].status, "running");

  state = applyToolExecutionEvent(state, completed, "s-m5");
  assert.equal(state[2].length, 1);
  assert.equal(state[2][0].status, "found");

  // Terminal booked confirmation survives duplicate events & cannot regress
  const booked = {
    type: "confirmation_resolved",
    session_id: "s-m5",
    generation_id: 4,
    tool_call_id: "cfm_1",
    tool_display_name: "Confirm appointment booking",
    status: "booked",
    booking_reference: "AV-9X2K4P",
    confirmation_state: "completed",
  };
  state = applyToolExecutionEvent(state, booked, "s-m5");
  const afterDup = applyToolExecutionEvent(state, booked, "s-m5");
  assert.equal(afterDup, state);
  const afterRegress = applyToolExecutionEvent(
    state,
    { ...booked, type: "tool_started", status: "running" },
    "s-m5",
  );
  assert.equal(afterRegress[4][0].status, "booked");
  assert.equal(afterRegress[4][0].booking_reference, "AV-9X2K4P");

  // Committed booking card stays visible even when the assistant transcript is interrupted
  let transcripts = applyTranscriptEvent([], {
    type: "transcript",
    session_id: "s-m5",
    turn_id: 4,
    generation_id: 4,
    role: "assistant",
    text: "Your appointment is confirmed, reference ",
    is_final: false,
  });
  const transcripts_end = markTranscriptInterrupted(transcripts, "s-m5", 4);
  assert.equal(transcripts_end[0].isInterrupted, true);
  assert.equal(state[4][0].booking_reference, "AV-9X2K4P");
});

test("provider_status parsing and stale-generation filtering", async () => {
  const { parseServerEvent, applyProviderStatusEvent } = await import("./protocol.ts");

  const active = parseServerEvent(
    JSON.stringify({
      type: "provider_status",
      session_id: "s-1",
      turn_id: 2,
      generation_id: 3,
      provider: "gemini",
      model: "gemini-3.1-flash-lite",
      status: "fallback",
      fallback_active: true,
      reason: "provider_rate_limited",
    }),
  );
  assert.equal(active?.type, "provider_status");
  assert.equal(active?.model, "gemini-3.1-flash-lite");
  assert.equal(active?.fallback_active, true);

  // Reject wrong session
  assert.equal(applyProviderStatusEvent(null, active, "s-other"), null);

  // Accept current session
  let current = applyProviderStatusEvent(null, active, "s-1");
  assert.equal(current?.generation_id, 3);

  // Reject stale generation
  const stale = { ...active, generation_id: 2, model: "old-model" };
  current = applyProviderStatusEvent(current, stale, "s-1");
  assert.equal(current?.model, "gemini-3.1-flash-lite");

  // Accept newer unavailable status
  const unavailable = {
    ...active,
    generation_id: 4,
    provider: "none",
    model: "none",
    status: "unavailable",
    recoverable: true,
  };
  current = applyProviderStatusEvent(current, unavailable, "s-1");
  assert.equal(current?.status, "unavailable");
  assert.equal(current?.recoverable, true);
});

test("superseded unsent interim assistant message is removed and never stays live", async () => {
  const { applyTranscriptEvent, markTranscriptInterrupted } = await import("./protocol.ts");

  let entries = applyTranscriptEvent([], {
    type: "transcript",
    session_id: "7a0d469dd00a4e91a0191a0d1d92bcdc",
    turn_id: 16,
    generation_id: 23,
    role: "assistant",
    text: "Let me prepare that",
    is_final: false,
  });
  assert.equal(entries.length, 1);
  assert.equal(entries[0].isFinal, false);

  entries = markTranscriptInterrupted(
    entries,
    "7a0d469dd00a4e91a0191a0d1d92bcdc",
    23,
    "superseded",
  );
  assert.equal(entries.length, 0);

  // Subsequent substantive tool response (gen 24) remains finalized and visible.
  entries = applyTranscriptEvent(entries, {
    type: "transcript",
    session_id: "7a0d469dd00a4e91a0191a0d1d92bcdc",
    turn_id: 16,
    generation_id: 24,
    role: "assistant",
    text: "What is your friend's full name?",
    is_final: true,
  });
  assert.equal(entries.length, 1);
  assert.equal(entries[0].generationId, 24);
  assert.equal(entries[0].isFinal, true);
});

test("turn-scoped card correlation preserves knowledge, availability, and transaction cards across generation changes", async () => {
  const {
    applyKnowledgeSourcesByTurn,
    applyToolExecutionByTurn,
    applyTranscriptEvent,
    selectTurnCardOwners,
    parseServerEvent,
  } = await import("./protocol.ts");

  const sessionId = "f5afb9673e6d43bcae7d325e05fe2109";

  // Turn 5: retrieval gen 8, ack gen 9, answer gen 10 -> card stays on turn 5 answer
  const kEvent = parseServerEvent(
    JSON.stringify({
      type: "knowledge_sources",
      session_id: sessionId,
      turn_id: 5,
      generation_id: 8,
      source_generation_id: 8,
      evidence_status: "sufficient",
      source_count: 1,
      sources: [
        {
          source_id: "S1",
          document_id: "doc-1",
          document_title: "Clinic Guide",
          page_start: 1,
          page_end: 1,
          section_title: "Hours",
          excerpt: "Open 9 AM to 7 PM",
          chunk_type: "text",
        },
      ],
    }),
  );
  assert.equal(kEvent?.source_generation_id, 8);
  const kByTurn = applyKnowledgeSourcesByTurn({}, kEvent, sessionId);
  assert.equal(kByTurn[5]?.sources.length, 1);
  // Ignores events from another session
  assert.equal(applyKnowledgeSourcesByTurn(kByTurn, kEvent, "other-session"), kByTurn);

  // Turn 7: availability gen 14, answer gen 15 -> slot card stays on turn 7 answer
  const availEvent = {
    type: "tool_completed",
    session_id: sessionId,
    turn_id: 7,
    generation_id: 14,
    source_generation_id: 14,
    tool_call_id: "tc-avail",
    tool_name: "check_appointment_availability",
    tool_display_name: "Check appointment availability",
    status: "available",
    slots: [
      {
        slot_id: "slot-1",
        date: "2026-12-31",
        start_time: "10:00",
        doctor: "Dr. Priya",
        service: "General consultation",
      },
    ],
  };
  let tByTurn = applyToolExecutionByTurn({}, availEvent, sessionId);
  assert.equal(tByTurn[7]?.length, 1);
  // Deduplicates by tool_call_id
  tByTurn = applyToolExecutionByTurn(tByTurn, availEvent, sessionId);
  assert.equal(tByTurn[7]?.length, 1);

  // selectTurnCardOwners picks exactly one assistant bubble per turn (the latest/answer)
  let entries = [];
  entries = applyTranscriptEvent(entries, {
    type: "transcript",
    session_id: sessionId,
    turn_id: 5,
    generation_id: 9,
    role: "assistant",
    text: "Let me check that for you.",
    is_final: true,
  });
  entries = applyTranscriptEvent(entries, {
    type: "transcript",
    session_id: sessionId,
    turn_id: 5,
    generation_id: 10,
    role: "assistant",
    text: "We are open Monday to Saturday, 9 AM to 7 PM.",
    is_final: true,
  });
  const owners = selectTurnCardOwners(entries);
  assert.equal(owners.size, 1);
  assert.equal(owners.has(`${sessionId}:5:gen:10:assistant`), true);
  assert.equal(owners.has(`${sessionId}:5:gen:9:assistant`), false);
});
