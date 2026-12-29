"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { AUDIO_IN_SAMPLE_RATE } from "@/lib/voice/protocol";

interface EvalPrompt {
  id: string;
  index: number;
  category: string;
  reference: string;
}

const QUICK_20_PROMPTS: EvalPrompt[] = [
  { id: "q_01", index: 1, category: "greeting_agent_name", reference: "Hello Sarah, how are you doing today?" },
  { id: "q_02", index: 2, category: "indian_personal_names", reference: "My name is Tufail Ahmed." },
  { id: "q_03", index: 3, category: "indian_personal_names", reference: "You can call me Tufail." },
  { id: "q_04", index: 4, category: "third_party_patient_names", reference: "My friend Ashish is experiencing tooth pain." },
  { id: "q_05", index: 5, category: "dental_terminology", reference: "Ashish has a cavity in his tooth." },
  { id: "q_06", index: 6, category: "third_party_patient_names", reference: "Book the appointment for Ashish, not for me." },
  { id: "q_07", index: 7, category: "spelled_names", reference: "My name is spelled T U F A I L." },
  { id: "q_08", index: 8, category: "spelled_names", reference: "His name is spelled A S H I S H." },
  { id: "q_09", index: 9, category: "indian_cities_and_localities", reference: "I live in Guwahati, Assam." },
  { id: "q_10", index: 10, category: "dental_terminology", reference: "How much does a root canal treatment cost?" },
  { id: "q_11", index: 11, category: "dental_terminology", reference: "Does that include the dental crown?" },
  { id: "q_12", index: 12, category: "dates_and_times", reference: "Do you have any appointments tomorrow?" },
  { id: "q_13", index: 13, category: "dates_and_times", reference: "I would prefer the four thirty appointment." },
  { id: "q_14", index: 14, category: "corrections", reference: "Actually, make that two fifteen in the afternoon." },
  { id: "q_15", index: 15, category: "short_confirmations", reference: "Yes, go ahead." },
  { id: "q_16", index: 16, category: "corrections", reference: "Yes, but change the patient's name." },
  { id: "q_17", index: 17, category: "negations", reference: "No, I don't want to confirm the booking." },
  { id: "q_18", index: 18, category: "real_estate_terminology", reference: "Show me a two BHK apartment in Guwahati." },
  { id: "q_19", index: 19, category: "currency_and_lakh", reference: "My budget is seventy-five lakh rupees." },
  { id: "q_20", index: 20, category: "call_termination", reference: "Please end this conversation." },
];

interface AudioStats {
  sampleRate: number;
  channels: number;
  sampleCount: number;
  durationSeconds: number;
  rms: number;
  rmsDbfs: number | null;
  peak: number;
  peakDbfs: number | null;
  clippedSamples: number;
  clippedRatio: number;
}

interface RecordingEntry {
  id: string;
  filename: string;
  reference: string;
  category: string;
  blob: Blob;
  url: string;
  stats: AudioStats;
  recordedAt: string;
  inputSampleRate: number | null;
  trackSettings: MediaTrackSettings;
}

interface LiveStats {
  rms: number;
  peak: number;
  clippedSamples: number;
  inputSampleRate: number | null;
}

const CLIP_INT16_THRESHOLD = 32735; // ~0.999 full scale

function toDbfs(level: number): number | null {
  if (level <= 0) return null;
  return Number((20 * Math.log10(level)).toFixed(1));
}

function computePcmStats(samples: Int16Array): AudioStats {
  const n = samples.length;
  if (n === 0) {
    return {
      sampleRate: AUDIO_IN_SAMPLE_RATE,
      channels: 1,
      sampleCount: 0,
      durationSeconds: 0,
      rms: 0,
      rmsDbfs: null,
      peak: 0,
      peakDbfs: null,
      clippedSamples: 0,
      clippedRatio: 0,
    };
  }
  let sumSq = 0;
  let peakAbs = 0;
  let clipped = 0;
  for (let i = 0; i < n; i++) {
    const s = samples[i];
    const abs = s < 0 ? -s : s;
    const norm = abs / 32768;
    sumSq += norm * norm;
    if (abs > peakAbs) peakAbs = abs;
    if (abs >= CLIP_INT16_THRESHOLD) clipped++;
  }
  const rms = Math.sqrt(sumSq / n);
  const peak = Math.min(1, peakAbs / 32768);
  return {
    sampleRate: AUDIO_IN_SAMPLE_RATE,
    channels: 1,
    sampleCount: n,
    durationSeconds: Number((n / AUDIO_IN_SAMPLE_RATE).toFixed(3)),
    rms: Number(rms.toFixed(4)),
    rmsDbfs: toDbfs(rms),
    peak: Number(peak.toFixed(4)),
    peakDbfs: toDbfs(peak),
    clippedSamples: clipped,
    clippedRatio: Number((clipped / n).toFixed(5)),
  };
}

function encodeWavPcm16Mono(samples: Int16Array, sampleRate: number): Blob {
  const dataBytes = samples.byteLength;
  const buffer = new ArrayBuffer(44 + dataBytes);
  const view = new DataView(buffer);

  const writeStr = (offset: number, str: string) => {
    for (let i = 0; i < str.length; i++) {
      view.setUint8(offset + i, str.charCodeAt(i));
    }
  };

  writeStr(0, "RIFF");
  view.setUint32(4, 36 + dataBytes, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true); // PCM chunk size
  view.setUint16(20, 1, true); // linear PCM format
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true); // byte rate
  view.setUint16(32, 2, true); // block align
  view.setUint16(34, 16, true); // bits per sample
  writeStr(36, "data");
  view.setUint32(40, dataBytes, true);

  const pcmBytes = new Uint8Array(samples.buffer, samples.byteOffset, samples.byteLength);
  new Uint8Array(buffer, 44).set(pcmBytes);
  return new Blob([buffer], { type: "audio/wav" });
}

function concatInt16Chunks(chunks: Int16Array[]): Int16Array {
  let total = 0;
  for (const c of chunks) total += c.length;
  const merged = new Int16Array(total);
  let offset = 0;
  for (const c of chunks) {
    merged.set(c, offset);
    offset += c.length;
  }
  return merged;
}

function triggerDownload(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export default function MicEvalRecorder() {
  const [currentIndex, setCurrentIndex] = useState(0);
  const [isRecording, setIsRecording] = useState(false);
  const [elapsedSec, setElapsedSec] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [recordings, setRecordings] = useState<Record<string, RecordingEntry>>({});
  const [liveStats, setLiveStats] = useState<LiveStats | null>(null);
  const [exportStatus, setExportStatus] = useState<string | null>(null);

  const chunksRef = useRef<Int16Array[]>([]);
  const streamRef = useRef<MediaStream | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const sourceRef = useRef<MediaStreamAudioSourceNode | null>(null);
  const workletRef = useRef<AudioWorkletNode | null>(null);
  const sinkRef = useRef<GainNode | null>(null);
  const inputRateRef = useRef<number | null>(null);
  const trackSettingsRef = useRef<MediaTrackSettings>({});
  const timerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const recordingsRef = useRef<Record<string, RecordingEntry>>({});

  useEffect(() => {
    recordingsRef.current = recordings;
  }, [recordings]);

  const cleanupAudio = useCallback(() => {
    if (timerRef.current !== null) {
      clearInterval(timerRef.current);
      timerRef.current = null;
    }
    const worklet = workletRef.current;
    workletRef.current = null;
    if (worklet) {
      worklet.port.onmessage = null;
      try {
        worklet.disconnect();
      } catch {
        // Ignore already disconnected node.
      }
    }
    const source = sourceRef.current;
    sourceRef.current = null;
    if (source) {
      try {
        source.disconnect();
      } catch {
        // Ignore already disconnected node.
      }
    }
    const sink = sinkRef.current;
    sinkRef.current = null;
    if (sink) {
      try {
        sink.disconnect();
      } catch {
        // Ignore already disconnected node.
      }
    }
    const stream = streamRef.current;
    streamRef.current = null;
    if (stream) {
      stream.getTracks().forEach((t) => {
        try {
          t.stop();
        } catch {
          // Ignore already stopped track.
        }
      });
    }
    const ctx = audioCtxRef.current;
    audioCtxRef.current = null;
    if (ctx) {
      ctx.close().catch(() => {});
    }
  }, []);

  useEffect(() => {
    return () => {
      cleanupAudio();
      Object.values(recordingsRef.current).forEach((entry) => URL.revokeObjectURL(entry.url));
    };
  }, [cleanupAudio]);

  const prompt = QUICK_20_PROMPTS[currentIndex];
  const currentRecording = recordings[prompt.id] ?? null;
  const recordedCount = Object.keys(recordings).length;

  const startRecording = useCallback(async () => {
    setError(null);
    setExportStatus(null);
    setLiveStats(null);
    setElapsedSec(0);
    chunksRef.current = [];
    inputRateRef.current = null;
    trackSettingsRef.current = {};

    if (!navigator.mediaDevices?.getUserMedia) {
      setError("Microphone API is unavailable in this browser.");
      return;
    }

    let stream: MediaStream;
    try {
      // Exact same getUserMedia constraints used by useVoiceSession.ts.
      stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
        video: false,
      });
    } catch (err) {
      setError(
        err instanceof Error ? `Microphone access failed: ${err.message}` : "Microphone permission denied.",
      );
      return;
    }

    streamRef.current = stream;
    const track = stream.getAudioTracks()[0];
    trackSettingsRef.current = track?.getSettings?.() ?? {};

    let audioCtx: AudioContext;
    try {
      // Exact same AudioContext + AudioWorklet pipeline used in production voice sessions.
      audioCtx = new AudioContext({ latencyHint: "interactive" });
      if (audioCtx.state === "suspended") {
        await audioCtx.resume();
      }
      await audioCtx.audioWorklet.addModule("/audio/capture-worklet.js");
    } catch (err) {
      cleanupAudio();
      setError(
        err instanceof Error
          ? `AudioWorklet initialization failed: ${err.message}`
          : "AudioWorklet could not be loaded.",
      );
      return;
    }

    audioCtxRef.current = audioCtx;
    inputRateRef.current = audioCtx.sampleRate;

    const source = audioCtx.createMediaStreamSource(stream);
    const workletNode = new AudioWorkletNode(audioCtx, "aerovoice-capture-processor", {
      numberOfInputs: 1,
      numberOfOutputs: 1,
      outputChannelCount: [1],
    });
    const sinkGain = audioCtx.createGain();
    sinkGain.gain.value = 0;

    sourceRef.current = source;
    workletRef.current = workletNode;
    sinkRef.current = sinkGain;

    workletNode.port.onmessage = (event: MessageEvent) => {
      const data = event.data;
      if (data instanceof ArrayBuffer) {
        chunksRef.current.push(new Int16Array(data.slice(0)));
        return;
      }
      if (data && typeof data === "object") {
        if (data.type === "ready" && typeof data.inputSampleRate === "number") {
          inputRateRef.current = data.inputSampleRate;
        } else if (data.type === "stats") {
          setLiveStats({
            rms: Number(data.rmsLevel ?? 0),
            peak: Number(data.peakLevel ?? 0),
            clippedSamples: Number(data.clippedSamples ?? 0),
            inputSampleRate: typeof data.inputSampleRate === "number" ? data.inputSampleRate : null,
          });
        }
      }
    };

    source.connect(workletNode);
    workletNode.connect(sinkGain);
    sinkGain.connect(audioCtx.destination);

    setIsRecording(true);
    const startedAt = Date.now();
    timerRef.current = setInterval(() => {
      setElapsedSec((Date.now() - startedAt) / 1000);
    }, 100);
  }, [cleanupAudio]);

  const stopRecording = useCallback(() => {
    const activePrompt = QUICK_20_PROMPTS[currentIndex];
    cleanupAudio();
    setIsRecording(false);

    const merged = concatInt16Chunks(chunksRef.current);
    chunksRef.current = [];

    if (merged.length === 0) {
      setError("No audio samples were captured. Please try recording again.");
      return;
    }

    const stats = computePcmStats(merged);
    const blob = encodeWavPcm16Mono(merged, AUDIO_IN_SAMPLE_RATE);
    const url = URL.createObjectURL(blob);
    const filename = `${String(activePrompt.index).padStart(2, "0")}_${activePrompt.id}.wav`;

    setRecordings((prev) => {
      const old = prev[activePrompt.id];
      if (old) URL.revokeObjectURL(old.url);
      return {
        ...prev,
        [activePrompt.id]: {
          id: activePrompt.id,
          filename,
          reference: activePrompt.reference,
          category: activePrompt.category,
          blob,
          url,
          stats,
          recordedAt: new Date().toISOString(),
          inputSampleRate: inputRateRef.current,
          trackSettings: trackSettingsRef.current,
        },
      };
    });
  }, [cleanupAudio, currentIndex]);

  const handleDownloadWav = useCallback((entry: RecordingEntry) => {
    triggerDownload(entry.blob, entry.filename);
    setExportStatus(`Downloaded ${entry.filename}`);
  }, []);

  const handleDownloadAllWavs = useCallback(async () => {
    const entries = QUICK_20_PROMPTS.map((p) => recordings[p.id]).filter(
      (e): e is RecordingEntry => Boolean(e),
    );
    if (entries.length === 0) {
      setExportStatus("No recordings to export yet.");
      return;
    }
    setExportStatus(`Exporting ${entries.length} WAV file(s)...`);
    for (const entry of entries) {
      triggerDownload(entry.blob, entry.filename);
      await new Promise((r) => setTimeout(r, 250));
    }
    setExportStatus(`Exported ${entries.length} WAV file(s). Move them into backend/.artifacts/mic_eval/wav/.`);
  }, [recordings]);

  const handleDownloadManifest = useCallback(() => {
    const manifest = {
      schema_version: "1.0",
      source: "dev_mic_eval_worklet",
      pipeline: "capture-worklet.js (aerovoice-capture-processor, 31-tap Hamming sinc -> 16 kHz mono PCM16 LE)",
      audio_format: {
        sample_rate: AUDIO_IN_SAMPLE_RATE,
        channels: 1,
        sample_width_bytes: 2,
        encoding: "linear16_le",
      },
      exported_at: new Date().toISOString(),
      recorded_count: Object.keys(recordings).length,
      total_prompts: QUICK_20_PROMPTS.length,
      entries: QUICK_20_PROMPTS.map((p) => {
        const rec = recordings[p.id];
        return {
          id: p.id,
          index: p.index,
          category: p.category,
          reference: p.reference,
          recorded: Boolean(rec),
          filename: rec?.filename ?? null,
          recorded_at: rec?.recordedAt ?? null,
          input_sample_rate: rec?.inputSampleRate ?? null,
          track_settings: rec?.trackSettings ?? null,
          stats: rec?.stats ?? null,
        };
      }),
    };
    const blob = new Blob([JSON.stringify(manifest, null, 2)], { type: "application/json" });
    triggerDownload(blob, "recording_manifest.json");
    setExportStatus("Downloaded recording_manifest.json. Save it to backend/.artifacts/mic_eval/recording_manifest.json.");
  }, [recordings]);

  return (
    <main className="mx-auto max-w-3xl px-6 py-10 text-zinc-100">
      <div className="mb-6 flex items-start justify-between gap-4 border-b border-zinc-800 pb-4">
        <div>
          <span className="inline-block rounded bg-amber-500/20 px-2 py-0.5 text-xs font-medium text-amber-300">
            DEV ONLY · LOCAL OFFLINE UTILITY
          </span>
          <h1 className="mt-2 text-2xl font-semibold tracking-tight">
            Human Microphone Benchmark Recorder
          </h1>
          <p className="mt-1 text-sm text-zinc-400">
            Uses the exact production <code className="text-zinc-200">/audio/capture-worklet.js</code> pipeline
            (16 kHz mono PCM16 LE). Zero uploads, zero API calls, zero Supabase access.
          </p>
        </div>
        <div className="shrink-0 text-right text-sm text-zinc-400">
          <div className="font-mono text-lg text-zinc-100">
            {recordedCount} / {QUICK_20_PROMPTS.length}
          </div>
          <div>recorded</div>
        </div>
      </div>

      {/* Prompt Card */}
      <section className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-6">
        <div className="mb-3 flex items-center justify-between text-xs text-zinc-400">
          <span>
            Sentence {prompt.index} of {QUICK_20_PROMPTS.length} ·{" "}
            <code className="text-zinc-300">{prompt.id}</code> · {prompt.category}
          </span>
          {currentRecording ? (
            <span className="rounded bg-emerald-500/20 px-2 py-0.5 font-medium text-emerald-300">
              Recorded ({currentRecording.stats.durationSeconds.toFixed(2)}s)
            </span>
          ) : (
            <span className="rounded bg-zinc-800 px-2 py-0.5 text-zinc-400">Not recorded</span>
          )}
        </div>

        <p className="min-h-[4rem] text-2xl font-medium leading-snug text-white">
          &ldquo;{prompt.reference}&rdquo;
        </p>

        {/* Controls */}
        <div className="mt-6 flex flex-wrap items-center gap-3">
          {!isRecording ? (
            <button
              type="button"
              onClick={startRecording}
              className="rounded-lg bg-rose-600 px-5 py-2.5 text-sm font-semibold text-white transition hover:bg-rose-500"
            >
              {currentRecording ? "Re-record Utterance" : "Start Recording"}
            </button>
          ) : (
            <button
              type="button"
              onClick={stopRecording}
              className="rounded-lg bg-zinc-100 px-5 py-2.5 text-sm font-semibold text-zinc-950 transition hover:bg-white"
            >
              Stop Recording
            </button>
          )}

          {isRecording && (
            <span
              role="status"
              className="inline-flex items-center gap-2 rounded-full bg-rose-500/20 px-3 py-1 text-xs font-semibold text-rose-300"
            >
              <span className="h-2.5 w-2.5 animate-pulse rounded-full bg-rose-500" />
              Recording · {elapsedSec.toFixed(1)}s
            </span>
          )}

          <div className="ml-auto flex gap-2">
            <button
              type="button"
              disabled={isRecording || currentIndex === 0}
              onClick={() => setCurrentIndex((i) => Math.max(0, i - 1))}
              className="rounded-lg border border-zinc-700 px-3 py-2 text-sm text-zinc-200 disabled:opacity-40"
            >
              ← Prev
            </button>
            <button
              type="button"
              disabled={isRecording || currentIndex === QUICK_20_PROMPTS.length - 1}
              onClick={() => setCurrentIndex((i) => Math.min(QUICK_20_PROMPTS.length - 1, i + 1))}
              className="rounded-lg border border-zinc-700 px-3 py-2 text-sm text-zinc-200 disabled:opacity-40"
            >
              Next →
            </button>
          </div>
        </div>

        {error && (
          <p className="mt-4 rounded-lg border border-rose-500/40 bg-rose-500/10 p-3 text-sm text-rose-200">
            {error}
          </p>
        )}

        {/* Live capture stats */}
        {isRecording && liveStats && (
          <div className="mt-4 grid grid-cols-3 gap-3 rounded-lg border border-zinc-800 bg-zinc-950/60 p-3 text-xs">
            <div>
              <div className="text-zinc-400">Live RMS</div>
              <div className="font-mono text-zinc-100">
                {liveStats.rms.toFixed(4)} ({toDbfs(liveStats.rms) ?? "-∞"} dBFS)
              </div>
            </div>
            <div>
              <div className="text-zinc-400">Live Peak</div>
              <div className="font-mono text-zinc-100">
                {liveStats.peak.toFixed(4)} ({toDbfs(liveStats.peak) ?? "-∞"} dBFS)
              </div>
            </div>
            <div>
              <div className="text-zinc-400">Clipped / Input Rate</div>
              <div className="font-mono text-zinc-100">
                {liveStats.clippedSamples} · {liveStats.inputSampleRate ?? "?"} Hz → 16 kHz
              </div>
            </div>
          </div>
        )}

        {/* Local Replay & Recorded Stats */}
        {currentRecording && !isRecording && (
          <div className="mt-5 rounded-lg border border-zinc-800 bg-zinc-950/70 p-4">
            <div className="mb-2 flex items-center justify-between text-xs text-zinc-400">
              <span>Local Replay · {currentRecording.filename} (16 kHz mono PCM16 WAV)</span>
              <button
                type="button"
                onClick={() => handleDownloadWav(currentRecording)}
                className="font-medium text-sky-400 hover:text-sky-300"
              >
                Download WAV
              </button>
            </div>
            <audio controls src={currentRecording.url} className="w-full" />
            <div className="mt-3 grid grid-cols-2 gap-3 text-xs sm:grid-cols-4">
              <div>
                <div className="text-zinc-400">Duration</div>
                <div className="font-mono text-zinc-100">
                  {currentRecording.stats.durationSeconds.toFixed(2)} s
                </div>
              </div>
              <div>
                <div className="text-zinc-400">RMS Level</div>
                <div className="font-mono text-zinc-100">
                  {currentRecording.stats.rms.toFixed(4)} ({currentRecording.stats.rmsDbfs ?? "-∞"} dBFS)
                </div>
              </div>
              <div>
                <div className="text-zinc-400">Peak Level</div>
                <div className="font-mono text-zinc-100">
                  {currentRecording.stats.peak.toFixed(4)} ({currentRecording.stats.peakDbfs ?? "-∞"} dBFS)
                </div>
              </div>
              <div>
                <div className="text-zinc-400">Clipping</div>
                <div
                  className={`font-mono ${
                    currentRecording.stats.clippedSamples > 0 ? "text-amber-300" : "text-emerald-300"
                  }`}
                >
                  {currentRecording.stats.clippedSamples} (
                  {(currentRecording.stats.clippedRatio * 100).toFixed(2)}%)
                </div>
              </div>
            </div>
          </div>
        )}
      </section>

      {/* Export Bar */}
      <section className="mt-6 flex flex-wrap items-center gap-3 rounded-xl border border-zinc-800 bg-zinc-900/50 p-4">
        <button
          type="button"
          disabled={recordedCount === 0 || isRecording}
          onClick={handleDownloadAllWavs}
          className="rounded-lg bg-sky-600 px-4 py-2 text-sm font-medium text-white hover:bg-sky-500 disabled:opacity-40"
        >
          Export All WAVs ({recordedCount})
        </button>
        <button
          type="button"
          disabled={isRecording}
          onClick={handleDownloadManifest}
          className="rounded-lg border border-zinc-700 px-4 py-2 text-sm font-medium text-zinc-200 hover:bg-zinc-800 disabled:opacity-40"
        >
          Export Manifest JSON
        </button>
        {exportStatus && <span className="text-xs text-zinc-300">{exportStatus}</span>}
      </section>

      {/* Compact Jump Grid */}
      <section className="mt-6">
        <h2 className="mb-2 text-xs font-semibold uppercase tracking-wide text-zinc-400">
          All 20 Sentences
        </h2>
        <div className="grid grid-cols-5 gap-2 sm:grid-cols-10">
          {QUICK_20_PROMPTS.map((item, idx) => {
            const done = Boolean(recordings[item.id]);
            const active = idx === currentIndex;
            return (
              <button
                key={item.id}
                type="button"
                disabled={isRecording}
                onClick={() => setCurrentIndex(idx)}
                className={`rounded border px-2 py-1.5 font-mono text-xs transition ${
                  active
                    ? "border-sky-400 bg-sky-500/20 text-white"
                    : done
                      ? "border-emerald-600/60 bg-emerald-500/15 text-emerald-300"
                      : "border-zinc-800 bg-zinc-900 text-zinc-400 hover:border-zinc-600"
                }`}
              >
                {String(item.index).padStart(2, "0")}
              </button>
            );
          })}
        </div>
      </section>
    </main>
  );
}
