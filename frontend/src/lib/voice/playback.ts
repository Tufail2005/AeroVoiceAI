import {
  AUDIO_HEADER_BYTES,
  AUDIO_OUT_SAMPLE_RATE,
  devLog,
} from "./protocol";

// Short initial jitter cushion for smooth burst starts without noticeable latency.
const INITIAL_JITTER_BUFFER_SECONDS = 0.04;
// Upper bounds to prevent runaway RAM or stale queued audio.
const MAX_QUEUED_AUDIO_SECONDS = 30;
const MAX_RETAINED_PAUSE_SECONDS = 30;
const MAX_SCHEDULED_NODES = 250;
const MAX_CANCELLED_GENERATIONS = 100;

interface ScheduledChunkRecord {
  generationId: number | undefined;
  pcm: Float32Array;
  startAt: number;
  duration: number;
  node: PlaybackAudioNode;
}

interface PausedChunkSlice {
  generationId: number;
  pcm: Float32Array;
}

/**
 * Parse and validate a server-to-client framed binary audio message:
 * [uint32 BE generation_id][24 kHz mono PCM16 LE payload].
 */
export function decodeFramedPCM(
  buffer: ArrayBuffer,
): { generationId: number; pcm: ArrayBuffer } | null {
  if (buffer.byteLength < AUDIO_HEADER_BYTES) {
    return null;
  }
  const view = new DataView(buffer);
  const generationId = view.getUint32(0, false);
  if (generationId <= 0) {
    return null;
  }
  const pcmBytes = buffer.byteLength - AUDIO_HEADER_BYTES;
  if (pcmBytes <= 0 || pcmBytes % 2 !== 0) {
    return null;
  }
  return {
    generationId,
    pcm: buffer.slice(AUDIO_HEADER_BYTES),
  };
}

/**
 * Decode raw signed 16-bit little-endian mono PCM bytes into Float32 [-1, 1].
 * Uses DataView so decoding is endianness-safe across platforms.
 */
export function decodePCM16LEToFloat32(buffer: ArrayBuffer): Float32Array {
  const usableBytes = buffer.byteLength - (buffer.byteLength % 2);
  const sampleCount = usableBytes / 2;
  const output = new Float32Array(sampleCount);
  const view = new DataView(buffer, 0, usableBytes);

  for (let i = 0; i < sampleCount; i++) {
    const sample = view.getInt16(i * 2, true);
    output[i] = sample < 0 ? sample / 0x8000 : sample / 0x7fff;
  }
  return output;
}

export interface PlaybackCallbacks {
  onPlaybackStateChange?: (isPlaying: boolean) => void;
  onFirstAudioScheduled?: (estimatedStartOffsetMs: number) => void;
  onGenerationPlaybackCompleted?: (generationId: number) => void;
  onUnderrun?: (lateByMs: number) => void;
  onQueueLimitExceeded?: (queuedSeconds: number) => void;
}

/**
 * Minimal AudioContext interface so playback scheduling and cleanup can be unit
 * tested without a browser DOM.
 */
export interface PlaybackAudioNode {
  buffer: { duration: number } | null;
  onended: (() => void) | null;
  connect(destination: unknown): void;
  disconnect(): void;
  start(when?: number): void;
  stop(when?: number): void;
}

export interface PlaybackAudioContext {
  readonly currentTime: number;
  readonly state: string;
  readonly destination: unknown;
  createBuffer(
    numberOfChannels: number,
    length: number,
    sampleRate: number,
  ): {
    readonly duration: number;
    copyToChannel(source: Float32Array, channelNumber: number): void;
  };
  createBufferSource(): PlaybackAudioNode;
}

/**
 * Manages continuous Web Audio API playback for 24 kHz mono PCM16 LE chunks.
 * Supports session isolation and immediate `clearPlayback()` for future barge-in.
 */
export class PCMPlaybackManager {
  private audioCtx: PlaybackAudioContext | null = null;
  private activeSessionId: string | null = null;
  private readonly scheduledNodes = new Set<PlaybackAudioNode>();
  private readonly nodeGenerations = new Map<PlaybackAudioNode, number>();
  private readonly activeChunks = new Map<PlaybackAudioNode, ScheduledChunkRecord>();
  private readonly pausedChunks: PausedChunkSlice[] = [];
  private pausedGenerationId: number | null = null;
  private pausedCandidateId: number | null = null;
  private pausedAt: number | null = null;
  private readonly cancelledGenerationIds = new Set<number>();
  private readonly endBoundaryGenerationIds = new Set<number>();
  private readonly acknowledgedGenerationIds = new Set<number>();
  private readonly receivedAudioGenerationIds = new Set<number>();
  private minValidGenerationId = 0;
  private staleFramesRejectedCount = 0;
  private nextStartTime = 0;
  private isPlaying = false;
  private firstChunkScheduledForSession = false;
  private underrunCount = 0;
  private readonly callbacks: PlaybackCallbacks;
  private readonly sourceSampleRate: number;

  constructor(
    callbacks: PlaybackCallbacks = {},
    sourceSampleRate: number = AUDIO_OUT_SAMPLE_RATE,
  ) {
    this.callbacks = callbacks;
    this.sourceSampleRate = sourceSampleRate;
  }

  attachContext(audioCtx: PlaybackAudioContext | null): void {
    this.audioCtx = audioCtx;
    this.nextStartTime = audioCtx ? audioCtx.currentTime : 0;
  }

  setSession(sessionId: string | null): void {
    if (this.activeSessionId !== sessionId) {
      this.clearPlayback();
      this.activeSessionId = sessionId;
      this.firstChunkScheduledForSession = false;
      this.underrunCount = 0;
      this.minValidGenerationId = 0;
      this.staleFramesRejectedCount = 0;
      this.cancelledGenerationIds.clear();
      this.endBoundaryGenerationIds.clear();
      this.acknowledgedGenerationIds.clear();
      this.receivedAudioGenerationIds.clear();
    }
  }

  private hasActiveNodesForGeneration(generationId: number): boolean {
    for (const nodeGen of this.nodeGenerations.values()) {
      if (nodeGen === generationId) return true;
    }
    if (this.pausedGenerationId === generationId && this.pausedChunks.length > 0) {
      return true;
    }
    return false;
  }

  get isPaused(): boolean {
    return this.pausedGenerationId !== null;
  }

  get currentPausedGenerationId(): number | null {
    return this.pausedGenerationId;
  }

  get currentPausedCandidateId(): number | null {
    return this.pausedCandidateId;
  }

  get retainedSamplesCount(): number {
    let total = 0;
    for (const slice of this.pausedChunks) {
      total += slice.pcm.length;
    }
    return total;
  }

  get pausedDurationSeconds(): number {
    if (this.pausedAt === null || !this.audioCtx) return 0;
    return Math.max(0, this.audioCtx.currentTime - this.pausedAt);
  }

  /**
   * Temporarily pause active playback for ``generationId`` without suspending
   * the shared microphone AudioContext. Captures exact unplayed PCM samples so
   * ``resumeGeneration()`` continues cleanly with zero replay and zero loss.
   */
  pauseGeneration(
    generationId: number,
    candidateId?: number,
  ): { applied: boolean; retainedSamples: number; stoppedNodes: number } {
    if (!Number.isInteger(generationId) || generationId <= 0) {
      return { applied: false, retainedSamples: 0, stoppedNodes: 0 };
    }
    if (this.isGenerationRejected(generationId)) {
      return { applied: false, retainedSamples: 0, stoppedNodes: 0 };
    }
    if (
      this.pausedGenerationId === generationId &&
      (candidateId === undefined || this.pausedCandidateId === candidateId)
    ) {
      return {
        applied: true,
        retainedSamples: this.retainedSamplesCount,
        stoppedNodes: 0,
      };
    }

    const audioCtx = this.audioCtx;
    const now = audioCtx ? audioCtx.currentTime : 0;

    // Collect unplayed PCM slices ordered by scheduled start time.
    const sorted = Array.from(this.activeChunks.values())
      .filter((rec) => rec.generationId === generationId)
      .sort((a, b) => a.startAt - b.startAt);

    let maxSamples = MAX_RETAINED_PAUSE_SECONDS * this.sourceSampleRate;
    const retained: PausedChunkSlice[] = [];
    for (const rec of sorted) {
      let offsetSamples = 0;
      if (now > rec.startAt) {
        offsetSamples = Math.floor((now - rec.startAt) * this.sourceSampleRate);
      }
      if (offsetSamples >= rec.pcm.length) {
        continue;
      }
      const unplayed = rec.pcm.subarray(offsetSamples);
      if (unplayed.length === 0) continue;
      if (maxSamples <= 0) break;
      const slice =
        unplayed.length <= maxSamples
          ? unplayed.slice()
          : unplayed.slice(0, maxSamples);
      retained.push({ generationId, pcm: slice });
      maxSamples -= slice.length;
    }

    // Stop & disconnect active nodes for this generation without firing onended acks.
    let stoppedNodes = 0;
    for (const rec of sorted) {
      this.scheduledNodes.delete(rec.node);
      this.nodeGenerations.delete(rec.node);
      this.activeChunks.delete(rec.node);
      rec.node.onended = null;
      try {
        rec.node.stop();
      } catch {
        // Ignore already-stopped nodes.
      }
      try {
        rec.node.disconnect();
      } catch {
        // Ignore already-disconnected nodes.
      }
      stoppedNodes++;
    }

    this.pausedChunks.length = 0;
    this.pausedChunks.push(...retained);
    this.pausedGenerationId = generationId;
    this.pausedCandidateId = candidateId ?? null;
    this.pausedAt = now;
    this.nextStartTime = now;

    if (this.isPlaying) {
      this.isPlaying = false;
      this.callbacks.onPlaybackStateChange?.(false);
    }

    return {
      applied: true,
      retainedSamples: this.retainedSamplesCount,
      stoppedNodes,
    };
  }

  /**
   * Resume a previously paused generation from the exact unplayed PCM cursor.
   * Rejects stale, cancelled, or mismatched candidate resume events.
   */
  resumeGeneration(
    generationId: number,
    candidateId?: number,
  ): { applied: boolean; resumedSamples: number; scheduledNodes: number } {
    if (!Number.isInteger(generationId) || generationId <= 0) {
      return { applied: false, resumedSamples: 0, scheduledNodes: 0 };
    }
    if (this.isGenerationRejected(generationId)) {
      return { applied: false, resumedSamples: 0, scheduledNodes: 0 };
    }
    if (this.pausedGenerationId !== generationId) {
      return { applied: false, resumedSamples: 0, scheduledNodes: 0 };
    }
    if (
      candidateId !== undefined &&
      this.pausedCandidateId !== null &&
      this.pausedCandidateId !== candidateId
    ) {
      return { applied: false, resumedSamples: 0, scheduledNodes: 0 };
    }

    const audioCtx = this.audioCtx;
    const chunks = this.pausedChunks.splice(0, this.pausedChunks.length);
    this.pausedGenerationId = null;
    this.pausedCandidateId = null;
    this.pausedAt = null;

    if (!audioCtx || audioCtx.state === "closed" || chunks.length === 0) {
      this.maybeAcknowledgeGeneration(generationId);
      return { applied: true, resumedSamples: 0, scheduledNodes: 0 };
    }

    const now = audioCtx.currentTime;
    this.nextStartTime = now + INITIAL_JITTER_BUFFER_SECONDS;
    let resumedSamples = 0;
    let scheduledNodes = 0;

    for (const slice of chunks) {
      if (slice.generationId !== generationId || slice.pcm.length === 0) continue;
      if (this.scheduleFloat32Chunk(slice.pcm, this.activeSessionId ?? "", generationId)) {
        resumedSamples += slice.pcm.length;
        scheduledNodes++;
      }
    }

    if (scheduledNodes === 0) {
      this.maybeAcknowledgeGeneration(generationId);
    }
    return { applied: true, resumedSamples, scheduledNodes };
  }

  private maybeAcknowledgeGeneration(generationId: number): void {
    if (!this.endBoundaryGenerationIds.has(generationId)) return;
    if (this.cancelledGenerationIds.has(generationId)) return;
    if (this.acknowledgedGenerationIds.has(generationId)) return;
    // Fail-closed: never fabricate playback_completed for a zero-audio generation.
    if (!this.receivedAudioGenerationIds.has(generationId)) return;
    if (this.hasActiveNodesForGeneration(generationId)) return;
    this.acknowledgedGenerationIds.add(generationId);
    if (this.acknowledgedGenerationIds.size > MAX_CANCELLED_GENERATIONS) {
      const oldest = this.acknowledgedGenerationIds.values().next().value;
      if (oldest !== undefined) this.acknowledgedGenerationIds.delete(oldest);
    }
    this.callbacks.onGenerationPlaybackCompleted?.(generationId);
  }

  /**
   * Record that the server finished transmitting all audio for ``generationId``.
   * Emits ``onGenerationPlaybackCompleted`` immediately if all nodes already ended,
   * otherwise waits for the last scheduled node's ``onended`` callback.
   */
  markGenerationEndReceived(generationId: number): void {
    if (!Number.isInteger(generationId) || generationId <= 0) return;
    if (this.cancelledGenerationIds.has(generationId)) return;
    this.endBoundaryGenerationIds.add(generationId);
    if (this.endBoundaryGenerationIds.size > MAX_CANCELLED_GENERATIONS) {
      const oldest = this.endBoundaryGenerationIds.values().next().value;
      if (oldest !== undefined) this.endBoundaryGenerationIds.delete(oldest);
    }
    this.maybeAcknowledgeGeneration(generationId);
  }

  get activeNodeCount(): number {
    return this.scheduledNodes.size;
  }

  get staleFramesRejected(): number {
    return this.staleFramesRejectedCount;
  }

  get queuedDurationSeconds(): number {
    if (!this.audioCtx || this.scheduledNodes.size === 0) return 0;
    return Math.max(0, this.nextStartTime - this.audioCtx.currentTime);
  }

  get underruns(): number {
    return this.underrunCount;
  }

  isGenerationRejected(generationId?: number): boolean {
    if (generationId === undefined) return false;
    if (!Number.isInteger(generationId) || generationId <= 0) return true;
    if (generationId < this.minValidGenerationId) return true;
    return this.cancelledGenerationIds.has(generationId);
  }

  private recordCancelledGeneration(generationId: number): void {
    this.cancelledGenerationIds.add(generationId);
    if (this.cancelledGenerationIds.size > MAX_CANCELLED_GENERATIONS) {
      const oldest = this.cancelledGenerationIds.values().next().value;
      if (oldest !== undefined) {
        this.cancelledGenerationIds.delete(oldest);
      }
    }
  }

  /**
   * Immediately cancel playback for ``generationId`` without affecting audio
   * belonging to a strictly newer generation.
   */
  handleInterruption(generationId: number): {
    clearedNodes: number;
    applied: boolean;
    scheduledDurationSecondsBeforeClear: number;
  } {
    if (!Number.isInteger(generationId) || generationId <= 0) {
      return {
        clearedNodes: 0,
        applied: false,
        scheduledDurationSecondsBeforeClear: 0,
      };
    }
    const scheduledDurationSecondsBeforeClear = this.queuedDurationSeconds;
    this.recordCancelledGeneration(generationId);
    if (generationId + 1 > this.minValidGenerationId) {
      this.minValidGenerationId = generationId + 1;
    }

    const toStop: PlaybackAudioNode[] = [];
    let hasNewerNodes = false;
    for (const node of this.scheduledNodes) {
      const nodeGen = this.nodeGenerations.get(node);
      if (nodeGen !== undefined && nodeGen > generationId) {
        hasNewerNodes = true;
      } else {
        toStop.push(node);
      }
    }

    if (!hasNewerNodes) {
      const clearedNodes = this.scheduledNodes.size;
      this.clearPlayback();
      return { clearedNodes, applied: true, scheduledDurationSecondsBeforeClear };
    }

    // Newer generation audio is already scheduled; stop only old-generation nodes.
    for (const node of toStop) {
      this.scheduledNodes.delete(node);
      this.nodeGenerations.delete(node);
      this.activeChunks.delete(node);
      node.onended = null;
      try {
        node.stop();
      } catch {
        // Ignore nodes that have not started or already ended.
      }
      try {
        node.disconnect();
      } catch {
        // Ignore already-disconnected nodes.
      }
    }
    if (this.pausedGenerationId !== null && this.pausedGenerationId <= generationId) {
      this.pausedChunks.length = 0;
      this.pausedGenerationId = null;
      this.pausedCandidateId = null;
      this.pausedAt = null;
    }
    return {
      clearedNodes: toStop.length,
      applied: true,
      scheduledDurationSecondsBeforeClear,
    };
  }

  private scheduleFloat32Chunk(
    float32: Float32Array,
    sessionId: string,
    generationId?: number,
  ): boolean {
    const audioCtx = this.audioCtx;
    if (!audioCtx || audioCtx.state === "closed" || float32.length === 0) {
      return false;
    }

    const now = audioCtx.currentTime;
    const queuedSeconds = Math.max(0, this.nextStartTime - now);
    if (
      queuedSeconds >= MAX_QUEUED_AUDIO_SECONDS ||
      this.scheduledNodes.size >= MAX_SCHEDULED_NODES
    ) {
      this.callbacks.onQueueLimitExceeded?.(queuedSeconds);
      devLog("playback_queue_limit", {
        queuedSeconds: Number(queuedSeconds.toFixed(3)),
        nodes: this.scheduledNodes.size,
      });
      return false;
    }

    const audioBuffer = audioCtx.createBuffer(
      1,
      float32.length,
      this.sourceSampleRate,
    );
    audioBuffer.copyToChannel(float32, 0);

    const source = audioCtx.createBufferSource();
    source.buffer = audioBuffer;
    source.connect(audioCtx.destination);

    let startAt = this.nextStartTime;
    if (startAt < now) {
      if (this.isPlaying) {
        const lateByMs = (now - startAt) * 1000;
        this.underrunCount++;
        this.callbacks.onUnderrun?.(lateByMs);
        devLog("playback_underrun", {
          lateByMs: Number(lateByMs.toFixed(2)),
          underrunCount: this.underrunCount,
        });
      }
      startAt = now + INITIAL_JITTER_BUFFER_SECONDS;
    }

    this.scheduledNodes.add(source);
    if (generationId !== undefined) {
      this.nodeGenerations.set(source, generationId);
    }
    this.activeChunks.set(source, {
      generationId,
      pcm: float32,
      startAt,
      duration: audioBuffer.duration,
      node: source,
    });
    source.onended = () => {
      if (!this.scheduledNodes.has(source)) return;
      this.scheduledNodes.delete(source);
      this.nodeGenerations.delete(source);
      this.activeChunks.delete(source);
      try {
        source.disconnect();
      } catch {
        // Ignore disconnect errors on already-released nodes.
      }
      if (generationId !== undefined) {
        this.maybeAcknowledgeGeneration(generationId);
      }
      if (this.scheduledNodes.size === 0 && this.isPlaying) {
        this.isPlaying = false;
        this.callbacks.onPlaybackStateChange?.(false);
        devLog("playback_completed", { sessionId, generationId });
      }
    };

    source.start(startAt);
    this.nextStartTime = startAt + audioBuffer.duration;

    if (!this.isPlaying) {
      this.isPlaying = true;
      this.callbacks.onPlaybackStateChange?.(true);
    }

    if (!this.firstChunkScheduledForSession) {
      this.firstChunkScheduledForSession = true;
      this.callbacks.onFirstAudioScheduled?.(
        Math.max(0, (startAt - now) * 1000),
      );
    }

    return true;
  }

  enqueue(buffer: ArrayBuffer, sessionId: string, generationId?: number): boolean {
    if (!this.activeSessionId || sessionId !== this.activeSessionId) {
      return false;
    }
    if (this.isGenerationRejected(generationId)) {
      this.staleFramesRejectedCount++;
      return false;
    }
    const audioCtx = this.audioCtx;
    if (!audioCtx || audioCtx.state === "closed") {
      return false;
    }
    if (buffer.byteLength < 2) {
      return false;
    }

    const float32 = decodePCM16LEToFloat32(buffer);
    if (float32.length === 0) return false;

    if (generationId !== undefined && Number.isInteger(generationId) && generationId > 0) {
      this.receivedAudioGenerationIds.add(generationId);
      if (this.receivedAudioGenerationIds.size > MAX_CANCELLED_GENERATIONS) {
        const oldest = this.receivedAudioGenerationIds.values().next().value;
        if (oldest !== undefined) this.receivedAudioGenerationIds.delete(oldest);
      }
    }

    // While paused for speculative TurnSense evaluation, buffer incoming chunks
    // for the paused generation without starting audible playback.
    if (
      this.pausedGenerationId !== null &&
      generationId !== undefined &&
      generationId === this.pausedGenerationId
    ) {
      const remaining =
        MAX_RETAINED_PAUSE_SECONDS * this.sourceSampleRate -
        this.retainedSamplesCount;
      if (remaining <= 0) {
        this.callbacks.onQueueLimitExceeded?.(MAX_RETAINED_PAUSE_SECONDS);
        return false;
      }
      const slice =
        float32.length <= remaining ? float32 : float32.slice(0, remaining);
      this.pausedChunks.push({ generationId, pcm: slice });
      return true;
    }

    return this.scheduleFloat32Chunk(float32, sessionId, generationId);
  }

  /** Stop and disconnect all scheduled/active audio nodes and clear paused buffers immediately. */
  clearPlayback(): void {
    const nodes = Array.from(this.scheduledNodes);
    this.scheduledNodes.clear();
    this.nodeGenerations.clear();
    this.activeChunks.clear();
    this.pausedChunks.length = 0;
    this.pausedGenerationId = null;
    this.pausedCandidateId = null;
    this.pausedAt = null;

    for (const node of nodes) {
      node.onended = null;
      try {
        node.stop();
      } catch {
        // Ignore nodes that have not started or already ended.
      }
      try {
        node.disconnect();
      } catch {
        // Ignore already-disconnected nodes.
      }
    }

    this.nextStartTime = this.audioCtx ? this.audioCtx.currentTime : 0;
    if (this.isPlaying) {
      this.isPlaying = false;
      this.callbacks.onPlaybackStateChange?.(false);
    }
  }
}
