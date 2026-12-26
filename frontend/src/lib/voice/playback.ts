import {
  AUDIO_HEADER_BYTES,
  AUDIO_OUT_SAMPLE_RATE,
  devLog,
} from "./protocol";

// Short initial jitter cushion for smooth burst starts without noticeable latency.
const INITIAL_JITTER_BUFFER_SECONDS = 0.04;
// Upper bounds to prevent runaway RAM or stale queued audio.
const MAX_QUEUED_AUDIO_SECONDS = 30;
const MAX_SCHEDULED_NODES = 250;
const MAX_CANCELLED_GENERATIONS = 100;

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
  private readonly cancelledGenerationIds = new Set<number>();
  private readonly endBoundaryGenerationIds = new Set<number>();
  private readonly acknowledgedGenerationIds = new Set<number>();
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
    }
  }

  private hasActiveNodesForGeneration(generationId: number): boolean {
    for (const nodeGen of this.nodeGenerations.values()) {
      if (nodeGen === generationId) return true;
    }
    return false;
  }

  private maybeAcknowledgeGeneration(generationId: number): void {
    if (!this.endBoundaryGenerationIds.has(generationId)) return;
    if (this.cancelledGenerationIds.has(generationId)) return;
    if (this.acknowledgedGenerationIds.has(generationId)) return;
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
    return {
      clearedNodes: toStop.length,
      applied: true,
      scheduledDurationSecondsBeforeClear,
    };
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

    const float32 = decodePCM16LEToFloat32(buffer);
    if (float32.length === 0) return false;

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
    source.onended = () => {
      if (!this.scheduledNodes.has(source)) return;
      this.scheduledNodes.delete(source);
      this.nodeGenerations.delete(source);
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

  /** Stop and disconnect all scheduled/active audio nodes immediately. */
  clearPlayback(): void {
    const nodes = Array.from(this.scheduledNodes);
    this.scheduledNodes.clear();
    this.nodeGenerations.clear();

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
