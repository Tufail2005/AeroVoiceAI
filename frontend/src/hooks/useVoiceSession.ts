"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  PCMPlaybackManager,
  decodeFramedPCM,
  type PlaybackAudioContext,
} from "@/lib/voice/playback";
import {
  AUDIO_FRAMING,
  GRACEFUL_DISCONNECT_TIMEOUT_MS,
  MAX_WS_BUFFERED_BYTES,
  applyKnowledgeSourcesByTurn,
  applyProviderStatusEvent,
  applyToolExecutionByTurn,
  applyToolExecutionEvent,
  applyTranscriptEvent,
  createConnectionLifecycle,
  devLog,
  mapErrorCodeToMessage,
  markTranscriptInterrupted,
  normalizeWebSocketUrl,
  parseServerEvent,
  type ConnectionState,
  type KnowledgeSourcesEvent,
  type ProviderStatusEvent,
  type ToolExecutionEvent,
  type TranscriptEntry,
} from "@/lib/voice/protocol";

export interface VoiceSessionOptions {
  accessToken?: string | null;
  agentId?: string | null;
}

export type HistoryPersistenceStatus =
  | "none"
  | "disabled"
  | "pending"
  | "saved"
  | "failed";

export interface AudioDiagnosticsSnapshot {
  inputSampleRate: number | null;
  outputSampleRate: number | null;
  trackSampleRate: number | null;
  channelCount: number | null;
  echoCancellation: boolean | null;
  noiseSuppression: boolean | null;
  autoGainControl: boolean | null;
  frameCount: number;
  bytesSent: number;
  droppedFrames: number;
  wsBufferedMax: number;
  rmsLevel: number;
  peakLevel: number;
  clippedSampleRatio: number;
  silenceRatio: number;
  frameJitterMaxMs: number;
}

export interface VoiceSessionState {
  connectionState: ConnectionState;
  isMuted: boolean;
  isListening: boolean;
  isProcessing: boolean;
  isSpeaking: boolean;
  transcripts: TranscriptEntry[];
  knowledgeByGeneration: Record<number, KnowledgeSourcesEvent>;
  toolsByGeneration: Record<number, ToolExecutionEvent[]>;
  knowledgeByTurn: Record<number, KnowledgeSourcesEvent>;
  toolsByTurn: Record<number, ToolExecutionEvent[]>;
  providerStatus: ProviderStatusEvent | null;
  sttProviderStatus: ProviderStatusEvent | null;
  audioDiagnostics: AudioDiagnosticsSnapshot | null;
  errorMessage: string | null;
  sessionId: string | null;
  lastSessionId: string | null;
  historyStatus: HistoryPersistenceStatus;
  elapsedSeconds: number;
  remainingSeconds: number | null;
  sessionWarning: string | null;
  connect: () => Promise<void>;
  disconnect: () => void;
  toggleMute: () => void;
}

const DEFAULT_BACKEND_URL = "http://localhost:8000";
const HISTORY_POLL_DELAYS_MS = [800, 1500, 2500, 4000, 6000];

function resolveBackendHttpUrl(): string {
  const configured = process.env.NEXT_PUBLIC_BACKEND_URL?.trim();
  if (configured) return configured.replace(/\/+$/, "");
  if (process.env.NODE_ENV === "production") {
    throw new Error("NEXT_PUBLIC_BACKEND_URL is not configured for production.");
  }
  return DEFAULT_BACKEND_URL;
}

function getAudioContextConstructor(): typeof AudioContext | null {
  if (typeof window === "undefined") return null;
  return (
    window.AudioContext ||
    (window as unknown as { webkitAudioContext?: typeof AudioContext })
      .webkitAudioContext ||
    null
  );
}

/**
 * Manages a single real-time bidirectional voice session over WebSocket using
 * AudioWorklet capture (16 kHz PCM16 LE) and managed Web Audio playback (24 kHz PCM16 LE).
 */
export function useVoiceSession(options?: VoiceSessionOptions): VoiceSessionState {
  const accessToken = options?.accessToken ?? null;
  const agentId = options?.agentId ?? null;
  const accessTokenRef = useRef<string | null>(accessToken);
  const agentIdRef = useRef<string | null>(agentId);
  accessTokenRef.current = accessToken;
  agentIdRef.current = agentId;

  const [connectionState, setConnectionState] =
    useState<ConnectionState>("idle");
  const [isMuted, setIsMuted] = useState(false);
  const [isProcessing, setIsProcessing] = useState(false);
  const [isSpeaking, setIsSpeaking] = useState(false);
  const [transcripts, setTranscripts] = useState<TranscriptEntry[]>([]);
  const [knowledgeByGeneration, setKnowledgeByGeneration] = useState<
    Record<number, KnowledgeSourcesEvent>
  >({});
  const [toolsByGeneration, setToolsByGeneration] = useState<
    Record<number, ToolExecutionEvent[]>
  >({});
  const [knowledgeByTurn, setKnowledgeByTurn] = useState<
    Record<number, KnowledgeSourcesEvent>
  >({});
  const [toolsByTurn, setToolsByTurn] = useState<
    Record<number, ToolExecutionEvent[]>
  >({});
  const [providerStatus, setProviderStatus] =
    useState<ProviderStatusEvent | null>(null);
  const [sttProviderStatus, setSttProviderStatus] =
    useState<ProviderStatusEvent | null>(null);
  const [audioDiagnostics, setAudioDiagnostics] =
    useState<AudioDiagnosticsSnapshot | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [lastSessionId, setLastSessionId] = useState<string | null>(null);
  const [historyStatus, setHistoryStatus] =
    useState<HistoryPersistenceStatus>("none");
  const [elapsedSeconds, setElapsedSeconds] = useState(0);
  const [remainingSeconds, setRemainingSeconds] = useState<number | null>(null);
  const [sessionWarning, setSessionWarning] = useState<string | null>(null);
  const historyPollTimerRef = useRef<ReturnType<typeof setTimeout> | null>(
    null,
  );
  const historyPollAbortRef = useRef<AbortController | null>(null);
  const historyPollTokenRef = useRef(0);

  // Refs hold live session state so audio/WebSocket callbacks never read stale closures.
  const connectionStateRef = useRef<ConnectionState>("idle");
  const isMutedRef = useRef(false);
  const isReadyToStreamRef = useRef(false);
  const activeSessionIdRef = useRef<string | null>(null);
  const cleanupRunningRef = useRef(false);
  const releaseResourcesRef = useRef<
    | ((options?: {
        nextState?: ConnectionState;
        error?: string | null;
        preserveError?: boolean;
      }) => void)
    | null
  >(null);

  const socketRef = useRef<WebSocket | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const sourceNodeRef = useRef<MediaStreamAudioSourceNode | null>(null);
  const workletNodeRef = useRef<AudioWorkletNode | null>(null);
  const sinkGainRef = useRef<GainNode | null>(null);
  const playbackRef = useRef<PCMPlaybackManager | null>(null);

  const disconnectTimeoutRef = useRef<ReturnType<typeof setTimeout> | null>(
    null,
  );
  const durationIntervalRef = useRef<ReturnType<typeof setInterval> | null>(
    null,
  );

  // Single authoritative connection timeout & token-scoping controller.
  const lifecycleRef = useRef<ReturnType<
    typeof createConnectionLifecycle<ReturnType<typeof setTimeout>>
  > | null>(null);
  if (!lifecycleRef.current) {
    lifecycleRef.current = createConnectionLifecycle(
      {
        setTimeout: (cb, ms) => setTimeout(cb, ms),
        clearTimeout: (handle) => clearTimeout(handle),
      },
      {
        onStateChange: (next) => {
          connectionStateRef.current = next;
          setConnectionState(next);
        },
        onTimeout: (_phase, message) => {
          releaseResourcesRef.current?.({
            nextState: "error",
            error: message,
          });
        },
      },
    );
  }

  // Client-side instrumentation (performance.now() only).
  const timingsRef = useRef<{
    connectClickedAt: number | null;
    disconnectRequestedAt: number | null;
    firstMicFrameSent: boolean;
    firstAudioReceivedAt: number | null;
    droppedFrames: number;
    congestionEvents: number;
    sentFrames: number;
    sentBytes: number;
    wsBufferedMax: number;
    lastFrameAt: number | null;
    frameJitterMaxMs: number;
    inputSampleRate: number | null;
    outputSampleRate: number | null;
    trackSampleRate: number | null;
    channelCount: number | null;
    echoCancellation: boolean | null;
    noiseSuppression: boolean | null;
    autoGainControl: boolean | null;
  }>({
    connectClickedAt: null,
    disconnectRequestedAt: null,
    firstMicFrameSent: false,
    firstAudioReceivedAt: null,
    droppedFrames: 0,
    congestionEvents: 0,
    sentFrames: 0,
    sentBytes: 0,
    wsBufferedMax: 0,
    lastFrameAt: null,
    frameJitterMaxMs: 0,
    inputSampleRate: null,
    outputSampleRate: null,
    trackSampleRate: null,
    channelCount: null,
    echoCancellation: null,
    noiseSuppression: null,
    autoGainControl: null,
  });

  const setStateSafe = useCallback((next: ConnectionState) => {
    connectionStateRef.current = next;
    setConnectionState(next);
  }, []);

  const cancelHistoryPolling = useCallback(() => {
    historyPollTokenRef.current += 1;
    if (historyPollTimerRef.current !== null) {
      clearTimeout(historyPollTimerRef.current);
      historyPollTimerRef.current = null;
    }
    if (historyPollAbortRef.current) {
      historyPollAbortRef.current.abort();
      historyPollAbortRef.current = null;
    }
  }, []);

  const startHistoryPolling = useCallback(
    (targetSessionId: string) => {
      cancelHistoryPolling();
      const token = accessTokenRef.current;
      if (!targetSessionId || !token) {
        setHistoryStatus("failed");
        return;
      }
      let baseUrl: string;
      try {
        baseUrl = resolveBackendHttpUrl();
      } catch {
        setHistoryStatus("failed");
        return;
      }
      const pollToken = historyPollTokenRef.current;
      setLastSessionId(targetSessionId);
      setHistoryStatus("pending");

      const attemptPoll = (attempt: number) => {
        if (historyPollTokenRef.current !== pollToken) return;
        const delay = HISTORY_POLL_DELAYS_MS[attempt];
        if (delay === undefined) {
          setHistoryStatus("failed");
          return;
        }
        historyPollTimerRef.current = setTimeout(async () => {
          if (historyPollTokenRef.current !== pollToken) return;
          const currentToken = accessTokenRef.current;
          if (!currentToken) {
            setHistoryStatus("none");
            return;
          }
          const controller = new AbortController();
          historyPollAbortRef.current = controller;
          try {
            const resp = await fetch(
              `${baseUrl}/api/sessions/${encodeURIComponent(targetSessionId)}`,
              {
                headers: { Authorization: `Bearer ${currentToken}` },
                signal: controller.signal,
              },
            );
            if (historyPollTokenRef.current !== pollToken) return;
            if (resp.status === 401 || resp.status === 403) {
              setHistoryStatus("failed");
              return;
            }
            if (resp.ok) {
              const data = (await resp.json()) as {
                session?: { is_terminal?: boolean };
              };
              if (data.session?.is_terminal) {
                setHistoryStatus("saved");
                return;
              }
            }
            attemptPoll(attempt + 1);
          } catch {
            if (historyPollTokenRef.current !== pollToken) return;
            attemptPoll(attempt + 1);
          } finally {
            if (historyPollAbortRef.current === controller) {
              historyPollAbortRef.current = null;
            }
          }
        }, delay);
      };

      attemptPoll(0);
    },
    [cancelHistoryPolling],
  );

  const clearTimers = useCallback(() => {
    lifecycleRef.current?.clearTimers();
    if (disconnectTimeoutRef.current !== null) {
      clearTimeout(disconnectTimeoutRef.current);
      disconnectTimeoutRef.current = null;
    }
    if (durationIntervalRef.current !== null) {
      clearInterval(durationIntervalRef.current);
      durationIntervalRef.current = null;
    }
  }, []);

  const releaseResources = useCallback(
    (options?: {
      nextState?: ConnectionState;
      error?: string | null;
      preserveError?: boolean;
    }) => {
      if (cleanupRunningRef.current) return;
      cleanupRunningRef.current = true;

      try {
        clearTimers();
        isReadyToStreamRef.current = false;

        // Invalidate any in-flight callbacks from this session.
        lifecycleRef.current?.cancel(options?.nextState);
        activeSessionIdRef.current = null;

        playbackRef.current?.setSession(null);
        playbackRef.current?.attachContext(null);

        const worklet = workletNodeRef.current;
        workletNodeRef.current = null;
        if (worklet) {
          worklet.port.onmessage = null;
          try {
            worklet.disconnect();
          } catch {
            // Ignore already-disconnected node.
          }
        }

        const source = sourceNodeRef.current;
        sourceNodeRef.current = null;
        if (source) {
          try {
            source.disconnect();
          } catch {
            // Ignore already-disconnected node.
          }
        }

        const sink = sinkGainRef.current;
        sinkGainRef.current = null;
        if (sink) {
          try {
            sink.disconnect();
          } catch {
            // Ignore already-disconnected node.
          }
        }

        const stream = streamRef.current;
        streamRef.current = null;
        if (stream) {
          for (const track of stream.getTracks()) {
            try {
              track.stop();
            } catch {
              // Ignore already-stopped track.
            }
          }
        }

        const socket = socketRef.current;
        socketRef.current = null;
        if (socket) {
          socket.onopen = null;
          socket.onmessage = null;
          socket.onerror = null;
          socket.onclose = null;
          if (
            socket.readyState === WebSocket.CONNECTING ||
            socket.readyState === WebSocket.OPEN
          ) {
            try {
              socket.close(1000, "client_cleanup");
            } catch {
              // Ignore double-close errors.
            }
          }
        }

        const audioCtx = audioCtxRef.current;
        audioCtxRef.current = null;
        if (audioCtx && audioCtx.state !== "closed") {
          audioCtx.close().catch(() => {});
        }

        setIsProcessing(false);
        setIsSpeaking(false);
        setSessionId(null);
        setProviderStatus(null);
        setSttProviderStatus(null);

        if (options?.error !== undefined) {
          setErrorMessage(options.error);
        } else if (!options?.preserveError) {
          setErrorMessage(null);
        }

        const disconnectRequestedAt = timingsRef.current.disconnectRequestedAt;
        if (disconnectRequestedAt !== null) {
          devLog("disconnect_completed", {
            gracefulDisconnectMs: Number(
              (performance.now() - disconnectRequestedAt).toFixed(2),
            ),
            droppedFrames: timingsRef.current.droppedFrames,
            congestionEvents: timingsRef.current.congestionEvents,
          });
          timingsRef.current.disconnectRequestedAt = null;
        }
      } finally {
        cleanupRunningRef.current = false;
      }
    },
    [clearTimers],
  );

  releaseResourcesRef.current = releaseResources;

  const disconnect = useCallback(() => {
    const current = connectionStateRef.current;
    if (current === "idle" || current === "closing") return;

    timingsRef.current.disconnectRequestedAt = performance.now();
    devLog("disconnect_requested", { state: current });

    // Immediately stop outbound microphone PCM and pending handshake/init timers.
    lifecycleRef.current?.clearTimers();
    isReadyToStreamRef.current = false;
    workletNodeRef.current?.port.postMessage({ type: "set_muted", muted: true });
    playbackRef.current?.clearPlayback();

    const socket = socketRef.current;
    if (socket && socket.readyState === WebSocket.OPEN) {
      setStateSafe("closing");
      try {
        socket.send(JSON.stringify({ type: "end_session" }));
      } catch {
        releaseResources({ nextState: "idle" });
        return;
      }

      if (disconnectTimeoutRef.current !== null) {
        clearTimeout(disconnectTimeoutRef.current);
      }
      disconnectTimeoutRef.current = setTimeout(() => {
        releaseResources({ nextState: "idle" });
      }, GRACEFUL_DISCONNECT_TIMEOUT_MS);
      return;
    }

    releaseResources({ nextState: "idle" });
  }, [releaseResources, setStateSafe]);

  const toggleMute = useCallback(() => {
    const nextMuted = !isMutedRef.current;
    isMutedRef.current = nextMuted;
    setIsMuted(nextMuted);

    // Notify worklet immediately so partial buffers are flushed and never replayed.
    workletNodeRef.current?.port.postMessage({
      type: "set_muted",
      muted: nextMuted,
    });
    devLog("mute_toggled", { muted: nextMuted });
  }, []);

  const connect = useCallback(async () => {
    const current = connectionStateRef.current;
    if (
      current === "requesting_microphone" ||
      current === "connecting" ||
      current === "initializing" ||
      current === "ready" ||
      current === "closing"
    ) {
      return;
    }

    // Validate backend URL and authentication inputs before requesting microphone permissions.
    const currentToken = accessTokenRef.current;
    const currentAgentId = agentIdRef.current;
    if (!currentToken) {
      setErrorMessage("Please sign in before starting a voice conversation.");
      setStateSafe("error");
      return;
    }
    if (!currentAgentId) {
      setErrorMessage("Please select an active voice agent first.");
      setStateSafe("error");
      return;
    }

    let wsUrl: string;
    try {
      wsUrl = normalizeWebSocketUrl(
        resolveBackendHttpUrl(),
        window.location.protocol,
      );
    } catch (err) {
      setErrorMessage(
        err instanceof Error
          ? err.message
          : "Invalid backend URL configuration.",
      );
      setStateSafe("error");
      return;
    }

    if (
      typeof navigator === "undefined" ||
      !navigator.mediaDevices ||
      !navigator.mediaDevices.getUserMedia
    ) {
      setErrorMessage(
        "Microphone access is not supported in this browser or context.",
      );
      setStateSafe("error");
      return;
    }

    const AudioContextClass = getAudioContextConstructor();
    if (!AudioContextClass) {
      setErrorMessage("Web Audio API is not supported in this browser.");
      setStateSafe("error");
      return;
    }

    const lifecycle = lifecycleRef.current!;
    lifecycle.cancel("requesting_microphone");
    let activeToken = lifecycle.token;
    const isStale = () => lifecycle.isStale(activeToken);

    timingsRef.current = {
      connectClickedAt: performance.now(),
      disconnectRequestedAt: null,
      firstMicFrameSent: false,
      firstAudioReceivedAt: null,
      droppedFrames: 0,
      congestionEvents: 0,
      sentFrames: 0,
      sentBytes: 0,
      wsBufferedMax: 0,
      lastFrameAt: null,
      frameJitterMaxMs: 0,
      inputSampleRate: null,
      outputSampleRate: null,
      trackSampleRate: null,
      channelCount: null,
      echoCancellation: null,
      noiseSuppression: null,
      autoGainControl: null,
    };

    cancelHistoryPolling();
    setErrorMessage(null);
    setTranscripts([]);
    setKnowledgeByGeneration({});
    setToolsByGeneration({});
    setKnowledgeByTurn({});
    setToolsByTurn({});
    setAudioDiagnostics(null);
    setElapsedSeconds(0);
    setRemainingSeconds(null);
    setSessionWarning(null);
    setIsProcessing(false);
    setIsSpeaking(false);
    setSessionId(null);
    setLastSessionId(null);
    setHistoryStatus("none");
    devLog("connect_clicked", { wsUrl });

    let stream: MediaStream;
    try {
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
      if (isStale()) return;
      const errName = err instanceof DOMException ? err.name : "";
      const message =
        errName === "NotAllowedError" || errName === "PermissionDeniedError"
          ? "Microphone permission was denied. Please allow microphone access and try again."
          : errName === "NotFoundError"
            ? "No microphone device was found. Please connect a microphone and try again."
            : "Could not access your microphone. Please check browser permissions.";
      setErrorMessage(message);
      setStateSafe("error");
      return;
    }

    if (isStale()) {
      stream.getTracks().forEach((track) => track.stop());
      return;
    }
    streamRef.current = stream;

    const audioTrack = stream.getAudioTracks()[0];
    const trackSettings = audioTrack?.getSettings?.() ?? {};

    let audioCtx: AudioContext;
    try {
      audioCtx = new AudioContextClass({ latencyHint: "interactive" });
      if (audioCtx.state === "suspended") {
        await audioCtx.resume();
      }
      if (!audioCtx.audioWorklet) {
        throw new Error("AudioWorklet is not supported in this browser.");
      }
      await audioCtx.audioWorklet.addModule("/audio/capture-worklet.js");
    } catch (err) {
      if (isStale()) return;
      devLog("audio_init_failed", {
        error: err instanceof Error ? err.message : "unknown",
      });
      releaseResources({
        nextState: "error",
        error:
          "AudioWorklet microphone capture could not be initialized. Please use a modern browser (Chrome, Edge, Firefox, or Safari).",
      });
      return;
    }

    if (isStale()) {
      audioCtx.close().catch(() => {});
      return;
    }
    audioCtxRef.current = audioCtx;

    // Ensure playback manager exists and is bound to this AudioContext.
    if (!playbackRef.current) {
      playbackRef.current = new PCMPlaybackManager({
        onPlaybackStateChange: (playing) => {
          setIsSpeaking(playing);
        },
        onGenerationPlaybackCompleted: (generationId) => {
          const ws = socketRef.current;
          if (ws && ws.readyState === WebSocket.OPEN) {
            try {
              ws.send(
                JSON.stringify({
                  type: "playback_completed",
                  generation_id: generationId,
                }),
              );
            } catch {
              // Ignore send failures during disconnect.
            }
          }
          devLog("playback_completed_ack_sent", { generationId });
        },
        onFirstAudioScheduled: (estimatedStartOffsetMs) => {
          const receivedAt = timingsRef.current.firstAudioReceivedAt;
          devLog("first_audio_scheduled", {
            estimatedStartOffsetMs: Number(estimatedStartOffsetMs.toFixed(2)),
            receiveToScheduleMs:
              receivedAt !== null
                ? Number((performance.now() - receivedAt).toFixed(2))
                : null,
          });
        },
      });
    }
    playbackRef.current.attachContext(
      audioCtx as unknown as PlaybackAudioContext,
    );

    const source = audioCtx.createMediaStreamSource(stream);
    const workletNode = new AudioWorkletNode(
      audioCtx,
      "aerovoice-capture-processor",
      {
        numberOfInputs: 1,
        numberOfOutputs: 1,
        outputChannelCount: [1],
      },
    );
    const sinkGain = audioCtx.createGain();
    sinkGain.gain.value = 0;

    sourceNodeRef.current = source;
    workletNodeRef.current = workletNode;
    sinkGainRef.current = sinkGain;

    workletNode.port.postMessage({
      type: "set_muted",
      muted: isMutedRef.current,
    });

    source.connect(workletNode);
    workletNode.connect(sinkGain);
    sinkGain.connect(audioCtx.destination);

    timingsRef.current.inputSampleRate = audioCtx.sampleRate;
    timingsRef.current.outputSampleRate = 16000;
    timingsRef.current.trackSampleRate =
      typeof trackSettings.sampleRate === "number"
        ? trackSettings.sampleRate
        : null;
    timingsRef.current.channelCount =
      typeof trackSettings.channelCount === "number"
        ? trackSettings.channelCount
        : null;
    timingsRef.current.echoCancellation =
      typeof trackSettings.echoCancellation === "boolean"
        ? trackSettings.echoCancellation
        : null;
    timingsRef.current.noiseSuppression =
      typeof trackSettings.noiseSuppression === "boolean"
        ? trackSettings.noiseSuppression
        : null;
    timingsRef.current.autoGainControl =
      typeof trackSettings.autoGainControl === "boolean"
        ? trackSettings.autoGainControl
        : null;

    devLog("microphone_initialized", {
      audioContextSampleRate: audioCtx.sampleRate,
      trackSampleRate: trackSettings.sampleRate ?? null,
      echoCancellation: trackSettings.echoCancellation ?? null,
      noiseSuppression: trackSettings.noiseSuppression ?? null,
      autoGainControl: trackSettings.autoGainControl ?? null,
      channelCount: trackSettings.channelCount ?? null,
    });

    activeToken = lifecycle.beginHandshake();

    let socket: WebSocket;
    try {
      socket = new WebSocket(wsUrl);
    } catch {
      releaseResources({
        nextState: "error",
        error: "Unable to open WebSocket connection to the voice server.",
      });
      return;
    }

    socket.binaryType = "arraybuffer";
    socketRef.current = socket;

    workletNode.port.onmessage = (event: MessageEvent) => {
      if (isStale()) return;
      const data = event.data;
      if (!(data instanceof ArrayBuffer)) {
        if (data && typeof data === "object") {
          const msg = data as Record<string, unknown>;
          if (msg.type === "ready") {
            timingsRef.current.inputSampleRate =
              typeof msg.inputSampleRate === "number"
                ? msg.inputSampleRate
                : timingsRef.current.inputSampleRate;
            timingsRef.current.outputSampleRate =
              typeof msg.outputSampleRate === "number"
                ? msg.outputSampleRate
                : timingsRef.current.outputSampleRate;
            devLog("worklet_ready", {
              inputSampleRate: timingsRef.current.inputSampleRate,
              outputSampleRate: timingsRef.current.outputSampleRate,
              frameSamples:
                typeof msg.frameSamples === "number" ? msg.frameSamples : null,
              filterTaps:
                typeof msg.filterTaps === "number" ? msg.filterTaps : null,
            });
          } else if (msg.type === "stats") {
            const frameCount =
              typeof msg.frameCount === "number" && msg.frameCount > 0
                ? msg.frameCount
                : 0;
            const sampleCount =
              typeof msg.sampleCount === "number" && msg.sampleCount > 0
                ? msg.sampleCount
                : 1;
            const clippedSamples =
              typeof msg.clippedSamples === "number" ? msg.clippedSamples : 0;
            const silentFrames =
              typeof msg.silentFrames === "number" ? msg.silentFrames : 0;
            setAudioDiagnostics({
              inputSampleRate: timingsRef.current.inputSampleRate,
              outputSampleRate: timingsRef.current.outputSampleRate,
              trackSampleRate: timingsRef.current.trackSampleRate,
              channelCount: timingsRef.current.channelCount,
              echoCancellation: timingsRef.current.echoCancellation,
              noiseSuppression: timingsRef.current.noiseSuppression,
              autoGainControl: timingsRef.current.autoGainControl,
              frameCount: timingsRef.current.sentFrames,
              bytesSent: timingsRef.current.sentBytes,
              droppedFrames: timingsRef.current.droppedFrames,
              wsBufferedMax: timingsRef.current.wsBufferedMax,
              rmsLevel:
                typeof msg.rmsLevel === "number"
                  ? Number(msg.rmsLevel.toFixed(4))
                  : 0,
              peakLevel:
                typeof msg.peakLevel === "number"
                  ? Number(msg.peakLevel.toFixed(4))
                  : 0,
              clippedSampleRatio: Number(
                (clippedSamples / sampleCount).toFixed(5),
              ),
              silenceRatio:
                frameCount > 0
                  ? Number((silentFrames / frameCount).toFixed(3))
                  : 0,
              frameJitterMaxMs: Number(
                timingsRef.current.frameJitterMaxMs.toFixed(2),
              ),
            });
          }
        }
        return;
      }
      if (!isReadyToStreamRef.current || isMutedRef.current) return;

      const ws = socketRef.current;
      if (!ws || ws.readyState !== WebSocket.OPEN) return;

      const now = performance.now();
      if (timingsRef.current.lastFrameAt !== null) {
        const jitter = Math.abs(now - timingsRef.current.lastFrameAt - 20);
        if (jitter > timingsRef.current.frameJitterMaxMs) {
          timingsRef.current.frameJitterMaxMs = jitter;
        }
      }
      timingsRef.current.lastFrameAt = now;
      if (ws.bufferedAmount > timingsRef.current.wsBufferedMax) {
        timingsRef.current.wsBufferedMax = ws.bufferedAmount;
      }

      // Bounded outbound backpressure: drop frames rather than accumulating stale audio.
      if (ws.bufferedAmount + data.byteLength > MAX_WS_BUFFERED_BYTES) {
        timingsRef.current.droppedFrames++;
        if (
          timingsRef.current.droppedFrames === 1 ||
          timingsRef.current.droppedFrames % 25 === 0
        ) {
          timingsRef.current.congestionEvents++;
          devLog("ws_congestion_drop", {
            bufferedAmount: ws.bufferedAmount,
            droppedFrames: timingsRef.current.droppedFrames,
          });
        }
        return;
      }

      ws.send(data);
      timingsRef.current.sentFrames++;
      timingsRef.current.sentBytes += data.byteLength;
      if (!timingsRef.current.firstMicFrameSent) {
        timingsRef.current.firstMicFrameSent = true;
        devLog("first_mic_frame_sent", {
          frameBytes: data.byteLength,
        });
      }
    };

    let receivedTerminalError = false;

    socket.onopen = () => {
      if (!lifecycle.handleSocketOpen(activeToken)) return;
      // Send authentication frame immediately before streaming any audio.
      try {
        socket.send(
          JSON.stringify({
            type: "authenticate",
            access_token: currentToken,
            agent_id: currentAgentId,
          }),
        );
      } catch {
        receivedTerminalError = true;
        releaseResources({
          nextState: "error",
          error: "Unable to authenticate voice session. Please reconnect.",
        });
        return;
      }
      devLog("ws_opened", {
        elapsedSinceClickMs:
          timingsRef.current.connectClickedAt !== null
            ? Number(
                (performance.now() - timingsRef.current.connectClickedAt).toFixed(
                  2,
                ),
              )
            : null,
      });
    };

    socket.onmessage = (event: MessageEvent) => {
      if (isStale()) return;

      if (event.data instanceof ArrayBuffer) {
        const currentSessionId = activeSessionIdRef.current;
        if (!currentSessionId) return;

        const framed = decodeFramedPCM(event.data);
        if (!framed) {
          devLog("invalid_framed_audio", { bytes: event.data.byteLength });
          return;
        }

        const accepted =
          playbackRef.current?.enqueue(
            framed.pcm,
            currentSessionId,
            framed.generationId,
          ) ?? false;
        if (!accepted) {
          devLog("stale_audio_frame_rejected", {
            generationId: framed.generationId,
            bytes: framed.pcm.byteLength,
          });
          return;
        }

        if (timingsRef.current.firstAudioReceivedAt === null) {
          timingsRef.current.firstAudioReceivedAt = performance.now();
          devLog("first_audio_received", {
            generationId: framed.generationId,
            bytes: framed.pcm.byteLength,
          });
        }
        setIsProcessing(false);
        return;
      }

      if (typeof event.data !== "string") return;
      const parsed = parseServerEvent(event.data);
      if (!parsed) {
        devLog("invalid_server_event");
        return;
      }

      switch (parsed.type) {
        case "session_ready": {
          if (
            parsed.audio_framing !== undefined &&
            parsed.audio_framing !== AUDIO_FRAMING
          ) {
            receivedTerminalError = true;
            releaseResources({
              nextState: "error",
              error: mapErrorCodeToMessage("protocol_mismatch"),
            });
            break;
          }
          if (!lifecycle.handleSessionReady(activeToken)) {
            break;
          }
          activeSessionIdRef.current = parsed.session_id;
          playbackRef.current?.setSession(parsed.session_id);
          isReadyToStreamRef.current = true;
          setSessionId(parsed.session_id);

          const startedAt = Date.now();
          const expiresAtMs =
            typeof parsed.session_expires_at_ms === "number"
              ? parsed.session_expires_at_ms
              : typeof parsed.max_duration_seconds === "number"
                ? startedAt + parsed.max_duration_seconds * 1000
                : null;
          if (expiresAtMs !== null) {
            setRemainingSeconds(Math.max(0, Math.ceil((expiresAtMs - startedAt) / 1000)));
          }
          durationIntervalRef.current = setInterval(() => {
            const nowMs = Date.now();
            setElapsedSeconds(Math.floor((nowMs - startedAt) / 1000));
            if (expiresAtMs !== null) {
              const rem = Math.max(0, Math.ceil((expiresAtMs - nowMs) / 1000));
              setRemainingSeconds(rem);
              if (rem <= 30 && rem > 0) {
                setSessionWarning(`Session ends in ${rem} seconds.`);
              }
            }
          }, 1000);

          devLog("session_ready", {
            sessionId: parsed.session_id,
            protocolVersion: parsed.protocol_version ?? null,
            audioFraming: parsed.audio_framing ?? null,
            interruptionEnabled: parsed.interruption_enabled ?? false,
            setupMs:
              timingsRef.current.connectClickedAt !== null
                ? Number(
                    (
                      performance.now() - timingsRef.current.connectClickedAt
                    ).toFixed(2),
                  )
                : null,
            audioInRate: parsed.audio_in_sample_rate,
            audioOutRate: parsed.audio_out_sample_rate,
          });
          break;
        }
        case "playback_pause": {
          if (parsed.session_id !== activeSessionIdRef.current) return;
          const genId = parsed.generation_id;
          const candId = parsed.candidate_id;
          if (typeof genId === "number" && genId > 0) {
            const result = playbackRef.current?.pauseGeneration(genId, candId);
            if (result?.applied && socket.readyState === WebSocket.OPEN) {
              try {
                socket.send(
                  JSON.stringify({
                    type: "playback_paused",
                    generation_id: genId,
                    candidate_id: candId,
                  }),
                );
              } catch {
                // Ignore send failures during disconnect.
              }
            }
            devLog("playback_paused", {
              generationId: genId,
              candidateId: candId ?? null,
              retainedSamples: result?.retainedSamples ?? 0,
              stoppedNodes: result?.stoppedNodes ?? 0,
            });
          }
          break;
        }
        case "playback_resume": {
          if (parsed.session_id !== activeSessionIdRef.current) return;
          const genId = parsed.generation_id;
          const candId = parsed.candidate_id;
          if (typeof genId === "number" && genId > 0) {
            const result = playbackRef.current?.resumeGeneration(genId, candId);
            if (result?.applied && socket.readyState === WebSocket.OPEN) {
              try {
                socket.send(
                  JSON.stringify({
                    type: "playback_resumed",
                    generation_id: genId,
                    candidate_id: candId,
                  }),
                );
              } catch {
                // Ignore send failures during disconnect.
              }
            }
            devLog("playback_resumed", {
              generationId: genId,
              candidateId: candId ?? null,
              resumedSamples: result?.resumedSamples ?? 0,
              scheduledNodes: result?.scheduledNodes ?? 0,
            });
          }
          break;
        }
        case "interruption": {
          if (parsed.session_id !== activeSessionIdRef.current) return;
          const receivedAt = performance.now();
          const genId = parsed.generation_id;
          const candId = parsed.candidate_id;
          devLog("interruption_event_received", {
            sessionId: parsed.session_id,
            turnId: parsed.turn_id ?? null,
            cancelledGenerationId: genId ?? null,
            reason: parsed.reason ?? "user_speech",
          });
          const clearStartedAt = performance.now();
          devLog("playback_clear_started", {
            cancelledGenerationId: genId ?? null,
          });
          if (typeof genId === "number" && genId > 0) {
            const result = playbackRef.current?.handleInterruption(genId);
            if (socket.readyState === WebSocket.OPEN) {
              try {
                socket.send(
                  JSON.stringify({
                    type: "playback_cleared",
                    generation_id: genId,
                    candidate_id: candId,
                  }),
                );
              } catch {
                // Ignore send failures during disconnect.
              }
            }
            const clearMs = Number(
              (performance.now() - clearStartedAt).toFixed(2),
            );
            const receiptToClearMs = Number(
              (performance.now() - receivedAt).toFixed(2),
            );
            devLog("playback_clear_completed", {
              sessionId: parsed.session_id,
              turnId: parsed.turn_id ?? null,
              cancelledGenerationId: genId,
              reason: parsed.reason ?? "user_speech",
              scheduledDurationBeforeClearMs: Number(
                (
                  (result?.scheduledDurationSecondsBeforeClear ?? 0) * 1000
                ).toFixed(2),
              ),
              stoppedNodeCount: result?.clearedNodes ?? 0,
              staleFramesRejected:
                playbackRef.current?.staleFramesRejected ?? 0,
              clearDurationMs: clearMs,
              receiptToClearMs,
            });
          } else {
            playbackRef.current?.clearPlayback();
            devLog("playback_clear_completed", {
              sessionId: parsed.session_id,
              cancelledGenerationId: null,
              clearDurationMs: Number(
                (performance.now() - clearStartedAt).toFixed(2),
              ),
            });
          }
          setTranscripts((prev) =>
            markTranscriptInterrupted(
              prev,
              parsed.session_id,
              genId,
              parsed.reason,
            ),
          );
          if (parsed.reason === "stop_command") {
            setIsProcessing(false);
          }
          break;
        }
        case "transcript": {
          if (parsed.session_id !== activeSessionIdRef.current) return;
          if (parsed.role === "user" && parsed.is_final) {
            setIsProcessing(true);
          } else if (parsed.role === "assistant") {
            setIsProcessing(false);
          }
          setTranscripts((prev) => applyTranscriptEvent(prev, parsed));
          break;
        }
        case "turn_started": {
          if (parsed.session_id !== activeSessionIdRef.current) return;
          setIsProcessing(false);
          break;
        }
        case "knowledge_sources": {
          if (parsed.session_id !== activeSessionIdRef.current) return;
          if (typeof parsed.generation_id === "number") {
            const genId = parsed.generation_id;
            setKnowledgeByGeneration((prev) => ({
              ...prev,
              [genId]: parsed,
            }));
          }
          setKnowledgeByTurn((prev) =>
            applyKnowledgeSourcesByTurn(prev, parsed, activeSessionIdRef.current),
          );
          break;
        }
        case "tool_started":
        case "tool_completed":
        case "tool_failed":
        case "confirmation_required":
        case "confirmation_resolved": {
          setToolsByGeneration((prev) =>
            applyToolExecutionEvent(prev, parsed, activeSessionIdRef.current),
          );
          setToolsByTurn((prev) =>
            applyToolExecutionByTurn(prev, parsed, activeSessionIdRef.current),
          );
          break;
        }
        case "turn_completed": {
          if (parsed.session_id !== activeSessionIdRef.current) return;
          setIsProcessing(false);
          if (typeof parsed.generation_id === "number") {
            playbackRef.current?.markGenerationEndReceived(
              parsed.generation_id,
            );
          }
          // Do NOT force isSpeaking=false here; playback finishes when the last
          // scheduled AudioBufferSourceNode fires `onended`.
          devLog("turn_completed", {
            sessionId: parsed.session_id,
            turnId: parsed.turn_id ?? null,
            generationId: parsed.generation_id ?? null,
            queuedPlaybackSeconds: Number(
              (playbackRef.current?.queuedDurationSeconds ?? 0).toFixed(3),
            ),
          });
          break;
        }
        case "provider_status": {
          if (parsed.component === "stt") {
            setSttProviderStatus((prev) =>
              applyProviderStatusEvent(prev, parsed, activeSessionIdRef.current),
            );
          } else {
            setProviderStatus((prev) =>
              applyProviderStatusEvent(prev, parsed, activeSessionIdRef.current),
            );
          }
          if (parsed.status === "unavailable") {
            setIsProcessing(false);
          }
          break;
        }
        case "session_duration_warning": {
          setRemainingSeconds(parsed.remaining_seconds);
          setSessionWarning(
            `Session ends in ${parsed.remaining_seconds} seconds.`,
          );
          break;
        }
        case "error": {
          receivedTerminalError = true;
          const message = mapErrorCodeToMessage(parsed.code, parsed.message);
          devLog("server_error", { code: parsed.code });
          releaseResources({ nextState: "error", error: message });
          break;
        }
        case "session_end": {
          devLog("session_end", {
            reason: parsed.reason,
            historyStatus: parsed.history_status ?? null,
          });
          const endedSessionId =
            parsed.session_id || activeSessionIdRef.current || null;
          if (endedSessionId) {
            setLastSessionId(endedSessionId);
          }
          if (parsed.history_status === "disabled") {
            cancelHistoryPolling();
            setHistoryStatus("disabled");
          } else if (parsed.history_status === "unavailable") {
            cancelHistoryPolling();
            setHistoryStatus("failed");
          } else if (endedSessionId && parsed.history_status === "pending") {
            startHistoryPolling(endedSessionId);
          }
          if (parsed.reason === "timeout" || parsed.reason === "max_duration_reached") {
            receivedTerminalError = true;
            setRemainingSeconds(0);
            setSessionWarning(null);
            releaseResources({
              nextState: "error",
              error: mapErrorCodeToMessage("session_timeout"),
            });
          } else if (parsed.reason === "idle_timeout") {
            receivedTerminalError = true;
            releaseResources({
              nextState: "error",
              error: mapErrorCodeToMessage("idle_timeout"),
            });
          } else if (!receivedTerminalError) {
            releaseResources({ nextState: "idle" });
          }
          break;
        }
      }
    };

    socket.onerror = () => {
      if (isStale()) return;
      if (connectionStateRef.current === "closing") return;
      receivedTerminalError = true;
      releaseResources({
        nextState: "error",
        error: "WebSocket connection failed. Please check that the voice server is running.",
      });
    };

    socket.onclose = (event: CloseEvent) => {
      if (isStale()) return;
      if (receivedTerminalError) return;
      if (connectionStateRef.current === "closing" || event.code === 1000) {
        releaseResources({ nextState: "idle" });
      } else {
        const message =
          event.code === 1013
            ? mapErrorCodeToMessage("server_busy")
            : event.code === 1008
              ? mapErrorCodeToMessage("origin_rejected")
              : "Connection closed unexpectedly. Please reconnect.";
        releaseResources({ nextState: "error", error: message });
      }
    };
  }, [cancelHistoryPolling, releaseResources, setStateSafe, startHistoryPolling]);

  // Terminate active session immediately on sign-out or when switching agents.
  const prevAgentIdRef = useRef<string | null>(agentId);
  useEffect(() => {
    const agentChanged = prevAgentIdRef.current !== agentId;
    prevAgentIdRef.current = agentId;
    if (agentChanged) {
      setKnowledgeByGeneration({});
      setToolsByGeneration({});
      setKnowledgeByTurn({});
      setToolsByTurn({});
      setTranscripts([]);
      setProviderStatus(null);
    }
    if (agentChanged || !accessToken) {
      cancelHistoryPolling();
      setHistoryStatus("none");
    }
    const state = connectionStateRef.current;
    if (
      (agentChanged || !accessToken) &&
      state !== "idle" &&
      state !== "error"
    ) {
      releaseResources({ nextState: "idle" });
    }
  }, [agentId, accessToken, cancelHistoryPolling, releaseResources]);

  // Clean up on unmount and page navigation.
  useEffect(() => {
    const handlePageHide = () => {
      cancelHistoryPolling();
      releaseResources({ nextState: "idle" });
    };
    window.addEventListener("pagehide", handlePageHide);
    return () => {
      window.removeEventListener("pagehide", handlePageHide);
      cancelHistoryPolling();
      releaseResources();
    };
  }, [cancelHistoryPolling, releaseResources]);

  const isListening = connectionState === "ready" && !isMuted;

  return {
    connectionState,
    isMuted,
    isListening,
    isProcessing,
    isSpeaking,
    transcripts,
    knowledgeByGeneration,
    toolsByGeneration,
    knowledgeByTurn,
    toolsByTurn,
    providerStatus,
    sttProviderStatus,
    audioDiagnostics,
    errorMessage,
    sessionId,
    lastSessionId,
    historyStatus,
    elapsedSeconds,
    remainingSeconds,
    sessionWarning,
    connect,
    disconnect,
    toggleMute,
  };
}
