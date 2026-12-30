export const PROTOCOL_VERSION = "1.3.2";
export const AUDIO_FRAMING = "gen_id_u32_be_pcm16";
export const AUDIO_HEADER_BYTES = 4;
export const AUDIO_IN_SAMPLE_RATE = 16000;
export const AUDIO_OUT_SAMPLE_RATE = 24000;
export const PCM_FRAME_SAMPLES = 320; // 20 ms at 16 kHz
export const PCM_FRAME_BYTES = PCM_FRAME_SAMPLES * 2; // 640 bytes (PCM16 LE mono)

// Bounded outbound backpressure policy (~1 second of 20 ms PCM frames).
export const MAX_WS_BUFFERED_BYTES = PCM_FRAME_BYTES * 50; // 32,000 bytes
// Separate cold-start deadlines: handshake allows Render Free spin-up,
// session_ready allows first-call Python/Pipecat/Silero initialization.
export const WS_HANDSHAKE_TIMEOUT_MS = 60_000;
export const SESSION_READY_TIMEOUT_MS = 30_000;
export const GRACEFUL_DISCONNECT_TIMEOUT_MS = 2_000;

export type ConnectionState =
  | "idle"
  | "requesting_microphone"
  | "connecting"
  | "initializing"
  | "ready"
  | "closing"
  | "error";

export interface TimerAdapter<T = ReturnType<typeof setTimeout>> {
  setTimeout: (cb: () => void, ms: number) => T;
  clearTimeout: (handle: T) => void;
}

/**
 * Token-scoped connection deadline controller shared by useVoiceSession and tests.
 * Prevents stale timers or late callbacks from terminating or reviving a session.
 */
export function createConnectionLifecycle<T = ReturnType<typeof setTimeout>>(
  timers: TimerAdapter<T>,
  callbacks: {
    onStateChange: (next: ConnectionState) => void;
    onTimeout: (phase: "handshake" | "session_ready", message: string) => void;
  },
  options?: {
    handshakeTimeoutMs?: number;
    sessionReadyTimeoutMs?: number;
  },
) {
  const handshakeMs = options?.handshakeTimeoutMs ?? WS_HANDSHAKE_TIMEOUT_MS;
  const readyMs = options?.sessionReadyTimeoutMs ?? SESSION_READY_TIMEOUT_MS;
  let token = 0;
  let state: ConnectionState = "idle";
  let handshakeTimer: T | null = null;
  let readyTimer: T | null = null;

  const clearTimers = () => {
    if (handshakeTimer !== null) {
      timers.clearTimeout(handshakeTimer);
      handshakeTimer = null;
    }
    if (readyTimer !== null) {
      timers.clearTimeout(readyTimer);
      readyTimer = null;
    }
  };

  const setState = (next: ConnectionState) => {
    state = next;
    callbacks.onStateChange(next);
  };

  return {
    get state() {
      return state;
    },
    get token() {
      return token;
    },
    isStale(expectedToken: number) {
      return expectedToken !== token;
    },
    beginHandshake(): number {
      clearTimers();
      token += 1;
      const attempt = token;
      setState("connecting");
      handshakeTimer = timers.setTimeout(() => {
        if (attempt !== token || state !== "connecting") return;
        clearTimers();
        token += 1;
        setState("error");
        callbacks.onTimeout(
          "handshake",
          "Connection timed out while waiting for the voice server. Please try again.",
        );
      }, handshakeMs);
      return attempt;
    },
    handleSocketOpen(attempt: number): boolean {
      if (attempt !== token || state !== "connecting") return false;
      if (handshakeTimer !== null) {
        timers.clearTimeout(handshakeTimer);
        handshakeTimer = null;
      }
      setState("initializing");
      readyTimer = timers.setTimeout(() => {
        if (attempt !== token || state !== "initializing") return;
        clearTimers();
        token += 1;
        setState("error");
        callbacks.onTimeout(
          "session_ready",
          "The voice engine took too long to initialize. Please try again.",
        );
      }, readyMs);
      return true;
    },
    handleSessionReady(attempt: number): boolean {
      if (attempt !== token || (state !== "connecting" && state !== "initializing")) {
        return false;
      }
      clearTimers();
      setState("ready");
      return true;
    },
    cancel(nextState?: ConnectionState) {
      clearTimers();
      token += 1;
      if (nextState !== undefined) {
        setState(nextState);
      }
    },
    clearTimers,
  };
}

export interface SessionReadyEvent {
  type: "session_ready";
  session_id: string;
  protocol_version?: string;
  audio_framing?: string;
  audio_in_sample_rate?: number;
  audio_out_sample_rate?: number;
  interruption_enabled?: boolean;
  turnsense_enabled?: boolean;
  smart_turn_enabled?: boolean;
  agent_id?: string;
  agent_name?: string;
  voice_id?: string;
  max_duration_seconds?: number;
  session_expires_at_ms?: number;
}

export interface SessionDurationWarningEvent {
  type: "session_duration_warning";
  session_id: string;
  remaining_seconds: number;
}

export interface TranscriptEvent {
  type: "transcript";
  session_id: string;
  turn_id?: number;
  generation_id?: number;
  role: "user" | "assistant";
  text: string;
  is_final: boolean;
}

export interface TurnStartedEvent {
  type: "turn_started";
  session_id: string;
  turn_id?: number;
  generation_id?: number;
}

export interface TurnCompletedEvent {
  type: "turn_completed";
  session_id: string;
  turn_id?: number;
  generation_id?: number;
}

export interface InterruptionEvent {
  type: "interruption";
  session_id: string;
  turn_id?: number;
  generation_id?: number;
  candidate_id?: number;
  reason?: string;
}

export interface PlaybackPauseEvent {
  type: "playback_pause";
  session_id: string;
  turn_id?: number;
  generation_id?: number;
  candidate_id?: number;
  reason?: string;
}

export interface PlaybackResumeEvent {
  type: "playback_resume";
  session_id: string;
  turn_id?: number;
  generation_id?: number;
  candidate_id?: number;
  reason?: string;
}

export interface ProviderStatusEvent {
  type: "provider_status";
  session_id: string;
  component?: "llm" | "stt";
  turn_id?: number;
  generation_id?: number;
  provider: string;
  model: string;
  status: "active" | "fallback" | "unavailable";
  fallback_active: boolean;
  reason?: string | null;
  recoverable?: boolean;
}

export interface ServerErrorEvent {
  type: "error";
  session_id: string;
  code: string;
  message: string;
  retryable?: boolean;
}

export type EvidenceStatus =
  | "sufficient"
  | "weak"
  | "insufficient"
  | "skipped"
  | "unavailable";

export interface KnowledgeSource {
  source_id: string;
  document_id: string;
  document_title: string;
  page_start: number | null;
  page_end: number | null;
  section_title: string | null;
  excerpt: string;
  chunk_type: string;
  chunk_index?: number | null;
  verified?: boolean;
}

export interface KnowledgeSourcesEvent {
  type: "knowledge_sources";
  session_id: string;
  turn_id?: number;
  generation_id?: number;
  source_generation_id?: number;
  continuation_generation_id?: number;
  evidence_status: EvidenceStatus;
  source_count: number;
  duration_ms?: number;
  sources: KnowledgeSource[];
}

export interface AvailabilitySlot {
  slot_id: string;
  date: string;
  start_time: string;
  end_time?: string;
  doctor: string;
  service: string;
}

export interface BookingCardDetails {
  booking_reference?: string | null;
  patient_name?: string;
  service_name?: string;
  provider_name?: string;
  local_date?: string;
  local_time?: string;
  end_time?: string;
  status?: string;
}

export interface ToolExecutionEvent {
  type:
    | "tool_started"
    | "tool_completed"
    | "tool_failed"
    | "confirmation_required"
    | "confirmation_resolved";
  session_id: string;
  turn_id?: number;
  generation_id?: number;
  source_generation_id?: number;
  continuation_generation_id?: number;
  tool_call_id?: string;
  tool_name?: string;
  tool_display_name: string;
  status: string;
  duration_ms?: number;
  summary?: string;
  booking_reference?: string | null;
  confirmation_state?: string;
  confirmation?: {
    confirmation_id?: string;
    proposal_revision?: number;
    action_type?: string;
    patient_name?: string;
    service_name?: string;
    provider_name?: string;
    local_date?: string;
    local_time?: string;
    end_time?: string;
    booking_reference?: string | null;
  };
  booking?: BookingCardDetails;
  slots?: AvailabilitySlot[];
}

export interface SessionEndEvent {
  type: "session_end";
  session_id: string;
  reason: string;
  history_status?: "pending" | "disabled" | "unavailable";
}

export type ServerEvent =
  | SessionReadyEvent
  | TranscriptEvent
  | TurnStartedEvent
  | TurnCompletedEvent
  | PlaybackPauseEvent
  | PlaybackResumeEvent
  | InterruptionEvent
  | KnowledgeSourcesEvent
  | ToolExecutionEvent
  | ProviderStatusEvent
  | SessionDurationWarningEvent
  | ServerErrorEvent
  | SessionEndEvent;

export interface TranscriptEntry {
  key: string;
  sessionId: string;
  turnId: number | null;
  generationId?: number | null;
  role: "user" | "assistant";
  text: string;
  isFinal: boolean;
  isInterrupted?: boolean;
}

const ALLOWED_PROTOCOLS = new Set(["http:", "https:", "ws:", "wss:"]);

/**
 * Normalize a backend base URL (http/https/ws/wss) into a single `/ws` WebSocket URL.
 * Rejects invalid protocols, embedded credentials, and mixed-content `ws://` on `https://` pages.
 */
export function normalizeWebSocketUrl(
  rawUrl: string,
  pageProtocol?: string,
): string {
  const trimmed = rawUrl.trim();
  if (!trimmed) {
    throw new Error("Backend URL is empty.");
  }

  let parsed: URL;
  try {
    parsed = new URL(trimmed);
  } catch {
    throw new Error("Backend URL is not a valid URL.");
  }

  if (!ALLOWED_PROTOCOLS.has(parsed.protocol)) {
    throw new Error(`Unsupported backend URL protocol: ${parsed.protocol}`);
  }
  if (parsed.username || parsed.password) {
    throw new Error("Backend URL must not include embedded credentials.");
  }

  if (parsed.protocol === "http:") {
    parsed.protocol = "ws:";
  } else if (parsed.protocol === "https:") {
    parsed.protocol = "wss:";
  }

  if (pageProtocol === "https:" && parsed.protocol === "ws:") {
    throw new Error(
      "Insecure ws:// backend URL cannot be used from an https:// page.",
    );
  }

  // Strip trailing slashes and append /ws exactly once.
  const cleanPath = parsed.pathname.replace(/\/+$/, "");
  parsed.pathname = cleanPath.endsWith("/ws") ? cleanPath : `${cleanPath}/ws`;
  parsed.hash = "";

  return parsed.toString();
}

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** Validate and parse an inbound JSON control event from the backend. */
export function parseServerEvent(raw: string): ServerEvent | null {
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch {
    return null;
  }

  if (!isObject(parsed) || typeof parsed.type !== "string") {
    return null;
  }
  if (typeof parsed.session_id !== "string") {
    return null;
  }

  const turnId = typeof parsed.turn_id === "number" ? parsed.turn_id : undefined;
  const generationId =
    typeof parsed.generation_id === "number" ? parsed.generation_id : undefined;
  const sourceGenerationId =
    typeof parsed.source_generation_id === "number"
      ? parsed.source_generation_id
      : undefined;
  const continuationGenerationId =
    typeof parsed.continuation_generation_id === "number"
      ? parsed.continuation_generation_id
      : undefined;

  switch (parsed.type) {
    case "session_ready":
      return {
        type: "session_ready",
        session_id: parsed.session_id,
        protocol_version:
          typeof parsed.protocol_version === "string"
            ? parsed.protocol_version
            : undefined,
        audio_framing:
          typeof parsed.audio_framing === "string"
            ? parsed.audio_framing
            : undefined,
        audio_in_sample_rate:
          typeof parsed.audio_in_sample_rate === "number"
            ? parsed.audio_in_sample_rate
            : undefined,
        audio_out_sample_rate:
          typeof parsed.audio_out_sample_rate === "number"
            ? parsed.audio_out_sample_rate
            : undefined,
        interruption_enabled:
          typeof parsed.interruption_enabled === "boolean"
            ? parsed.interruption_enabled
            : undefined,
        turnsense_enabled:
          typeof parsed.turnsense_enabled === "boolean"
            ? parsed.turnsense_enabled
            : undefined,
        smart_turn_enabled:
          typeof parsed.smart_turn_enabled === "boolean"
            ? parsed.smart_turn_enabled
            : undefined,
        agent_id:
          typeof parsed.agent_id === "string" ? parsed.agent_id : undefined,
        agent_name:
          typeof parsed.agent_name === "string" ? parsed.agent_name : undefined,
        voice_id:
          typeof parsed.voice_id === "string" ? parsed.voice_id : undefined,
        max_duration_seconds:
          typeof parsed.max_duration_seconds === "number"
            ? parsed.max_duration_seconds
            : undefined,
        session_expires_at_ms:
          typeof parsed.session_expires_at_ms === "number"
            ? parsed.session_expires_at_ms
            : undefined,
      };
    case "session_duration_warning":
      return {
        type: "session_duration_warning",
        session_id: parsed.session_id,
        remaining_seconds:
          typeof parsed.remaining_seconds === "number"
            ? parsed.remaining_seconds
            : 30,
      };
    case "transcript": {
      if (
        (parsed.role !== "user" && parsed.role !== "assistant") ||
        typeof parsed.text !== "string" ||
        typeof parsed.is_final !== "boolean"
      ) {
        return null;
      }
      return {
        type: "transcript",
        session_id: parsed.session_id,
        turn_id: turnId,
        generation_id: generationId,
        role: parsed.role,
        text: parsed.text,
        is_final: parsed.is_final,
      };
    }
    case "turn_started":
      return {
        type: "turn_started",
        session_id: parsed.session_id,
        turn_id: turnId,
        generation_id: generationId,
      };
    case "turn_completed":
      return {
        type: "turn_completed",
        session_id: parsed.session_id,
        turn_id: turnId,
        generation_id: generationId,
      };
    case "playback_pause": {
      const candidateId =
        typeof parsed.candidate_id === "number" ? parsed.candidate_id : undefined;
      return {
        type: "playback_pause",
        session_id: parsed.session_id,
        turn_id: turnId,
        generation_id: generationId,
        candidate_id: candidateId,
        reason: typeof parsed.reason === "string" ? parsed.reason : undefined,
      };
    }
    case "playback_resume": {
      const candidateId =
        typeof parsed.candidate_id === "number" ? parsed.candidate_id : undefined;
      return {
        type: "playback_resume",
        session_id: parsed.session_id,
        turn_id: turnId,
        generation_id: generationId,
        candidate_id: candidateId,
        reason: typeof parsed.reason === "string" ? parsed.reason : undefined,
      };
    }
    case "interruption": {
      const candidateId =
        typeof parsed.candidate_id === "number" ? parsed.candidate_id : undefined;
      return {
        type: "interruption",
        session_id: parsed.session_id,
        turn_id: turnId,
        generation_id: generationId,
        candidate_id: candidateId,
        reason: typeof parsed.reason === "string" ? parsed.reason : undefined,
      };
    }
    case "knowledge_sources": {
      const validStatuses = new Set([
        "sufficient",
        "weak",
        "insufficient",
        "skipped",
        "unavailable",
      ]);
      const status =
        typeof parsed.evidence_status === "string" &&
        validStatuses.has(parsed.evidence_status)
          ? (parsed.evidence_status as EvidenceStatus)
          : "unavailable";
      const rawSources = Array.isArray(parsed.sources) ? parsed.sources : [];
      const sources: KnowledgeSource[] = [];
      for (const item of rawSources) {
        if (!isObject(item)) continue;
        if (
          typeof item.document_id !== "string" ||
          typeof item.document_title !== "string" ||
          typeof item.excerpt !== "string"
        ) {
          continue;
        }
        sources.push({
          source_id: typeof item.source_id === "string" ? item.source_id : "",
          document_id: item.document_id,
          document_title: item.document_title,
          page_start: typeof item.page_start === "number" ? item.page_start : null,
          page_end: typeof item.page_end === "number" ? item.page_end : null,
          section_title:
            typeof item.section_title === "string" ? item.section_title : null,
          excerpt: item.excerpt,
          chunk_type: typeof item.chunk_type === "string" ? item.chunk_type : "text",
          chunk_index:
            typeof item.chunk_index === "number" ? item.chunk_index : null,
          verified: typeof item.verified === "boolean" ? item.verified : false,
        });
      }
      return {
        type: "knowledge_sources",
        session_id: parsed.session_id,
        turn_id: turnId,
        generation_id: generationId,
        source_generation_id: sourceGenerationId,
        continuation_generation_id: continuationGenerationId,
        evidence_status: status,
        source_count:
          typeof parsed.source_count === "number"
            ? parsed.source_count
            : sources.length,
        duration_ms:
          typeof parsed.duration_ms === "number"
            ? parsed.duration_ms
            : undefined,
        sources,
      };
    }
    case "tool_started":
    case "tool_completed":
    case "tool_failed":
    case "confirmation_required":
    case "confirmation_resolved": {
      if (typeof parsed.tool_display_name !== "string") {
        return null;
      }
      const rawCfm = isObject(parsed.confirmation)
        ? parsed.confirmation
        : undefined;
      const rawBooking = isObject(parsed.booking) ? parsed.booking : undefined;
      const slots: AvailabilitySlot[] = [];
      if (Array.isArray(parsed.slots)) {
        for (const s of parsed.slots) {
          if (
            isObject(s) &&
            typeof s.slot_id === "string" &&
            typeof s.date === "string" &&
            typeof s.start_time === "string" &&
            typeof s.doctor === "string" &&
            typeof s.service === "string"
          ) {
            slots.push({
              slot_id: s.slot_id,
              date: s.date,
              start_time: s.start_time,
              end_time: typeof s.end_time === "string" ? s.end_time : undefined,
              doctor: s.doctor,
              service: s.service,
            });
          }
        }
      }
      return {
        type: parsed.type,
        session_id: parsed.session_id,
        turn_id: turnId,
        generation_id: generationId,
        source_generation_id: sourceGenerationId,
        continuation_generation_id: continuationGenerationId,
        tool_call_id:
          typeof parsed.tool_call_id === "string"
            ? parsed.tool_call_id
            : undefined,
        tool_name:
          typeof parsed.tool_name === "string" ? parsed.tool_name : undefined,
        tool_display_name: parsed.tool_display_name,
        status: typeof parsed.status === "string" ? parsed.status : "running",
        duration_ms:
          typeof parsed.duration_ms === "number"
            ? parsed.duration_ms
            : undefined,
        summary:
          typeof parsed.summary === "string" ? parsed.summary : undefined,
        booking_reference:
          typeof parsed.booking_reference === "string"
            ? parsed.booking_reference
            : null,
        confirmation_state:
          typeof parsed.confirmation_state === "string"
            ? parsed.confirmation_state
            : undefined,
        confirmation: rawCfm
          ? {
              confirmation_id:
                typeof rawCfm.confirmation_id === "string"
                  ? rawCfm.confirmation_id
                  : undefined,
              proposal_revision:
                typeof rawCfm.proposal_revision === "number"
                  ? rawCfm.proposal_revision
                  : undefined,
              action_type:
                typeof rawCfm.action_type === "string"
                  ? rawCfm.action_type
                  : undefined,
              patient_name:
                typeof rawCfm.patient_name === "string"
                  ? rawCfm.patient_name
                  : undefined,
              service_name:
                typeof rawCfm.service_name === "string"
                  ? rawCfm.service_name
                  : undefined,
              provider_name:
                typeof rawCfm.provider_name === "string"
                  ? rawCfm.provider_name
                  : undefined,
              local_date:
                typeof rawCfm.local_date === "string"
                  ? rawCfm.local_date
                  : undefined,
              local_time:
                typeof rawCfm.local_time === "string"
                  ? rawCfm.local_time
                  : undefined,
              end_time:
                typeof rawCfm.end_time === "string"
                  ? rawCfm.end_time
                  : undefined,
              booking_reference:
                typeof rawCfm.booking_reference === "string"
                  ? rawCfm.booking_reference
                  : null,
            }
          : undefined,
        booking: rawBooking
          ? {
              booking_reference:
                typeof rawBooking.booking_reference === "string"
                  ? rawBooking.booking_reference
                  : null,
              patient_name:
                typeof rawBooking.patient_name === "string"
                  ? rawBooking.patient_name
                  : undefined,
              service_name:
                typeof rawBooking.service_name === "string"
                  ? rawBooking.service_name
                  : undefined,
              provider_name:
                typeof rawBooking.provider_name === "string"
                  ? rawBooking.provider_name
                  : undefined,
              local_date:
                typeof rawBooking.local_date === "string"
                  ? rawBooking.local_date
                  : undefined,
              local_time:
                typeof rawBooking.local_time === "string"
                  ? rawBooking.local_time
                  : undefined,
              end_time:
                typeof rawBooking.end_time === "string"
                  ? rawBooking.end_time
                  : undefined,
              status:
                typeof rawBooking.status === "string"
                  ? rawBooking.status
                  : undefined,
            }
          : undefined,
        slots: slots.length > 0 ? slots : undefined,
      };
    }
    case "provider_status": {
      if (typeof parsed.provider !== "string" || typeof parsed.model !== "string") {
        return null;
      }
      const rawStatus = parsed.status;
      if (rawStatus !== "active" && rawStatus !== "fallback" && rawStatus !== "unavailable") {
        return null;
      }
      return {
        type: "provider_status",
        session_id: parsed.session_id,
        turn_id: turnId,
        generation_id: generationId,
        provider: parsed.provider,
        model: parsed.model,
        status: rawStatus,
        fallback_active: Boolean(parsed.fallback_active),
        reason: typeof parsed.reason === "string" ? parsed.reason : null,
        recoverable: typeof parsed.recoverable === "boolean" ? parsed.recoverable : undefined,
      };
    }
    case "error": {
      if (typeof parsed.code !== "string" || typeof parsed.message !== "string") {
        return null;
      }
      return {
        type: "error",
        session_id: parsed.session_id,
        code: parsed.code,
        message: parsed.message,
        retryable:
          typeof parsed.retryable === "boolean" ? parsed.retryable : undefined,
      };
    }
    case "session_end": {
      if (typeof parsed.reason !== "string") {
        return null;
      }
      const rawHistory = parsed.history_status;
      const history_status =
        rawHistory === "pending" ||
        rawHistory === "disabled" ||
        rawHistory === "unavailable"
          ? rawHistory
          : undefined;
      return {
        type: "session_end",
        session_id: parsed.session_id,
        reason: parsed.reason,
        history_status,
      };
    }
    default:
      return null;
  }
}

/**
 * Merge a validated transcript event into the UI list without duplicates.
 * - User interim/final events overwrite the same `(session, turn, role)` entry.
 * - Assistant interim events append streamed deltas; final event replaces with authoritative text.
 */
export function applyTranscriptEvent(
  entries: TranscriptEntry[],
  event: TranscriptEvent,
): TranscriptEntry[] {
  const turnId = event.turn_id ?? null;
  const generationId = event.generation_id ?? null;
  const key =
    event.role === "assistant" && generationId !== null
      ? `${event.session_id}:${turnId ?? "none"}:gen:${generationId}:assistant`
      : `${event.session_id}:${turnId ?? "none"}:${event.role}`;
  const index = entries.findIndex((e) => e.key === key);

  if (index === -1) {
    const text = event.text;
    if (!text.trim()) return entries;
    return [
      ...entries,
      {
        key,
        sessionId: event.session_id,
        turnId,
        generationId,
        role: event.role,
        text,
        isFinal: event.is_final,
      },
    ];
  }

  const existing = entries[index];
  // Never regress a finalized or interrupted entry with late updates.
  if (existing.isInterrupted) {
    return entries;
  }
  if (existing.isFinal && !event.is_final) {
    return entries;
  }

  let nextText: string;
  if (event.role === "assistant" && !event.is_final) {
    nextText = existing.text + event.text;
  } else {
    nextText = event.text;
  }

  if (nextText === existing.text && event.is_final === existing.isFinal) {
    return entries;
  }

  const updated = entries.slice();
  updated[index] = {
    ...existing,
    text: nextText,
    isFinal: event.is_final || existing.isFinal,
  };
  return updated;
}

/**
 * Merge a validated tool execution or confirmation event into generation-scoped state.
 * Rejects events from other sessions, missing generation IDs, and deduplicates by tool_call_id.
 */
export function applyToolExecutionEvent(
  prev: Record<number, ToolExecutionEvent[]>,
  event: ToolExecutionEvent,
  activeSessionId: string | null,
): Record<number, ToolExecutionEvent[]> {
  if (!activeSessionId || event.session_id !== activeSessionId) {
    return prev;
  }
  if (typeof event.generation_id !== "number") {
    return prev;
  }
  const genId = event.generation_id;
  const existing = prev[genId] ?? [];
  const callId = event.tool_call_id;
  const cfmId = event.confirmation?.confirmation_id;
  const idx = existing.findIndex(
    (item) =>
      (callId && item.tool_call_id === callId) ||
      (cfmId &&
        item.confirmation?.confirmation_id === cfmId &&
        item.type === event.type),
  );
  if (idx >= 0) {
    const current = existing[idx];
    // Never regress a terminal booked/declined/failed confirmation with a stale duplicate.
    if (
      current.type === "confirmation_resolved" &&
      event.type === "confirmation_resolved" &&
      current.status === event.status &&
      current.booking_reference === event.booking_reference
    ) {
      return prev;
    }
    if (
      current.type === "confirmation_resolved" &&
      event.type !== "confirmation_resolved"
    ) {
      return prev;
    }
    const nextList = existing.slice();
    nextList[idx] = event;
    return { ...prev, [genId]: nextList };
  }
  return { ...prev, [genId]: [...existing, event] };
}

/**
 * Merge a validated knowledge_sources event keyed by logical turn_id.
 * Survives generation changes between retrieval and continuation answer.
 */
export function applyKnowledgeSourcesByTurn(
  prev: Record<number, KnowledgeSourcesEvent>,
  event: KnowledgeSourcesEvent,
  activeSessionId: string | null,
): Record<number, KnowledgeSourcesEvent> {
  if (!activeSessionId || event.session_id !== activeSessionId) {
    return prev;
  }
  if (typeof event.turn_id !== "number") {
    return prev;
  }
  return { ...prev, [event.turn_id]: event };
}

/**
 * Merge a validated tool execution or confirmation event keyed by logical turn_id.
 * Deduplicates by tool_call_id / confirmation_id without regressing terminal outcomes.
 */
export function applyToolExecutionByTurn(
  prev: Record<number, ToolExecutionEvent[]>,
  event: ToolExecutionEvent,
  activeSessionId: string | null,
): Record<number, ToolExecutionEvent[]> {
  if (!activeSessionId || event.session_id !== activeSessionId) {
    return prev;
  }
  if (typeof event.turn_id !== "number") {
    return prev;
  }
  const turnId = event.turn_id;
  const existing = prev[turnId] ?? [];
  const callId = event.tool_call_id;
  const cfmId = event.confirmation?.confirmation_id;
  const idx = existing.findIndex(
    (item) =>
      (callId && item.tool_call_id === callId) ||
      (cfmId &&
        item.confirmation?.confirmation_id === cfmId &&
        item.type === event.type),
  );
  if (idx >= 0) {
    const current = existing[idx];
    if (
      current.type === "confirmation_resolved" &&
      event.type === "confirmation_resolved" &&
      current.status === event.status &&
      current.booking_reference === event.booking_reference
    ) {
      return prev;
    }
    if (
      current.type === "confirmation_resolved" &&
      event.type !== "confirmation_resolved"
    ) {
      return prev;
    }
    const nextList = existing.slice();
    nextList[idx] = event;
    return { ...prev, [turnId]: nextList };
  }
  return { ...prev, [turnId]: [...existing, event] };
}

/**
 * Select the single assistant transcript entry key that owns cards for each turn.
 * Always picks the latest assistant entry for that turn so cards stay visible
 * across ack/answer generation changes without duplicating across bubbles.
 */
export function selectTurnCardOwners(entries: TranscriptEntry[]): Set<string> {
  const ownerByTurn = new Map<number, string>();
  for (const entry of entries) {
    if (entry.role !== "assistant" || typeof entry.turnId !== "number") {
      continue;
    }
    ownerByTurn.set(entry.turnId, entry.key);
  }
  return new Set(ownerByTurn.values());
}

/** Mark an active assistant transcript entry as interrupted (or remove if unsent/superseded). */
export function markTranscriptInterrupted(
  entries: TranscriptEntry[],
  sessionId: string,
  generationId?: number,
  reason?: string,
): TranscriptEntry[] {
  let changed = false;
  const updated: TranscriptEntry[] = [];
  for (const entry of entries) {
    if (entry.sessionId !== sessionId || entry.role !== "assistant") {
      updated.push(entry);
      continue;
    }
    const matches =
      generationId !== undefined
        ? entry.generationId === generationId
        : !entry.isFinal;
    if (!matches || entry.isInterrupted) {
      updated.push(entry);
      continue;
    }
    changed = true;
    // Superseded unsent interim acknowledgements should disappear rather than staying live.
    if (reason === "superseded" && !entry.isFinal) {
      continue;
    }
    updated.push({
      ...entry,
      isFinal: true,
      isInterrupted: true,
    });
  }
  return changed ? updated : entries;
}

/** Return the next provider status only when it belongs to the active session and is not stale. */
export function applyProviderStatusEvent(
  prev: ProviderStatusEvent | null,
  event: ProviderStatusEvent,
  activeSessionId: string | null,
): ProviderStatusEvent | null {
  if (!activeSessionId || event.session_id !== activeSessionId) {
    return prev;
  }
  if (
    prev &&
    prev.component !== undefined &&
    event.component !== undefined &&
    prev.component !== event.component
  ) {
    return prev;
  }
  if (
    prev &&
    prev.session_id === event.session_id &&
    typeof prev.generation_id === "number" &&
    typeof event.generation_id === "number" &&
    event.generation_id < prev.generation_id
  ) {
    return prev;
  }
  return event;
}

/** Map backend error codes to safe, actionable user-facing messages. */
export function mapErrorCodeToMessage(
  code: string,
  fallbackMessage?: string,
): string {
  switch (code) {
    case "server_busy":
      return "Another voice session is already active. Please try again in a moment.";
    case "provider_unavailable":
      return "The voice service is temporarily unavailable. Please try again later.";
    case "provider_authentication_failed":
      return "The voice service could not authenticate. Please contact support.";
    case "provider_rate_limited":
      return "The voice service is temporarily rate limited. Please try again shortly.";
    case "provider_timeout":
      return "The voice service timed out. Please reconnect and try again.";
    case "stt_unavailable":
      return "Speech recognition is temporarily unavailable. Please try again later.";
    case "llm_unavailable":
      return "The response service is temporarily unavailable. Please try again later.";
    case "tts_unavailable":
      return "Speech synthesis is temporarily unavailable. Please try again later.";
    case "invalid_audio_frame":
      return "An invalid audio frame was received. Please reconnect.";
    case "connection_lost":
      return "The voice connection was lost. Please reconnect.";
    case "server_shutting_down":
      return "The server is restarting. Please reconnect shortly.";
    case "session_timeout":
      return "Your session reached the 3-minute limit. Start a new conversation to continue.";
    case "idle_timeout":
      return "Session ended due to inactivity. Start a new conversation to continue.";
    case "pipeline_error":
    case "internal_error":
      return "A voice processing error occurred. Please reconnect.";
    case "origin_rejected":
    case "invalid_origin":
      return "Connection was rejected because this browser origin is not allowed.";
    case "protocol_mismatch":
      return "The voice server uses an incompatible audio protocol. Please refresh the page.";
    case "auth_required":
    case "invalid_token":
    case "token_expired":
      return "Your session expired. Please sign in again to start a conversation.";
    case "auth_timeout":
      return "Authentication timed out. Please try connecting again.";
    case "agent_not_found":
      return "The selected agent could not be found or you do not have access.";
    case "agent_inactive":
      return "This agent is inactive. Activate it in Agents before starting a call.";
    case "auth_unavailable":
      return "Authentication is temporarily unavailable. Please try again shortly.";
    case "database_unavailable":
      return "The agent service is temporarily unavailable. Please try again shortly.";
    default:
      return fallbackMessage || "A voice connection error occurred. Please try again.";
  }
}

export function devLog(
  event: string,
  data?: Record<string, unknown>,
): void {
  if (process.env.NODE_ENV !== "development") return;
  if (data) {
    console.info(`[AeroVoice:${event}]`, data);
  } else {
    console.info(`[AeroVoice:${event}]`);
  }
}
