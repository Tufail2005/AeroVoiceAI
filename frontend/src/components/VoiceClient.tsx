"use client";

import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import { useVoiceSession } from "@/hooks/useVoiceSession";
import type {
  ConnectionState,
  KnowledgeSourcesEvent,
  ToolExecutionEvent,
} from "@/lib/voice/protocol";

export interface VoiceClientProps {
  accessToken?: string | null;
  agentId?: string | null;
  agentName?: string | null;
  voiceId?: string | null;
  embedded?: boolean;
}

function formatDuration(seconds: number): string {
  const mins = Math.floor(seconds / 60);
  const secs = seconds % 60;
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
}

function getStatusBadge(state: ConnectionState): {
  label: string;
  colorClass: string;
} {
  switch (state) {
    case "requesting_microphone":
      return {
        label: "Requesting microphone permission…",
        colorClass: "text-yellow-400",
      };
    case "connecting":
      return { label: "Connecting to server…", colorClass: "text-yellow-400" };
    case "initializing":
      return {
        label: "Initializing voice engine…",
        colorClass: "text-yellow-400",
      };
    case "ready":
      return { label: "Connected", colorClass: "text-emerald-400" };
    case "closing":
      return { label: "Disconnecting…", colorClass: "text-gray-400" };
    case "error":
      return { label: "Connection error", colorClass: "text-red-400" };
    case "idle":
    default:
      return { label: "Ready to connect", colorClass: "text-gray-400" };
  }
}

export default function VoiceClient({
  accessToken,
  agentId,
  agentName,
  voiceId,
  embedded = false,
}: VoiceClientProps) {
  const {
    connectionState,
    isMuted,
    isListening,
    isProcessing,
    isSpeaking,
    transcripts,
    knowledgeByGeneration,
    toolsByGeneration,
    providerStatus,
    sttProviderStatus,
    audioDiagnostics,
    errorMessage,
    lastSessionId,
    historyStatus,
    elapsedSeconds,
    remainingSeconds,
    sessionWarning,
    connect,
    disconnect,
    toggleMute,
  } = useVoiceSession({ accessToken, agentId });
  const [expandedKeys, setExpandedKeys] = useState<Record<string, boolean>>({});
  const [showDiagnostics, setShowDiagnostics] = useState(false);
  const sourceKey = (genId: number) => `${agentId ?? "none"}:${genId}`;

  const toggleSources = (genId: number) => {
    const key = sourceKey(genId);
    setExpandedKeys((prev) => ({ ...prev, [key]: !prev[key] }));
  };

  const renderKnowledgeRef = (event: KnowledgeSourcesEvent, genId: number) => {
    if (event.evidence_status === "skipped") return null;
    const isExpanded = Boolean(expandedKeys[sourceKey(genId)]);
    const hasSources = event.sources.length > 0;
    const badgeText =
      event.evidence_status === "insufficient"
        ? "Insufficient evidence"
        : event.evidence_status === "unavailable"
          ? "Retrieval unavailable"
          : `Knowledge retrieved · ${event.sources.length} ${
              event.sources.length === 1 ? "ref" : "refs"
            }`;
    const badgeColor =
      event.evidence_status === "insufficient" ||
      event.evidence_status === "unavailable"
        ? "text-amber-300 border-amber-500/30 bg-amber-950/30"
        : "text-blue-300 border-blue-500/30 bg-blue-950/30";

    return (
      <div className="mt-1.5 max-w-[85%] flex flex-col gap-1.5">
        <button
          type="button"
          onClick={() => hasSources && toggleSources(genId)}
          disabled={!hasSources}
          aria-expanded={hasSources ? isExpanded : undefined}
          className={`inline-flex items-center gap-1.5 self-start rounded-full border px-2.5 py-0.5 text-[11px] font-mono transition-colors ${badgeColor} ${
            hasSources ? "hover:opacity-90 cursor-pointer" : "cursor-default"
          }`}
        >
          <span>{badgeText}</span>
          {hasSources && <span>{isExpanded ? "▾" : "▸"}</span>}
        </button>
        {hasSources && isExpanded && (
          <ul className="rounded-xl border border-gray-800 bg-gray-900/90 p-2.5 flex flex-col gap-2 text-xs">
            {event.sources.map((src, idx) => (
              <li
                key={`${genId}-${src.document_id}-${idx}`}
                className="border-b border-gray-800/70 last:border-b-0 pb-2 last:pb-0"
              >
                <p className="font-medium text-gray-200">
                  {src.document_title}
                </p>
                <p className="text-[11px] text-gray-400 font-mono">
                  {src.page_start !== null
                    ? src.page_end && src.page_end > src.page_start
                      ? `Pages ${src.page_start}–${src.page_end}`
                      : `Page ${src.page_start}`
                    : "Page N/A"}
                  {src.section_title ? ` — ${src.section_title}` : ""}
                </p>
                <p className="text-gray-300 mt-1 leading-snug">{src.excerpt}</p>
              </li>
            ))}
          </ul>
        )}
      </div>
    );
  };

  const renderToolEvents = (events: ToolExecutionEvent[]) => (
    <div className="mt-1.5 max-w-[85%] flex flex-col gap-1.5">
      {events.map((ev, idx) => {
        const isCancelReq =
          ev.type === "confirmation_required" &&
          ev.status === "cancellation_confirmation_required";
        const isConfirmReq = ev.type === "confirmation_required" && !isCancelReq;
        const isCancelled =
          ev.type === "confirmation_resolved" && ev.status === "cancelled";
        const isCancelDeclined =
          ev.type === "confirmation_resolved" &&
          ev.status === "cancellation_declined";
        const isOutcomeUnknown =
          ev.status === "outcome_unknown";
        const isFailed =
          ev.type === "tool_failed" ||
          ev.status === "failed" ||
          ev.status === "slot_conflict" ||
          ev.status === "slot_unavailable" ||
          ev.status === "authorization_failed";
        const isBooked =
          ev.type === "confirmation_resolved" && ev.status === "booked";
        const cardStyle = isCancelReq || isConfirmReq
          ? "border-amber-500/40 bg-amber-950/30 text-amber-100"
          : isFailed || isOutcomeUnknown
            ? "border-red-500/40 bg-red-950/30 text-red-100"
            : isCancelled
              ? "border-sky-500/40 bg-sky-950/30 text-sky-100"
              : isBooked || isCancelDeclined
                ? "border-emerald-500/40 bg-emerald-950/30 text-emerald-100"
                : "border-gray-700 bg-gray-900/90 text-gray-200";
        const heading = isCancelReq
          ? "Cancellation approval required"
          : isConfirmReq
            ? "Booking confirmation required"
            : isCancelled
              ? "Appointment cancelled"
              : isCancelDeclined
                ? "Appointment kept"
                : isOutcomeUnknown
                  ? "Outcome unverified"
                  : isBooked
                    ? "Appointment confirmed"
                    : ev.tool_display_name;
        return (
          <div
            key={`${ev.tool_call_id ?? ev.type}-${idx}`}
            className={`rounded-xl border px-3 py-2 text-xs font-mono flex flex-col gap-0.5 ${cardStyle}`}
          >
            <span className="font-semibold">{heading}</span>
            {ev.summary && <span className="text-[11px] opacity-90">{ev.summary}</span>}
            {ev.booking_reference && !ev.summary?.includes(ev.booking_reference) && (
              <span className={`text-[11px] ${isCancelled ? "text-sky-300" : "text-emerald-300"}`}>
                Reference: {ev.booking_reference}
              </span>
            )}
            {typeof ev.duration_ms === "number" && (
              <span className="text-[10px] opacity-65">
                Duration: {Math.round(ev.duration_ms)} ms
              </span>
            )}
          </div>
        );
      })}
    </div>
  );

  const transcriptEndRef = useRef<HTMLDivElement | null>(null);
  useEffect(() => {
    transcriptEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [transcripts]);

  const isBusyTransition =
    connectionState === "requesting_microphone" ||
    connectionState === "connecting" ||
    connectionState === "initializing" ||
    connectionState === "closing";
  const isActive =
    connectionState === "requesting_microphone" ||
    connectionState === "connecting" ||
    connectionState === "initializing" ||
    connectionState === "ready" ||
    connectionState === "closing";
  const status = getStatusBadge(connectionState);
  const assistantLabel = agentName?.trim() || "Assistant";

  const card = (
    <div className="w-full max-w-3xl bg-gray-900 border border-gray-800 rounded-2xl shadow-2xl p-6 sm:p-8 flex flex-col gap-6">
      {/* Header */}
      <header className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2 border-b border-gray-800 pb-4">
        <div>
          <h2 className="text-xl font-semibold text-white">
            {agentName ? agentName : "AeroVoiceAI"}
          </h2>
          <p className="text-xs text-gray-400 mt-1 font-mono">
            {voiceId ? `Voice: ${voiceId}` : "Real-time WebSocket voice assistant"}
          </p>
        </div>
        <div className="flex items-center gap-3 font-mono text-xs sm:text-sm">
          <span className={`${status.colorClass} flex items-center gap-1.5`}>
            <span className="inline-block h-2 w-2 rounded-full bg-current" />
            {status.label}
          </span>
          {connectionState === "ready" && (
            <span className="text-gray-400 tabular-nums border border-gray-800 rounded-md px-2 py-0.5">
              {formatDuration(elapsedSeconds)}
              {remainingSeconds !== null ? ` · ${formatDuration(remainingSeconds)} left` : ""}
            </span>
          )}
        </div>
      </header>

      {/* Activity indicators */}
      {connectionState === "ready" && (
        <div className="flex flex-wrap gap-2 text-xs font-mono">
          <span
            className={`px-3 py-1 rounded-full border ${
              isListening
                ? "border-emerald-500/60 bg-emerald-500/15 text-emerald-300"
                : "border-gray-800 bg-gray-950 text-gray-500"
            }`}
          >
            {isMuted ? "Mic muted" : "Listening"}
          </span>
          <span
            className={`px-3 py-1 rounded-full border ${
              isProcessing
                ? "border-blue-500/60 bg-blue-500/15 text-blue-300 animate-pulse"
                : "border-gray-800 bg-gray-950 text-gray-500"
            }`}
          >
            Processing
          </span>
          <span
            className={`px-3 py-1 rounded-full border ${
              isSpeaking
                ? "border-amber-500/60 bg-amber-500/15 text-amber-300 animate-pulse"
                : "border-gray-800 bg-gray-950 text-gray-500"
            }`}
          >
            Speaking
          </span>
        </div>
      )}

      {/* Optional compact live diagnostics panel */}
      {showDiagnostics && (
        <aside
          aria-label="Live session diagnostics"
          className="rounded-xl border border-gray-800 bg-gray-950/90 p-3 text-[11px] font-mono text-gray-300 grid grid-cols-2 sm:grid-cols-4 gap-2"
        >
          <div>
            <span className="text-gray-500 block">State</span>
            <span className="text-white">{connectionState}</span>
          </div>
          <div>
            <span className="text-gray-500 block">Agent</span>
            <span className="text-white truncate block">{assistantLabel}</span>
          </div>
          <div>
            <span className="text-gray-500 block">Activity</span>
            <span className="text-white">
              {isSpeaking ? "speaking" : isProcessing ? "processing" : isListening ? "listening" : "idle"}
            </span>
          </div>
          <div>
            <span className="text-gray-500 block">RAG / Tool Refs</span>
            <span className="text-white">
              {Object.keys(knowledgeByGeneration).length} / {Object.values(toolsByGeneration).flat().length}
            </span>
          </div>
          <div className="col-span-2 sm:col-span-4 border-t border-gray-800/80 pt-2 flex flex-wrap gap-x-4 gap-y-1">
            <span>
              <span className="text-gray-500">STT: </span>
              <span className="text-white">
                {sttProviderStatus && sttProviderStatus.status !== "unavailable"
                  ? `${sttProviderStatus.provider} / ${sttProviderStatus.model}${sttProviderStatus.fallback_active ? " (fallback)" : ""}`
                  : sttProviderStatus?.status === "unavailable"
                    ? "temporarily unavailable"
                    : "default"}
              </span>
            </span>
            <span>
              <span className="text-gray-500">Model: </span>
              <span className="text-white">
                {providerStatus && providerStatus.status !== "unavailable"
                  ? `${providerStatus.provider} / ${providerStatus.model}`
                  : providerStatus?.status === "unavailable"
                    ? "temporarily unavailable"
                    : "default"}
              </span>
            </span>
            {providerStatus?.fallback_active && (
              <span
                className={
                  providerStatus.status === "unavailable"
                    ? "text-red-300"
                    : "text-amber-300"
                }
              >
                {providerStatus.status === "unavailable"
                  ? "Provider unavailable (recoverable)"
                  : `Fallback active${providerStatus.reason ? ` (${providerStatus.reason})` : ""}`}
              </span>
            )}
          </div>
          {audioDiagnostics && (
            <div className="col-span-2 sm:col-span-4 border-t border-gray-800/80 pt-2 flex flex-wrap gap-x-4 gap-y-1 text-[10px] text-gray-400">
              <span>
                Rate: {audioDiagnostics.inputSampleRate ?? "?"}→{audioDiagnostics.outputSampleRate ?? "?"} Hz
              </span>
              <span>
                Frames: {audioDiagnostics.frameCount} (drop {audioDiagnostics.droppedFrames})
              </span>
              <span>
                RMS: {audioDiagnostics.rmsLevel.toFixed(3)} / Peak: {audioDiagnostics.peakLevel.toFixed(2)}
              </span>
              <span>
                Clip: {(audioDiagnostics.clippedSampleRatio * 100).toFixed(2)}% / Sil: {(audioDiagnostics.silenceRatio * 100).toFixed(0)}%
              </span>
              <span>
                Jitter max: {audioDiagnostics.frameJitterMaxMs.toFixed(1)} ms / WS buf: {audioDiagnostics.wsBufferedMax} B
              </span>
            </div>
          )}
        </aside>
      )}

      {/* Session expiration warning banner */}
      {connectionState === "ready" && sessionWarning && (
        <div
          role="status"
          className="rounded-xl border border-amber-500/40 bg-amber-950/35 px-4 py-3 text-sm text-amber-100"
        >
          {sessionWarning}
        </div>
      )}

      {/* Recoverable provider warning banner */}
      {providerStatus?.status === "unavailable" && !errorMessage && (
        <div
          role="status"
          className="rounded-xl border border-amber-500/40 bg-amber-950/35 px-4 py-3 text-sm text-amber-100"
        >
          The AI response provider is temporarily unavailable. Please wait a moment and try speaking again.
        </div>
      )}

      {/* Error banner */}
      {errorMessage && (
        <div
          role="alert"
          className="rounded-xl border border-red-500/40 bg-red-950/40 px-4 py-3 text-sm text-red-200"
        >
          {errorMessage}
        </div>
      )}

      {/* Transcript area */}
      <section
        aria-label="Conversation transcript"
        className="h-64 sm:h-80 overflow-y-auto rounded-xl border border-gray-800 bg-gray-950/70 p-4 flex flex-col gap-3"
      >
        {transcripts.length === 0 ? (
          <p className="text-sm text-gray-500 m-auto text-center">
            {connectionState === "ready"
              ? "Start speaking to begin the conversation."
              : "Your conversation transcript will appear here."}
          </p>
        ) : (
          transcripts.map((entry) => (
            <div
              key={entry.key}
              className={`flex flex-col ${
                entry.role === "user" ? "items-end" : "items-start"
              }`}
            >
              <span className="text-[11px] uppercase tracking-wider text-gray-500 mb-1 font-mono">
                {entry.role === "user" ? "You" : assistantLabel}
                {entry.isInterrupted
                  ? " · interrupted"
                  : !entry.isFinal
                    ? " · live"
                    : ""}
              </span>
              <p
                className={`max-w-[85%] rounded-2xl px-4 py-2 text-sm leading-relaxed ${
                  entry.role === "user"
                    ? "bg-blue-600/90 text-white"
                    : "bg-gray-800 text-gray-100"
                } ${!entry.isFinal ? "opacity-80" : ""}`}
              >
                {entry.text}
              </p>
              {entry.role === "assistant" &&
                typeof entry.generationId === "number" &&
                toolsByGeneration[entry.generationId] &&
                toolsByGeneration[entry.generationId].length > 0 &&
                renderToolEvents(toolsByGeneration[entry.generationId])}
              {entry.role === "assistant" &&
                typeof entry.generationId === "number" &&
                knowledgeByGeneration[entry.generationId] &&
                renderKnowledgeRef(
                  knowledgeByGeneration[entry.generationId],
                  entry.generationId,
                )}
            </div>
          ))
        )}
        <div ref={transcriptEndRef} />
      </section>

      {/* Controls */}
      <div className="flex flex-wrap items-center justify-center gap-3 pt-1">
        <button
          type="button"
          onClick={() => setShowDiagnostics((v) => !v)}
          className="px-3 py-2 rounded-xl border border-gray-700 bg-gray-900 hover:bg-gray-800 text-xs font-medium text-gray-300 transition-colors"
        >
          {showDiagnostics ? "Hide Diagnostics" : "Live Diagnostics"}
        </button>
        {!isActive && historyStatus === "pending" && (
          <span
            role="status"
            className="px-3 py-2 rounded-xl border border-amber-500/40 bg-amber-950/30 text-xs font-medium text-amber-200"
          >
            Saving session…
          </span>
        )}
        {!isActive && historyStatus === "saved" && lastSessionId && (
          <Link
            href={`/sessions/${lastSessionId}`}
            className="px-3 py-2 rounded-xl border border-emerald-500/40 bg-emerald-950/30 hover:bg-emerald-900/40 text-xs font-medium text-emerald-300 transition-colors"
          >
            View Saved Session
          </Link>
        )}
        {!isActive && historyStatus === "disabled" && (
          <span className="px-3 py-2 rounded-xl border border-gray-700 bg-gray-900 text-xs font-medium text-gray-400">
            Session history disabled
          </span>
        )}
        {!isActive && historyStatus === "failed" && (
          <Link
            href="/sessions"
            className="px-3 py-2 rounded-xl border border-blue-500/40 bg-blue-950/30 hover:bg-blue-900/40 text-xs font-medium text-blue-300 transition-colors"
          >
            Open Session History
          </Link>
        )}
        {!isActive && historyStatus === "none" && transcripts.length > 0 && (
          <Link
            href="/sessions"
            className="px-3 py-2 rounded-xl border border-blue-500/40 bg-blue-950/30 hover:bg-blue-900/40 text-xs font-medium text-blue-300 transition-colors"
          >
            Open Session History
          </Link>
        )}
        {!isActive ? (
          <button
            type="button"
            onClick={connect}
            disabled={!agentId || !accessToken}
            className="px-7 py-3 bg-blue-600 hover:bg-blue-500 active:scale-[0.99] rounded-xl font-semibold transition-all disabled:opacity-50 disabled:cursor-not-allowed shadow-[0_0_15px_rgba(37,99,235,0.35)] hover:shadow-[0_0_24px_rgba(37,99,235,0.55)] focus:outline-none focus:ring-2 focus:ring-blue-400"
          >
            {connectionState === "error" ? "Reconnect" : "Start Conversation"}
          </button>
        ) : (
          <>
            <button
              type="button"
              onClick={toggleMute}
              disabled={connectionState !== "ready"}
              aria-pressed={isMuted}
              className={`px-6 py-2.5 rounded-xl font-semibold transition-colors disabled:opacity-50 disabled:cursor-not-allowed focus:outline-none focus:ring-2 focus:ring-blue-400 ${
                isMuted
                  ? "bg-yellow-600 hover:bg-yellow-500 text-white"
                  : "bg-gray-700 hover:bg-gray-600 text-white"
              }`}
            >
              {isMuted ? "Unmute Mic" : "Mute Mic"}
            </button>

            <button
              type="button"
              onClick={disconnect}
              disabled={isBusyTransition && connectionState === "closing"}
              className="px-6 py-2.5 rounded-xl font-semibold bg-red-600 hover:bg-red-700 transition-colors disabled:opacity-50 disabled:cursor-not-allowed focus:outline-none focus:ring-2 focus:ring-red-400"
            >
              {connectionState === "closing" ? "Ending…" : "End Conversation"}
            </button>
          </>
        )}
      </div>
    </div>
  );

  if (embedded) return card;

  return (
    <div className="min-h-screen bg-gray-950 text-white flex flex-col items-center justify-center p-4 sm:p-6">
      {card}
    </div>
  );
}
