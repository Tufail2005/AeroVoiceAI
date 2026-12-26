"use client";

import { useEffect, useRef } from "react";
import { useVoiceSession } from "@/hooks/useVoiceSession";
import type { ConnectionState } from "@/lib/voice/protocol";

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
    errorMessage,
    elapsedSeconds,
    connect,
    disconnect,
    toggleMute,
  } = useVoiceSession({ accessToken, agentId });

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
            </div>
          ))
        )}
        <div ref={transcriptEndRef} />
      </section>

      {/* Controls */}
      <div className="flex flex-wrap items-center justify-center gap-3 pt-1">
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
