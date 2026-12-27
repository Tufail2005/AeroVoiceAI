"use client";

import Link from "next/link";
import { useParams, useRouter } from "next/navigation";
import { useCallback, useEffect, useState } from "react";
import { AppShell } from "@/components/AppShell";
import { useAuth } from "@/components/AuthProvider";
import { api, type SessionDetailResponse } from "@/lib/api";
import {
  formatDateTime,
  formatDurationMs,
  formatLatencyMs,
  statusBadgeClasses,
} from "@/lib/format";

type InspectorTab = "timeline" | "waterfall" | "knowledge" | "tools" | "interruptions";

function SessionDetailContent() {
  const params = useParams<{ id: string }>();
  const router = useRouter();
  const { session } = useAuth();
  const token = session?.access_token ?? "";
  const sessionId = params.id;

  const [data, setData] = useState<SessionDetailResponse | null>(null);
  const [tab, setTab] = useState<InspectorTab>("timeline");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);

  const load = useCallback(async () => {
    if (!token || !sessionId) return;
    setLoading(true);
    setError(null);
    try {
      const res = await api.getSessionDetail(token, sessionId);
      setData(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load session details.");
    } finally {
      setLoading(false);
    }
  }, [token, sessionId]);

  useEffect(() => {
    void load();
  }, [load]);

  const handleCopyId = async () => {
    try {
      await navigator.clipboard.writeText(sessionId);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      // Clipboard unavailable in some environments.
    }
  };

  const handleDelete = async () => {
    if (!window.confirm("Delete this session record permanently?")) return;
    try {
      await api.deleteSession(token, sessionId);
      router.replace("/sessions");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not delete session.");
    }
  };

  if (loading) {
    return <div className="py-16 text-center text-sm text-gray-400">Loading session inspector…</div>;
  }

  if (error || !data) {
    return (
      <div className="rounded-xl border border-red-500/40 bg-red-950/40 p-6 text-sm text-red-200 space-y-3">
        <p>{error ?? "Session not found."}</p>
        <div className="flex gap-3">
          <Link href="/sessions" className="text-xs underline">Back to sessions</Link>
          <button type="button" onClick={() => void load()} className="text-xs underline">Retry</button>
        </div>
      </div>
    );
  }

  const s = data.session;
  const tabs: Array<{ key: InspectorTab; label: string; count?: number }> = [
    { key: "timeline", label: "Timeline", count: data.turns.length + data.generations.length },
    { key: "waterfall", label: "Latency Waterfall", count: data.generations.length },
    { key: "knowledge", label: "Knowledge", count: data.retrievals.length },
    { key: "tools", label: "Tools", count: data.tools.length },
    { key: "interruptions", label: "Interruptions", count: data.interruptions.length },
  ];

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-start sm:justify-between gap-4">
        <div className="space-y-1">
          <Link href="/sessions" className="text-xs text-gray-400 hover:text-gray-200">
            ← Back to sessions
          </Link>
          <div className="flex flex-wrap items-center gap-2">
            <h1 className="text-xl font-bold text-white">{s.agent_name_snapshot}</h1>
            <span className={`px-2 py-0.5 rounded-full border text-[10px] font-medium ${statusBadgeClasses(s.status)}`}>
              {s.status}
            </span>
            <span className={`px-2 py-0.5 rounded-full border text-[10px] font-medium ${statusBadgeClasses(s.telemetry_status)}`}>
              telemetry: {s.telemetry_status}
            </span>
          </div>
          <div className="flex flex-wrap items-center gap-2 text-xs text-gray-400">
            <span className="font-mono break-all">{s.id}</span>
            <button type="button" onClick={() => void handleCopyId()} className="text-blue-400 hover:underline">
              {copied ? "Copied" : "Copy"}
            </button>
          </div>
        </div>
        <button
          type="button"
          onClick={() => void handleDelete()}
          className="px-3 py-1.5 rounded-lg border border-red-500/40 text-xs text-red-300 hover:bg-red-950/50 self-start"
        >
          Delete session
        </button>
      </div>

      {/* Overview cards */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
        <div className="rounded-xl border border-gray-800 bg-gray-900 p-3.5">
          <p className="text-[11px] text-gray-400">Started</p>
          <p className="text-sm font-medium text-white mt-0.5">{formatDateTime(s.started_at)}</p>
        </div>
        <div className="rounded-xl border border-gray-800 bg-gray-900 p-3.5">
          <p className="text-[11px] text-gray-400">Duration</p>
          <p className="text-sm font-medium text-white mt-0.5 tabular-nums">{formatDurationMs(s.duration_ms)}</p>
        </div>
        <div className="rounded-xl border border-gray-800 bg-gray-900 p-3.5">
          <p className="text-[11px] text-gray-400">Voice Model</p>
          <p className="text-sm font-mono text-white mt-0.5 truncate">{s.voice_id_snapshot}</p>
        </div>
        <div className="rounded-xl border border-gray-800 bg-gray-900 p-3.5">
          <p className="text-[11px] text-gray-400">End Reason</p>
          <p className="text-sm font-medium text-white mt-0.5">{s.end_reason ?? "—"}</p>
        </div>
      </div>

      {!s.transcripts_retained && (
        <div className="rounded-lg border border-gray-800 bg-gray-900/70 px-4 py-2.5 text-xs text-gray-300">
          Transcript storage was disabled for this session. Structural metadata, latencies, retrieval citations, tool outcomes, and interruption diagnostics are shown below.
        </div>
      )}

      {/* Tabs */}
      <div className="flex flex-wrap gap-1 border-b border-gray-800 pb-2">
        {tabs.map((t) => (
          <button
            key={t.key}
            type="button"
            onClick={() => setTab(t.key)}
            className={`px-3 py-1.5 rounded-lg text-xs font-medium transition-colors ${
              tab === t.key ? "bg-gray-800 text-white" : "text-gray-400 hover:text-white"
            }`}
          >
            {t.label}
            {typeof t.count === "number" ? ` (${t.count})` : ""}
          </button>
        ))}
      </div>

      {/* Tab panels */}
      {tab === "timeline" && (
        <div className="space-y-3">
          {data.generations.length === 0 && data.turns.length === 0 ? (
            <p className="text-sm text-gray-500">No turns or generations were recorded.</p>
          ) : (
            data.generations.map((g) => {
              const turn = data.turns.find((t) => t.turn_id === g.turn_id);
              const rag = data.retrievals.filter((r) => r.generation_id === g.generation_id);
              const tls = data.tools.filter((tl) => tl.generation_id === g.generation_id);
              return (
                <details key={g.generation_id} open className="rounded-xl border border-gray-800 bg-gray-900 p-4">
                  <summary className="cursor-pointer flex flex-wrap items-center justify-between gap-2 text-xs">
                    <span className="font-semibold text-white">
                      {g.generation_type === "greeting" ? "Greeting" : `Turn ${g.turn_id ?? "—"}`} · Generation #{g.generation_id}
                    </span>
                    <div className="flex items-center gap-2">
                      <span className="text-gray-400">{g.turn_category}</span>
                      <span className={`px-2 py-0.5 rounded-full border text-[10px] ${statusBadgeClasses(g.completion_status)}`}>
                        {g.completion_status}
                      </span>
                    </div>
                  </summary>
                  <div className="mt-3 pt-3 border-t border-gray-800 space-y-2 text-xs">
                    {turn && (
                      <div>
                        <span className="text-gray-400">User ({turn.status}): </span>
                        <span className="text-gray-200">
                          {turn.transcript_text ?? "Transcript not stored"}
                        </span>
                      </div>
                    )}
                    <div>
                      <span className="text-gray-400">Assistant: </span>
                      <span className="text-gray-100">
                        {g.response_text ?? "Transcript not stored"}
                      </span>
                    </div>
                    <div className="flex flex-wrap gap-3 text-[11px] text-gray-400">
                      <span>TX: {g.server_tx_status}</span>
                      <span>Playback ack: {g.browser_playback_status}</span>
                      {g.interruption_reason && <span className="text-amber-300">Interrupted: {g.interruption_reason}</span>}
                    </div>
                    {rag.length > 0 && (
                      <p className="text-[11px] text-blue-300">
                        RAG: {rag[0].status} ({rag[0].selected_count} sources, {formatLatencyMs(rag[0].total_ms)})
                      </p>
                    )}
                    {tls.map((tl) => (
                      <p key={tl.execution_id} className="text-[11px] text-emerald-300">
                        Tool: {tl.tool_name} → {tl.execution_status}
                        {tl.booking_reference ? ` (${tl.booking_reference})` : ""}
                      </p>
                    ))}
                  </div>
                </details>
              );
            })
          )}
        </div>
      )}

      {tab === "waterfall" && (
        <div className="space-y-4">
          {data.generations.length === 0 ? (
            <p className="text-sm text-gray-500">No generation timing spans recorded.</p>
          ) : (
            data.generations.map((g) => {
              const m = g.latency_metrics || {};
              const rows: Array<{ label: string; value: number | null; color: string; reason?: string | null }> = [
                { label: "LLM TTFT", value: typeof m.llm_ttft_ms === "number" ? m.llm_ttft_ms : null, color: "bg-blue-500" },
                { label: "LLM Total", value: typeof m.llm_duration_ms === "number" ? m.llm_duration_ms : null, color: "bg-blue-400/70" },
                { label: "TTS TTFB", value: typeof m.tts_ttfb_ms === "number" ? m.tts_ttfb_ms : null, color: "bg-emerald-500" },
                { label: "Audio Sent", value: typeof m.tts_to_first_audio_sent_ms === "number" ? m.tts_to_first_audio_sent_ms : null, color: "bg-cyan-500" },
                { label: "Commit → 1st Audio", value: typeof m.turn_commit_to_first_audio_ms === "number" ? m.turn_commit_to_first_audio_ms : null, color: "bg-indigo-500" },
                { label: "VAD Stop → 1st Audio TX", value: typeof m.vad_stop_to_first_audio_sent_ms === "number" ? m.vad_stop_to_first_audio_sent_ms : null, color: "bg-amber-500", reason: typeof m.end_to_end_status === "string" ? m.end_to_end_status : null },
              ];
              const maxMs = Math.max(100, ...rows.map((r) => r.value ?? 0));
              return (
                <div key={g.generation_id} className="rounded-xl border border-gray-800 bg-gray-900 p-4 space-y-2.5">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-semibold text-white">Generation #{g.generation_id}</span>
                    <span className="text-gray-400">scale max {Math.round(maxMs)} ms</span>
                  </div>
                  {rows.map((r) => (
                    <div key={r.label} className="grid grid-cols-12 items-center gap-2 text-xs">
                      <span className="col-span-4 sm:col-span-3 text-gray-300 truncate">{r.label}</span>
                      <div className="col-span-5 sm:col-span-7 h-4 rounded bg-gray-950 overflow-hidden">
                        {r.value !== null ? (
                          <div
                            style={{ width: `${Math.max(2, Math.round((r.value / maxMs) * 100))}%` }}
                            className={`h-full rounded ${r.color}`}
                            title={`${r.label}: ${formatLatencyMs(r.value)}`}
                          />
                        ) : null}
                      </div>
                      <span className="col-span-3 sm:col-span-2 text-right tabular-nums text-gray-300">
                        {r.value !== null ? formatLatencyMs(r.value) : (r.reason ? "N/A" : "—")}
                      </span>
                    </div>
                  ))}
                </div>
              );
            })
          )}
        </div>
      )}

      {tab === "knowledge" && (
        <div className="space-y-3">
          {data.retrievals.length === 0 ? (
            <p className="text-sm text-gray-500">No RAG retrieval events recorded for this session.</p>
          ) : (
            data.retrievals.map((r) => (
              <div key={r.event_key} className="rounded-xl border border-gray-800 bg-gray-900 p-4 space-y-2 text-xs">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="font-medium text-white">
                    Turn {r.turn_id ?? "—"} · {r.strategy ?? "hybrid_rrf"}
                  </span>
                  <div className="flex gap-2">
                    {r.evidence_status && (
                      <span className={`px-2 py-0.5 rounded-full border text-[10px] ${statusBadgeClasses(r.evidence_status)}`}>
                        {r.evidence_status}
                      </span>
                    )}
                    <span className={`px-2 py-0.5 rounded-full border text-[10px] ${statusBadgeClasses(r.status)}`}>
                      {r.status}
                    </span>
                  </div>
                </div>
                <p className="text-gray-400">
                  Total {formatLatencyMs(r.total_ms)} · Embed {formatLatencyMs(r.embedding_ms)} · Vector {formatLatencyMs(r.vector_search_ms)} · FTS {formatLatencyMs(r.fts_search_ms)}
                  {r.cancel_to_cleanup_ms !== null ? ` · Cancel cleanup ${formatLatencyMs(r.cancel_to_cleanup_ms)}` : ""}
                </p>
                {r.sources.length > 0 && (
                  <div className="pt-2 border-t border-gray-800 space-y-1">
                    {r.sources.map((src, i) => (
                      <p key={i} className="text-gray-300">
                        • {src.document_title ?? "Deleted document"} {src.page_start ? `(p.${src.page_start})` : ""} {src.section_title ? `— ${src.section_title}` : ""}
                      </p>
                    ))}
                  </div>
                )}
              </div>
            ))
          )}
        </div>
      )}

      {tab === "tools" && (
        <div className="space-y-3">
          {data.tools.length === 0 ? (
            <p className="text-sm text-gray-500">No business tool executions recorded for this session.</p>
          ) : (
            data.tools.map((tl) => (
              <div key={tl.execution_id} className="rounded-xl border border-gray-800 bg-gray-900 p-4 space-y-1.5 text-xs">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="font-mono font-semibold text-white">{tl.tool_name}</span>
                  <span className={`px-2 py-0.5 rounded-full border text-[10px] ${statusBadgeClasses(tl.execution_status)}`}>
                    {tl.execution_status}
                  </span>
                </div>
                <p className="text-gray-300">{tl.sanitized_summary ?? "No summary available."}</p>
                <div className="flex flex-wrap gap-3 text-[11px] text-gray-400">
                  <span>Exec: {formatLatencyMs(tl.execution_duration_ms)}</span>
                  <span>Auth: {formatLatencyMs(tl.auth_duration_ms)}</span>
                  {tl.booking_reference && <span className="text-emerald-300 font-mono">Ref: {tl.booking_reference}</span>}
                  {tl.error_code && <span className="text-red-300">Error: {tl.error_code}</span>}
                </div>
              </div>
            ))
          )}
        </div>
      )}

      {tab === "interruptions" && (
        <div className="space-y-3">
          {data.interruptions.length === 0 ? (
            <p className="text-sm text-gray-500">No TurnSense interruption candidates recorded.</p>
          ) : (
            data.interruptions.map((iv) => (
              <div key={iv.candidate_id} className="rounded-xl border border-gray-800 bg-gray-900 p-4 space-y-1.5 text-xs">
                <div className="flex items-center justify-between gap-2">
                  <span className="font-semibold text-white">
                    Candidate #{iv.candidate_id} (gen #{iv.interrupted_generation_id ?? "—"})
                  </span>
                  <span className={`px-2 py-0.5 rounded-full border text-[10px] ${statusBadgeClasses(iv.decision)}`}>
                    {iv.decision}
                  </span>
                </div>
                <div className="flex flex-wrap gap-3 text-[11px] text-gray-400">
                  <span>Reason: {iv.reason ?? "—"}</span>
                  <span>Pause req/ack: {iv.pause_requested ? "yes" : "no"} / {iv.pause_acknowledged ? "yes" : "no"}</span>
                  <span>Resume req/ack: {iv.resume_requested ? "yes" : "no"} / {iv.resume_acknowledged ? "yes" : "no"}</span>
                  <span>Cancel: {iv.cancellation_requested ? "yes" : "no"}</span>
                </div>
              </div>
            ))
          )}
        </div>
      )}
    </div>
  );
}

export default function SessionDetailPage() {
  return (
    <AppShell>
      <SessionDetailContent />
    </AppShell>
  );
}
