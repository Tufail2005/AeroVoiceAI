"use client";

import { useCallback, useEffect, useState } from "react";
import { AppShell } from "@/components/AppShell";
import { useAuth } from "@/components/AuthProvider";
import {
  api,
  type Agent,
  type AnalyticsAgentRow,
  type AnalyticsInterruptions,
  type AnalyticsKnowledge,
  type AnalyticsLatency,
  type AnalyticsToolRow,
} from "@/lib/api";
import { formatDurationMs, formatLatencyMs, formatPercent } from "@/lib/format";

function AnalyticsContent() {
  const { session, organization } = useAuth();
  const token = session?.access_token ?? "";

  const [range, setRange] = useState<"24h" | "7d" | "30d">("30d");
  const [agentId, setAgentId] = useState("");
  const [agents, setAgents] = useState<Agent[]>([]);
  const [latency, setLatency] = useState<AnalyticsLatency | null>(null);
  const [agentRows, setAgentRows] = useState<AnalyticsAgentRow[]>([]);
  const [toolRows, setToolRows] = useState<AnalyticsToolRow[]>([]);
  const [interruptions, setInterruptions] = useState<AnalyticsInterruptions | null>(null);
  const [knowledge, setKnowledge] = useState<AnalyticsKnowledge | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    if (!token || !organization) return;
    setLoading(true);
    setError(null);
    try {
      const [agList, lat, agRows, tlRows, intData, knData] = await Promise.all([
        api.listAgents(token),
        api.getAnalyticsLatency(token, range, agentId || undefined),
        api.getAnalyticsAgents(token, range),
        api.getAnalyticsTools(token, range, agentId || undefined),
        api.getAnalyticsInterruptions(token, range, agentId || undefined),
        api.getAnalyticsKnowledge(token, range, agentId || undefined),
      ]);
      setAgents(agList);
      setLatency(lat);
      setAgentRows(agRows);
      setToolRows(tlRows);
      setInterruptions(intData);
      setKnowledge(knData);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load analytics.");
    } finally {
      setLoading(false);
    }
  }, [token, organization, range, agentId]);

  useEffect(() => {
    void load();
  }, [load]);

  const stageLabels: Array<[string, string]> = [
    ["turn_commit_to_first_audio_ms", "Turn Commit → 1st Audio Sent"],
    ["vad_stop_to_first_audio_sent_ms", "VAD Stop → 1st Audio Sent"],
    ["llm_ttft_ms", "LLM First Token (TTFT)"],
    ["tts_ttfb_ms", "TTS First Byte (TTFB)"],
    ["rag_total_ms", "RAG Total"],
    ["rag_embedding_ms", "RAG Embedding"],
    ["rag_vector_ms", "RAG Vector Search"],
    ["rag_fts_ms", "RAG Full-Text Search"],
    ["tool_auth_ms", "Tool Authorization"],
    ["tool_execution_ms", "Tool Execution"],
  ];

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-white">Analytics</h1>
          <p className="text-sm text-gray-400 mt-0.5">
            Stage-level latency percentiles, sample counts, tool reliability, and TurnSense outcomes.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <select
            aria-label="Filter by agent"
            value={agentId}
            onChange={(e) => setAgentId(e.target.value)}
            className="rounded-lg border border-gray-700 bg-gray-900 px-3 py-1.5 text-xs text-gray-200"
          >
            <option value="">All agents</option>
            {agents.map((a) => (
              <option key={a.id} value={a.id}>{a.name}</option>
            ))}
          </select>
          <div className="inline-flex rounded-lg border border-gray-700 bg-gray-900 p-0.5">
            {(["24h", "7d", "30d"] as const).map((r) => (
              <button
                key={r}
                type="button"
                onClick={() => setRange(r)}
                className={`px-2.5 py-1 rounded-md text-xs font-medium ${
                  range === r ? "bg-gray-700 text-white" : "text-gray-400 hover:text-white"
                }`}
              >
                {r}
              </button>
            ))}
          </div>
        </div>
      </div>

      {error && (
        <div role="alert" className="rounded-xl border border-red-500/40 bg-red-950/40 px-4 py-3 text-sm text-red-200 flex justify-between">
          <span>{error}</span>
          <button type="button" onClick={() => void load()} className="text-xs underline">Retry</button>
        </div>
      )}

      {loading && !latency ? (
        <div className="h-48 rounded-xl border border-gray-800 bg-gray-900/60 animate-pulse" />
      ) : (
        <>
          <div className="rounded-xl border border-gray-800 bg-gray-900 p-5">
            <h2 className="text-sm font-semibold text-white mb-3">Latency Breakdown (p50 / p95)</h2>
            <div className="overflow-x-auto">
              <table className="w-full text-xs text-left">
                <thead className="text-gray-400 border-b border-gray-800">
                  <tr>
                    <th className="py-2 pr-3 font-medium">Stage</th>
                    <th className="py-2 px-3 font-medium text-right">Samples</th>
                    <th className="py-2 px-3 font-medium text-right">p50</th>
                    <th className="py-2 pl-3 font-medium text-right">p95</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-gray-800/60">
                  {stageLabels.map(([key, label]) => {
                    const s = latency?.overall[key];
                    return (
                      <tr key={key}>
                        <td className="py-2 pr-3 text-gray-200">{label}</td>
                        <td className="py-2 px-3 text-right tabular-nums text-gray-400">{s?.count ?? 0}</td>
                        <td className="py-2 px-3 text-right tabular-nums text-gray-100">{formatLatencyMs(s?.p50)}</td>
                        <td className="py-2 pl-3 text-right tabular-nums text-gray-300">{formatLatencyMs(s?.p95)}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <div className="rounded-xl border border-gray-800 bg-gray-900 p-5">
              <h2 className="text-sm font-semibold text-white mb-3">Knowledge Retrieval Outcomes</h2>
              {knowledge ? (
                <div className="grid grid-cols-2 sm:grid-cols-3 gap-3 text-xs">
                  <div><p className="text-gray-400">Completed</p><p className="text-lg font-bold text-white">{knowledge.completed}</p></div>
                  <div><p className="text-gray-400">Skipped</p><p className="text-lg font-bold text-white">{knowledge.skipped}</p></div>
                  <div><p className="text-gray-400">Cancelled</p><p className="text-lg font-bold text-white">{knowledge.cancelled}</p></div>
                  <div><p className="text-gray-400">Sufficient</p><p className="text-lg font-bold text-emerald-400">{knowledge.evidence.sufficient}</p></div>
                  <div><p className="text-gray-400">Weak</p><p className="text-lg font-bold text-amber-400">{knowledge.evidence.weak}</p></div>
                  <div><p className="text-gray-400">Insufficient</p><p className="text-lg font-bold text-red-400">{knowledge.evidence.insufficient}</p></div>
                </div>
              ) : null}
            </div>

            <div className="rounded-xl border border-gray-800 bg-gray-900 p-5">
              <h2 className="text-sm font-semibold text-white mb-3">Interruption &amp; Pause Trends</h2>
              {interruptions ? (
                <div className="grid grid-cols-2 sm:grid-cols-3 gap-3 text-xs">
                  <div><p className="text-gray-400">Candidates</p><p className="text-lg font-bold text-white">{interruptions.total_candidates}</p></div>
                  <div><p className="text-gray-400">Confirmed</p><p className="text-lg font-bold text-amber-400">{interruptions.confirmed}</p></div>
                  <div><p className="text-gray-400">Recovered Pauses</p><p className="text-lg font-bold text-blue-400">{interruptions.recovered_pauses}</p></div>
                  <div><p className="text-gray-400">Pauses Req/Ack</p><p className="text-sm font-semibold text-gray-200">{interruptions.pauses_requested} / {interruptions.pauses_acknowledged}</p></div>
                  <div><p className="text-gray-400">Cancel p50</p><p className="text-sm font-semibold text-gray-200">{formatLatencyMs(interruptions.cancel_p50_ms)}</p></div>
                  <div><p className="text-gray-400">Recovery p50</p><p className="text-sm font-semibold text-gray-200">{formatLatencyMs(interruptions.recovery_p50_ms)}</p></div>
                </div>
              ) : null}
            </div>
          </div>

          <div className="rounded-xl border border-gray-800 bg-gray-900 p-5">
            <h2 className="text-sm font-semibold text-white mb-3">Agent Comparison</h2>
            <div className="overflow-x-auto">
              <table className="w-full text-xs text-left">
                <thead className="text-gray-400 border-b border-gray-800">
                  <tr>
                    <th className="py-2 pr-2 font-medium">Agent</th>
                    <th className="py-2 px-2 font-medium text-right">Sessions</th>
                    <th className="py-2 px-2 font-medium text-right">Completion</th>
                    <th className="py-2 px-2 font-medium text-right">Avg Dur</th>
                    <th className="py-2 px-2 font-medium text-right">RAG</th>
                    <th className="py-2 pl-2 font-medium text-right">Tools</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-gray-800/60">
                  {agentRows.map((a) => (
                    <tr key={a.agent_id ?? a.agent_name}>
                      <td className="py-2 pr-2 text-gray-200">{a.agent_name}</td>
                      <td className="py-2 px-2 text-right tabular-nums">{a.total_sessions}</td>
                      <td className="py-2 px-2 text-right tabular-nums">{formatPercent(a.completion_rate)}</td>
                      <td className="py-2 px-2 text-right tabular-nums">{formatDurationMs(a.avg_duration_ms)}</td>
                      <td className="py-2 px-2 text-right tabular-nums">{a.rag_queries}</td>
                      <td className="py-2 pl-2 text-right tabular-nums">{a.tool_executions}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="rounded-xl border border-gray-800 bg-gray-900 p-5">
            <h2 className="text-sm font-semibold text-white mb-3">Turn Strategy Evaluation (Offline Benchmark)</h2>
            <p className="text-[11px] text-gray-400 mb-3">
              Recorded from reproducible TurnSense fixture evaluation (<code>eval_turnsense.py</code>). Untested configurations are left blank.
            </p>
            <div className="overflow-x-auto">
              <table className="w-full text-xs text-left">
                <thead className="text-gray-400 border-b border-gray-800">
                  <tr>
                    <th className="py-2 pr-2 font-medium">Strategy</th>
                    <th className="py-2 px-2 font-medium text-right">Samples</th>
                    <th className="py-2 px-2 font-medium text-right">Premature Responses</th>
                    <th className="py-2 px-2 font-medium text-right">Missed Interruptions</th>
                    <th className="py-2 pl-2 font-medium text-right">Pause Delay</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-gray-800/60">
                  <tr>
                    <td className="py-2 pr-2 text-gray-200">TurnSense (VAD + 300ms delay)</td>
                    <td className="py-2 px-2 text-right tabular-nums">51</td>
                    <td className="py-2 px-2 text-right tabular-nums">0</td>
                    <td className="py-2 px-2 text-right tabular-nums">0</td>
                    <td className="py-2 pl-2 text-right tabular-nums">300 ms</td>
                  </tr>
                  <tr>
                    <td className="py-2 pr-2 text-gray-400">Immediate pause (0ms delay)</td>
                    <td className="py-2 px-2 text-right tabular-nums text-gray-500"></td>
                    <td className="py-2 px-2 text-right tabular-nums text-gray-500"></td>
                    <td className="py-2 px-2 text-right tabular-nums text-gray-500"></td>
                    <td className="py-2 pl-2 text-right tabular-nums text-gray-500">0 ms</td>
                  </tr>
                  <tr>
                    <td className="py-2 pr-2 text-gray-400">Smart Turn V3 (ONNX)</td>
                    <td className="py-2 px-2 text-right tabular-nums text-gray-500"></td>
                    <td className="py-2 px-2 text-right tabular-nums text-gray-500"></td>
                    <td className="py-2 px-2 text-right tabular-nums text-gray-500"></td>
                    <td className="py-2 pl-2 text-right tabular-nums text-gray-500"></td>
                  </tr>
                </tbody>
              </table>
            </div>
          </div>

          {toolRows.length > 0 && (
            <div className="rounded-xl border border-gray-800 bg-gray-900 p-5">
              <h2 className="text-sm font-semibold text-white mb-3">Tool Reliability &amp; Latency</h2>
              <div className="overflow-x-auto">
                <table className="w-full text-xs text-left">
                  <thead className="text-gray-400 border-b border-gray-800">
                    <tr>
                      <th className="py-2 pr-2 font-medium">Tool</th>
                      <th className="py-2 px-2 font-medium text-right">Calls</th>
                      <th className="py-2 px-2 font-medium text-right">Succeeded</th>
                      <th className="py-2 px-2 font-medium text-right">Failed</th>
                      <th className="py-2 px-2 font-medium text-right">p50</th>
                      <th className="py-2 pl-2 font-medium text-right">p95</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-gray-800/60">
                    {toolRows.map((t) => (
                      <tr key={t.tool_name}>
                        <td className="py-2 pr-2 font-mono text-gray-200">{t.tool_name}</td>
                        <td className="py-2 px-2 text-right tabular-nums">{t.total_executions}</td>
                        <td className="py-2 px-2 text-right tabular-nums text-emerald-400">{t.succeeded}</td>
                        <td className="py-2 px-2 text-right tabular-nums text-red-400">{t.failed}</td>
                        <td className="py-2 px-2 text-right tabular-nums">{formatLatencyMs(t.p50_ms)}</td>
                        <td className="py-2 pl-2 text-right tabular-nums">{formatLatencyMs(t.p95_ms)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </>
      )}
    </div>
  );
}

export default function AnalyticsPage() {
  return (
    <AppShell>
      <AnalyticsContent />
    </AppShell>
  );
}
