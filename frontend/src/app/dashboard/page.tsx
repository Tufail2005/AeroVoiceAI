"use client";

import Link from "next/link";
import { useCallback, useEffect, useState } from "react";
import { AppShell } from "@/components/AppShell";
import { useAuth } from "@/components/AuthProvider";
import {
  api,
  type Agent,
  type AnalyticsAgentRow,
  type AnalyticsOverview,
  type AnalyticsToolRow,
  type SessionSummary,
} from "@/lib/api";
import {
  formatDateTime,
  formatDurationMs,
  formatLatencyMs,
  formatPercent,
  statusBadgeClasses,
} from "@/lib/format";

function DashboardContent() {
  const { session, organization } = useAuth();
  const token = session?.access_token ?? "";

  const [range, setRange] = useState<"24h" | "7d" | "30d">("30d");
  const [agentId, setAgentId] = useState<string>("");
  const [agents, setAgents] = useState<Agent[]>([]);
  const [overview, setOverview] = useState<AnalyticsOverview | null>(null);
  const [agentRows, setAgentRows] = useState<AnalyticsAgentRow[]>([]);
  const [toolRows, setToolRows] = useState<AnalyticsToolRow[]>([]);
  const [recentSessions, setRecentSessions] = useState<SessionSummary[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    if (!token || !organization) return;
    setLoading(true);
    setError(null);
    try {
      const [agentList, ov, agRows, tlRows, sessRes] = await Promise.all([
        api.listAgents(token),
        api.getAnalyticsOverview(token, range, agentId || undefined),
        api.getAnalyticsAgents(token, range),
        api.getAnalyticsTools(token, range, agentId || undefined),
        api.listSessions(token, {
          agent_id: agentId || undefined,
          limit: 6,
        }),
      ]);
      setAgents(agentList);
      setOverview(ov);
      setAgentRows(agRows);
      setToolRows(tlRows);
      setRecentSessions(sessRes.items);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load dashboard.");
    } finally {
      setLoading(false);
    }
  }, [token, organization, range, agentId]);

  useEffect(() => {
    void load();
  }, [load]);

  const maxActivity = Math.max(
    1,
    ...(overview?.activity.map((b) => b.sessions) ?? [1]),
  );

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-white">Overview</h1>
          <p className="text-sm text-gray-400 mt-0.5">
            Voice session activity, latency, and agent performance.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <select
            aria-label="Filter by agent"
            value={agentId}
            onChange={(e) => setAgentId(e.target.value)}
            className="rounded-lg border border-gray-700 bg-gray-900 px-3 py-1.5 text-xs text-gray-200 focus:border-blue-500 focus:outline-none"
          >
            <option value="">All agents</option>
            {agents.map((a) => (
              <option key={a.id} value={a.id}>
                {a.name}
              </option>
            ))}
          </select>

          <div className="inline-flex rounded-lg border border-gray-700 bg-gray-900 p-0.5">
            {(["24h", "7d", "30d"] as const).map((r) => (
              <button
                key={r}
                type="button"
                onClick={() => setRange(r)}
                className={`px-2.5 py-1 rounded-md text-xs font-medium transition-colors ${
                  range === r ? "bg-gray-700 text-white" : "text-gray-400 hover:text-white"
                }`}
              >
                {r}
              </button>
            ))}
          </div>

          <Link
            href="/agents/new"
            className="px-3 py-1.5 rounded-lg bg-blue-600 hover:bg-blue-500 text-xs font-semibold text-white transition-colors"
          >
            Create agent
          </Link>
          <Link
            href="/playground"
            className="px-3 py-1.5 rounded-lg border border-gray-700 bg-gray-900 hover:bg-gray-800 text-xs font-medium text-gray-200 transition-colors"
          >
            Playground
          </Link>
        </div>
      </div>

      {error && (
        <div
          role="alert"
          className="rounded-xl border border-red-500/40 bg-red-950/40 px-4 py-3 text-sm text-red-200 flex items-center justify-between gap-4"
        >
          <span>{error}</span>
          <button type="button" onClick={() => void load()} className="text-xs underline">
            Retry
          </button>
        </div>
      )}

      {loading && !overview ? (
        <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
          {[0, 1, 2, 3].map((i) => (
            <div key={i} className="h-24 rounded-xl border border-gray-800 bg-gray-900/60 animate-pulse" />
          ))}
        </div>
      ) : overview && overview.total_sessions === 0 ? (
        <div className="rounded-2xl border border-gray-800 bg-gray-900/60 p-8 text-center">
          <h2 className="text-lg font-semibold text-white">No voice sessions yet</h2>
          <p className="text-sm text-gray-400 mt-1 max-w-md mx-auto">
            Start a live voice conversation in the Playground to record latency metrics, tool outcomes, and session history.
          </p>
          <div className="mt-5 flex items-center justify-center gap-3">
            <Link
              href="/playground"
              className="px-4 py-2 rounded-lg bg-blue-600 hover:bg-blue-500 text-sm font-semibold text-white"
            >
              Open Playground
            </Link>
            <Link
              href="/agents/new"
              className="px-4 py-2 rounded-lg border border-gray-700 hover:bg-gray-800 text-sm text-gray-200"
            >
              Create agent
            </Link>
          </div>
        </div>
      ) : overview ? (
        <>
          <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
            <div className="rounded-xl border border-gray-800 bg-gray-900 p-4">
              <p className="text-xs text-gray-400 font-medium">Total Sessions</p>
              <p className="text-2xl font-bold text-white mt-1 tabular-nums">
                {overview.total_sessions}
              </p>
              <p className="text-[11px] text-gray-500 mt-1">
                {overview.total_turns} turns · {overview.committed_bookings} confirmed bookings
              </p>
            </div>

            <div className="rounded-xl border border-gray-800 bg-gray-900 p-4">
              <p className="text-xs text-gray-400 font-medium">Completion Rate</p>
              <p className="text-2xl font-bold text-white mt-1 tabular-nums">
                {formatPercent(overview.completion_rate)}
              </p>
              <p className="text-[11px] text-gray-500 mt-1">
                {overview.completed_sessions} completed · {overview.failed_sessions} failed
              </p>
            </div>

            <div className="rounded-xl border border-gray-800 bg-gray-900 p-4">
              <p className="text-xs text-gray-400 font-medium">Median Response Latency</p>
              <p className="text-2xl font-bold text-white mt-1 tabular-nums">
                {formatLatencyMs(overview.response_latency.p50_ms)}
              </p>
              <p className="text-[11px] text-gray-500 mt-1">
                p95 {formatLatencyMs(overview.response_latency.p95_ms)} (n={overview.response_latency.count})
              </p>
            </div>

            <div className="rounded-xl border border-gray-800 bg-gray-900 p-4">
              <p className="text-xs text-gray-400 font-medium">Avg Session Duration</p>
              <p className="text-2xl font-bold text-white mt-1 tabular-nums">
                {formatDurationMs(overview.avg_duration_ms)}
              </p>
              <p className="text-[11px] text-gray-500 mt-1">
                Server Init p50 {formatLatencyMs(overview.session_ready_latency.p50_ms)} (n={overview.session_ready_latency.count})
              </p>
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
            <div className="lg:col-span-2 rounded-xl border border-gray-800 bg-gray-900 p-5">
              <div className="flex items-center justify-between mb-4">
                <h2 className="text-sm font-semibold text-white">Conversation Activity</h2>
                <span className="text-[11px] text-gray-400">{range} window</span>
              </div>
              {overview.activity.length === 0 ? (
                <p className="text-xs text-gray-500 py-8 text-center">No activity buckets in this range.</p>
              ) : (
                <div className="h-44 flex items-end gap-2" role="img" aria-label="Session volume bar chart">
                  {overview.activity.map((b) => {
                    const pct = Math.max(6, Math.round((b.sessions / maxActivity) * 100));
                    const label = new Date(b.bucket).toLocaleDateString(undefined, {
                      month: "short",
                      day: "numeric",
                    });
                    return (
                      <div key={b.bucket} className="flex-1 min-w-0 flex flex-col items-center gap-1 h-full justify-end">
                        <span className="text-[10px] text-gray-400 tabular-nums">{b.sessions}</span>
                        <div
                          style={{ height: `${pct}%` }}
                          className="w-full max-w-10 rounded-t bg-blue-500/80 hover:bg-blue-400 transition-colors"
                          title={`${label}: ${b.sessions} sessions (${b.completed} completed, ${b.failed} failed)`}
                        />
                        <span className="text-[10px] text-gray-500 truncate max-w-full">{label}</span>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>

            <div className="rounded-xl border border-gray-800 bg-gray-900 p-5">
              <h2 className="text-sm font-semibold text-white mb-3">Tool Usage Summary</h2>
              {toolRows.length === 0 ? (
                <p className="text-xs text-gray-500">No tool executions recorded.</p>
              ) : (
                <div className="space-y-3">
                  {toolRows.slice(0, 5).map((t) => (
                    <div key={t.tool_name} className="flex items-center justify-between gap-2 text-xs">
                      <span className="font-mono text-gray-200 truncate">{t.tool_name}</span>
                      <span className="text-gray-400 shrink-0 tabular-nums">
                        {t.succeeded}/{t.total_executions} · {formatLatencyMs(t.p50_ms)}
                      </span>
                    </div>
                  ))}
                </div>
              )}

              <div className="mt-5 pt-4 border-t border-gray-800 grid grid-cols-2 gap-3 text-xs">
                <div>
                  <p className="text-gray-400">RAG Queries</p>
                  <p className="text-base font-semibold text-white tabular-nums">{overview.total_rag_queries}</p>
                </div>
                <div>
                  <p className="text-gray-400">Interruptions</p>
                  <p className="text-base font-semibold text-white tabular-nums">{overview.confirmed_interruptions}</p>
                </div>
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <div className="rounded-xl border border-gray-800 bg-gray-900 p-5">
              <div className="flex items-center justify-between mb-3">
                <h2 className="text-sm font-semibold text-white">Agent Performance</h2>
                <Link href="/analytics" className="text-xs text-blue-400 hover:underline">
                  Full analytics
                </Link>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-xs text-left">
                  <thead className="text-gray-400 border-b border-gray-800">
                    <tr>
                      <th className="py-2 pr-2 font-medium">Agent</th>
                      <th className="py-2 px-2 font-medium text-right">Sessions</th>
                      <th className="py-2 px-2 font-medium text-right">Completed</th>
                      <th className="py-2 pl-2 font-medium text-right">Avg Dur</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-gray-800/60">
                    {agentRows.map((a) => (
                      <tr key={a.agent_id ?? a.agent_name}>
                        <td className="py-2 pr-2 text-gray-200">{a.agent_name}</td>
                        <td className="py-2 px-2 text-right tabular-nums text-gray-300">{a.total_sessions}</td>
                        <td className="py-2 px-2 text-right tabular-nums text-gray-300">{formatPercent(a.completion_rate)}</td>
                        <td className="py-2 pl-2 text-right tabular-nums text-gray-400">{formatDurationMs(a.avg_duration_ms)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="rounded-xl border border-gray-800 bg-gray-900 p-5">
              <div className="flex items-center justify-between mb-3">
                <h2 className="text-sm font-semibold text-white">Recent Sessions</h2>
                <Link href="/sessions" className="text-xs text-blue-400 hover:underline">
                  View all
                </Link>
              </div>
              <div className="divide-y divide-gray-800/60">
                {recentSessions.map((s) => (
                  <Link
                    key={s.id}
                    href={`/sessions/${s.id}`}
                    className="py-2.5 flex items-center justify-between gap-3 hover:bg-gray-800/40 -mx-2 px-2 rounded-lg transition-colors"
                  >
                    <div className="min-w-0">
                      <p className="text-xs font-medium text-gray-100 truncate">{s.agent_name_snapshot}</p>
                      <p className="text-[11px] text-gray-400">
                        {formatDateTime(s.started_at)} · {s.total_user_turns} turns · {formatDurationMs(s.duration_ms)}
                      </p>
                    </div>
                    <span className={`px-2 py-0.5 rounded-full border text-[10px] font-medium shrink-0 ${statusBadgeClasses(s.status)}`}>
                      {s.status}
                    </span>
                  </Link>
                ))}
              </div>
            </div>
          </div>
        </>
      ) : null}
    </div>
  );
}

export default function DashboardPage() {
  return (
    <AppShell>
      <DashboardContent />
    </AppShell>
  );
}
