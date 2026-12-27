"use client";

import Link from "next/link";
import { useCallback, useEffect, useState } from "react";
import { AppShell } from "@/components/AppShell";
import { useAuth } from "@/components/AuthProvider";
import { api, type Agent, type SessionSummary } from "@/lib/api";
import { formatDateTime, formatDurationMs, statusBadgeClasses } from "@/lib/format";

function SessionsContent() {
  const { session, organization } = useAuth();
  const token = session?.access_token ?? "";

  const [agents, setAgents] = useState<Agent[]>([]);
  const [items, setItems] = useState<SessionSummary[]>([]);
  const [nextCursor, setNextCursor] = useState<string | null>(null);
  const [hasMore, setHasMore] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [agentId, setAgentId] = useState("");
  const [statusFilter, setStatusFilter] = useState("");
  const [usedRag, setUsedRag] = useState(false);
  const [usedTools, setUsedTools] = useState(false);
  const [interrupted, setInterrupted] = useState(false);

  const fetchPage = useCallback(
    async (cursor?: string, append = false) => {
      if (!token || !organization) return;
      setLoading(true);
      setError(null);
      try {
        const res = await api.listSessions(token, {
          agent_id: agentId || undefined,
          status: statusFilter || undefined,
          used_rag: usedRag ? true : undefined,
          used_tools: usedTools ? true : undefined,
          interrupted: interrupted ? true : undefined,
          limit: 20,
          cursor,
        });
        setItems((prev) => (append ? [...prev, ...res.items] : res.items));
        setNextCursor(res.next_cursor);
        setHasMore(res.has_more);
      } catch (err) {
        setError(err instanceof Error ? err.message : "Failed to load sessions.");
      } finally {
        setLoading(false);
      }
    },
    [token, organization, agentId, statusFilter, usedRag, usedTools, interrupted],
  );

  useEffect(() => {
    if (!token || !organization) return;
    api.listAgents(token).then(setAgents).catch(() => {});
  }, [token, organization]);

  useEffect(() => {
    void fetchPage(undefined, false);
  }, [fetchPage]);

  return (
    <div className="space-y-5">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-white">Sessions</h1>
          <p className="text-sm text-gray-400 mt-0.5">
            Inspect past calls, timelines, retrieval evidence, tools, and latency.
          </p>
        </div>
        <Link
          href="/playground"
          className="px-3 py-1.5 rounded-lg bg-blue-600 hover:bg-blue-500 text-xs font-semibold text-white self-start sm:self-auto"
        >
          New voice call
        </Link>
      </div>

      {/* Filters */}
      <div className="rounded-xl border border-gray-800 bg-gray-900 p-3 flex flex-wrap items-center gap-2">
        <select
          aria-label="Filter by agent"
          value={agentId}
          onChange={(e) => setAgentId(e.target.value)}
          className="rounded-lg border border-gray-700 bg-gray-950 px-2.5 py-1.5 text-xs text-gray-200"
        >
          <option value="">All agents</option>
          {agents.map((a) => (
            <option key={a.id} value={a.id}>
              {a.name}
            </option>
          ))}
        </select>

        <select
          aria-label="Filter by status"
          value={statusFilter}
          onChange={(e) => setStatusFilter(e.target.value)}
          className="rounded-lg border border-gray-700 bg-gray-950 px-2.5 py-1.5 text-xs text-gray-200"
        >
          <option value="">All statuses</option>
          <option value="completed">completed</option>
          <option value="disconnected">disconnected</option>
          <option value="timed_out">timed_out</option>
          <option value="failed">failed</option>
          <option value="server_interrupted">server_interrupted</option>
        </select>

        <label className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg border border-gray-700 bg-gray-950 text-xs text-gray-300 cursor-pointer">
          <input type="checkbox" checked={usedRag} onChange={(e) => setUsedRag(e.target.checked)} className="rounded" />
          RAG used
        </label>
        <label className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg border border-gray-700 bg-gray-950 text-xs text-gray-300 cursor-pointer">
          <input type="checkbox" checked={usedTools} onChange={(e) => setUsedTools(e.target.checked)} className="rounded" />
          Tools used
        </label>
        <label className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg border border-gray-700 bg-gray-950 text-xs text-gray-300 cursor-pointer">
          <input type="checkbox" checked={interrupted} onChange={(e) => setInterrupted(e.target.checked)} className="rounded" />
          Interrupted
        </label>
      </div>

      {error && (
        <div role="alert" className="rounded-xl border border-red-500/40 bg-red-950/40 px-4 py-3 text-sm text-red-200 flex justify-between">
          <span>{error}</span>
          <button type="button" onClick={() => void fetchPage()} className="text-xs underline">
            Retry
          </button>
        </div>
      )}

      {!loading && items.length === 0 ? (
        <div className="rounded-xl border border-gray-800 bg-gray-900/60 p-8 text-center text-sm text-gray-400">
          No sessions match the selected filters.
        </div>
      ) : (
        <>
          {/* Desktop table */}
          <div className="hidden md:block rounded-xl border border-gray-800 bg-gray-900 overflow-x-auto">
            <table className="w-full text-xs text-left">
              <thead className="text-gray-400 bg-gray-900/80 border-b border-gray-800">
                <tr>
                  <th className="py-3 px-4 font-medium">Agent</th>
                  <th className="py-3 px-3 font-medium">Started</th>
                  <th className="py-3 px-3 font-medium">Duration</th>
                  <th className="py-3 px-3 font-medium">Status</th>
                  <th className="py-3 px-3 font-medium text-right">Turns</th>
                  <th className="py-3 px-3 font-medium text-right">RAG</th>
                  <th className="py-3 px-3 font-medium text-right">Tools</th>
                  <th className="py-3 px-3 font-medium text-right">Interrupts</th>
                  <th className="py-3 px-4 font-medium text-right">Inspect</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-gray-800/70">
                {items.map((s) => (
                  <tr key={s.id} className="hover:bg-gray-800/40 transition-colors">
                    <td className="py-3 px-4 font-medium text-gray-100">{s.agent_name_snapshot}</td>
                    <td className="py-3 px-3 text-gray-400 whitespace-nowrap">{formatDateTime(s.started_at)}</td>
                    <td className="py-3 px-3 tabular-nums text-gray-300">{formatDurationMs(s.duration_ms)}</td>
                    <td className="py-3 px-3">
                      <span className={`px-2 py-0.5 rounded-full border text-[10px] font-medium ${statusBadgeClasses(s.status)}`}>
                        {s.status}
                      </span>
                    </td>
                    <td className="py-3 px-3 text-right tabular-nums text-gray-300">{s.total_user_turns}</td>
                    <td className="py-3 px-3 text-right tabular-nums text-gray-300">{s.rag_query_count}</td>
                    <td className="py-3 px-3 text-right tabular-nums text-gray-300">{s.tool_execution_count}</td>
                    <td className="py-3 px-3 text-right tabular-nums text-gray-300">{s.confirmed_interruptions}</td>
                    <td className="py-3 px-4 text-right">
                      <Link href={`/sessions/${s.id}`} className="text-blue-400 hover:underline font-medium">
                        Open
                      </Link>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {/* Mobile cards */}
          <div className="md:hidden space-y-3">
            {items.map((s) => (
              <Link
                key={s.id}
                href={`/sessions/${s.id}`}
                className="block rounded-xl border border-gray-800 bg-gray-900 p-4 space-y-2"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-sm font-semibold text-white truncate">{s.agent_name_snapshot}</span>
                  <span className={`px-2 py-0.5 rounded-full border text-[10px] font-medium shrink-0 ${statusBadgeClasses(s.status)}`}>
                    {s.status}
                  </span>
                </div>
                <p className="text-xs text-gray-400">
                  {formatDateTime(s.started_at)} · {formatDurationMs(s.duration_ms)}
                </p>
                <div className="flex items-center gap-3 text-[11px] text-gray-300">
                  <span>{s.total_user_turns} turns</span>
                  <span>{s.rag_query_count} RAG</span>
                  <span>{s.tool_execution_count} tools</span>
                  <span>{s.confirmed_interruptions} int.</span>
                </div>
              </Link>
            ))}
          </div>

          {hasMore && nextCursor && (
            <div className="flex justify-center pt-2">
              <button
                type="button"
                disabled={loading}
                onClick={() => void fetchPage(nextCursor, true)}
                className="px-4 py-2 rounded-lg border border-gray-700 bg-gray-900 hover:bg-gray-800 text-xs font-medium text-gray-200 disabled:opacity-50"
              >
                {loading ? "Loading…" : "Load more"}
              </button>
            </div>
          )}
        </>
      )}
    </div>
  );
}

export default function SessionsPage() {
  return (
    <AppShell>
      <SessionsContent />
    </AppShell>
  );
}
