"use client";

import Link from "next/link";
import { useCallback, useEffect, useState } from "react";
import { AppShell } from "@/components/AppShell";
import { useAuth } from "@/components/AuthProvider";
import { api, type Agent } from "@/lib/api";

function AgentsContent() {
  const { accessToken, organization } = useAuth();
  const [agents, setAgents] = useState<Agent[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [deletingAgent, setDeletingAgent] = useState<Agent | null>(null);
  const [busyId, setBusyId] = useState<string | null>(null);

  const loadAgents = useCallback(async () => {
    if (!accessToken || !organization) return;
    setLoading(true);
    setError(null);
    try {
      const list = await api.listAgents(accessToken);
      setAgents(list);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load agents.");
    } finally {
      setLoading(false);
    }
  }, [accessToken, organization]);

  useEffect(() => {
    loadAgents();
  }, [loadAgents]);

  const handleToggleActive = async (agent: Agent) => {
    if (!accessToken) return;
    setBusyId(agent.id);
    setError(null);
    try {
      const updated = await api.updateAgent(accessToken, agent.id, {
        is_active: !agent.is_active,
      });
      setAgents((prev) => prev.map((a) => (a.id === agent.id ? updated : a)));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not update agent status.");
    } finally {
      setBusyId(null);
    }
  };

  const handleConfirmDelete = async () => {
    if (!accessToken || !deletingAgent) return;
    setBusyId(deletingAgent.id);
    setError(null);
    try {
      await api.deleteAgent(accessToken, deletingAgent.id);
      setAgents((prev) => prev.filter((a) => a.id !== deletingAgent.id));
      setDeletingAgent(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not delete agent.");
      setDeletingAgent(null);
    } finally {
      setBusyId(null);
    }
  };

  return (
    <div className="flex flex-col gap-6">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white">Agents</h1>
          <p className="text-sm text-gray-400 mt-1">
            Configure English voice agents for {organization?.name}.
          </p>
        </div>
        <Link
          href="/agents/new"
          className="inline-flex items-center justify-center px-4 py-2.5 rounded-xl bg-blue-600 hover:bg-blue-500 text-sm font-semibold text-white transition-colors shrink-0 focus:outline-none focus:ring-2 focus:ring-blue-400"
        >
          Create Agent
        </Link>
      </div>

      {error && (
        <div
          role="alert"
          className="rounded-xl border border-red-500/40 bg-red-950/40 px-4 py-3 text-sm text-red-200 flex items-center justify-between gap-4"
        >
          <span>{error}</span>
          <button
            type="button"
            onClick={loadAgents}
            className="text-xs underline shrink-0"
          >
            Retry
          </button>
        </div>
      )}

      {loading ? (
        <div className="rounded-2xl border border-gray-800 bg-gray-900 p-10 text-center text-sm text-gray-400 font-mono">
          Loading agents…
        </div>
      ) : agents.length === 0 ? (
        <div className="rounded-2xl border border-dashed border-gray-800 bg-gray-900/50 p-12 text-center">
          <h2 className="text-lg font-semibold text-white">No agents yet</h2>
          <p className="text-sm text-gray-400 mt-1">
            Create your first voice agent with a custom prompt, greeting, and English voice.
          </p>
          <Link
            href="/agents/new"
            className="inline-flex items-center justify-center mt-5 px-5 py-2.5 rounded-xl bg-blue-600 hover:bg-blue-500 text-sm font-semibold text-white transition-colors focus:outline-none focus:ring-2 focus:ring-blue-400"
          >
            Create Agent
          </Link>
        </div>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {agents.map((agent) => (
            <article
              key={agent.id}
              className="rounded-2xl border border-gray-800 bg-gray-900 p-5 flex flex-col gap-4"
            >
              <div className="flex items-start justify-between gap-3">
                <div className="min-w-0">
                  <h2 className="text-lg font-semibold text-white truncate">
                    {agent.name}
                  </h2>
                  <p className="text-xs font-mono text-gray-400 mt-0.5">
                    {agent.voice_id}
                  </p>
                </div>
                <span
                  className={`px-2.5 py-0.5 rounded-full text-xs font-medium border shrink-0 ${
                    agent.is_active
                      ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-300"
                      : "border-gray-700 bg-gray-800 text-gray-400"
                  }`}
                >
                  {agent.is_active ? "Active" : "Inactive"}
                </span>
              </div>

              <p className="text-sm text-gray-300 line-clamp-2">
                {agent.system_prompt}
              </p>

              <div className="flex flex-wrap items-center gap-2 pt-2 border-t border-gray-800 mt-auto">
                {agent.is_active && (
                  <Link
                    href={`/playground?agent=${agent.id}`}
                    className="px-3 py-1.5 rounded-lg bg-blue-600 hover:bg-blue-500 text-xs font-semibold text-white transition-colors focus:outline-none focus:ring-2 focus:ring-blue-400"
                  >
                    Test in Playground
                  </Link>
                )}
                <Link
                  href={`/agents/${agent.id}`}
                  className="px-3 py-1.5 rounded-lg border border-gray-700 text-xs font-medium text-gray-200 hover:bg-gray-800 transition-colors focus:outline-none focus:ring-2 focus:ring-blue-400"
                >
                  Edit
                </Link>
                <button
                  type="button"
                  disabled={busyId === agent.id}
                  onClick={() => handleToggleActive(agent)}
                  className="px-3 py-1.5 rounded-lg border border-gray-700 text-xs font-medium text-gray-300 hover:bg-gray-800 transition-colors disabled:opacity-50 focus:outline-none focus:ring-2 focus:ring-blue-400"
                >
                  {agent.is_active ? "Deactivate" : "Activate"}
                </button>
                <button
                  type="button"
                  disabled={busyId === agent.id}
                  onClick={() => setDeletingAgent(agent)}
                  className="px-3 py-1.5 rounded-lg border border-red-500/40 text-xs font-medium text-red-300 hover:bg-red-950/50 transition-colors ml-auto disabled:opacity-50 focus:outline-none focus:ring-2 focus:ring-red-400"
                >
                  Delete
                </button>
              </div>
            </article>
          ))}
        </div>
      )}

      {/* Delete confirmation dialog */}
      {deletingAgent && (
        <div
          role="dialog"
          aria-modal="true"
          aria-labelledby="delete-dialog-title"
          className="fixed inset-0 z-50 bg-black/70 flex items-center justify-center p-4"
        >
          <div className="w-full max-w-md rounded-2xl border border-gray-800 bg-gray-900 p-6 shadow-2xl">
            <h3 id="delete-dialog-title" className="text-lg font-semibold text-white">
              Delete agent?
            </h3>
            <p className="text-sm text-gray-300 mt-2">
              This will permanently delete <strong>{deletingAgent.name}</strong>.
              Active voice sessions using this agent must be ended first.
            </p>
            <div className="flex justify-end gap-3 mt-6">
              <button
                type="button"
                onClick={() => setDeletingAgent(null)}
                className="px-4 py-2 rounded-xl border border-gray-700 text-sm text-gray-300 hover:bg-gray-800"
              >
                Cancel
              </button>
              <button
                type="button"
                disabled={busyId === deletingAgent.id}
                onClick={handleConfirmDelete}
                className="px-4 py-2 rounded-xl bg-red-600 hover:bg-red-500 text-sm font-semibold text-white disabled:opacity-50"
              >
                {busyId === deletingAgent.id ? "Deleting…" : "Delete agent"}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export default function AgentsPage() {
  return (
    <AppShell>
      <AgentsContent />
    </AppShell>
  );
}
