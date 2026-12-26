"use client";

import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { Suspense, useEffect, useState } from "react";
import { AppShell } from "@/components/AppShell";
import { useAuth } from "@/components/AuthProvider";
import VoiceClient from "@/components/VoiceClient";
import { api, type Agent } from "@/lib/api";

function PlaygroundInner() {
  const searchParams = useSearchParams();
  const preselectedId = searchParams.get("agent");
  const { accessToken, organization } = useAuth();

  const [agents, setAgents] = useState<Agent[]>([]);
  const [selectedId, setSelectedId] = useState<string>("");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!accessToken || !organization) return;
    let active = true;
    api
      .listAgents(accessToken)
      .then((list) => {
        if (!active) return;
        const activeList = list.filter((a) => a.is_active);
        setAgents(activeList);
        setError(null);
        if (preselectedId && activeList.some((a) => a.id === preselectedId)) {
          setSelectedId(preselectedId);
        } else if (activeList.length > 0) {
          setSelectedId((curr) =>
            curr && activeList.some((a) => a.id === curr) ? curr : activeList[0].id,
          );
        } else {
          setSelectedId("");
        }
      })
      .catch((err) => {
        if (!active) return;
        setError(err instanceof Error ? err.message : "Failed to load agents.");
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [accessToken, organization, preselectedId]);

  const selectedAgent = agents.find((a) => a.id === selectedId) ?? null;

  return (
    <div className="flex flex-col gap-6 items-center">
      <div className="w-full max-w-3xl flex flex-col sm:flex-row sm:items-end sm:justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white">Playground</h1>
          <p className="text-sm text-gray-400 mt-1">
            Start an authenticated real-time voice conversation.
          </p>
        </div>

        {agents.length > 0 && (
          <div className="w-full sm:w-72">
            <label
              htmlFor="playground-agent-select"
              className="block text-xs font-medium text-gray-400 mb-1"
            >
              Active agent
            </label>
            <select
              id="playground-agent-select"
              value={selectedId}
              onChange={(e) => setSelectedId(e.target.value)}
              className="w-full rounded-xl border border-gray-700 bg-gray-900 px-3 py-2 text-sm text-white focus:border-blue-500 focus:outline-none focus:ring-2 focus:ring-blue-500/40"
            >
              {agents.map((agent) => (
                <option key={agent.id} value={agent.id}>
                  {agent.name}
                </option>
              ))}
            </select>
          </div>
        )}
      </div>

      {error && (
        <div
          role="alert"
          className="w-full max-w-3xl rounded-xl border border-red-500/40 bg-red-950/40 px-4 py-3 text-sm text-red-200"
        >
          {error}
        </div>
      )}

      {loading ? (
        <div className="w-full max-w-3xl rounded-2xl border border-gray-800 bg-gray-900 p-10 text-center text-sm text-gray-400 font-mono">
          Loading active agents…
        </div>
      ) : agents.length === 0 ? (
        <div className="w-full max-w-3xl rounded-2xl border border-dashed border-gray-800 bg-gray-900/50 p-12 text-center">
          <h2 className="text-lg font-semibold text-white">No active agents</h2>
          <p className="text-sm text-gray-400 mt-1">
            Create or activate an agent before starting a voice conversation.
          </p>
          <Link
            href="/agents/new"
            className="inline-flex items-center justify-center mt-5 px-5 py-2.5 rounded-xl bg-blue-600 hover:bg-blue-500 text-sm font-semibold text-white transition-colors"
          >
            Create Agent
          </Link>
        </div>
      ) : selectedAgent ? (
        <VoiceClient
          embedded
          accessToken={accessToken}
          agentId={selectedAgent.id}
          agentName={selectedAgent.name}
          voiceId={selectedAgent.voice_id}
        />
      ) : null}
    </div>
  );
}

export default function PlaygroundPage() {
  return (
    <AppShell>
      <Suspense
        fallback={
          <div className="text-center text-sm text-gray-400 font-mono py-12">
            Loading playground…
          </div>
        }
      >
        <PlaygroundInner />
      </Suspense>
    </AppShell>
  );
}
