"use client";

import Link from "next/link";
import { useParams, useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import { AgentForm } from "@/components/AgentForm";
import { AgentKnowledge } from "@/components/AgentKnowledge";
import { AgentTools } from "@/components/AgentTools";
import { AppShell } from "@/components/AppShell";
import { useAuth } from "@/components/AuthProvider";
import { api, type Agent, type AgentPayload, type VoiceOption } from "@/lib/api";

type AgentTab = "configuration" | "knowledge" | "tools";

function EditAgentContent() {
  const router = useRouter();
  const params = useParams<{ id: string }>();
  const agentId = params?.id;
  const { accessToken } = useAuth();

  const [agent, setAgent] = useState<Agent | null>(null);
  const [voices, setVoices] = useState<VoiceOption[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [savedMessage, setSavedMessage] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<AgentTab>("configuration");

  useEffect(() => {
    if (!accessToken || !agentId) return;
    let active = true;
    Promise.all([api.getAgent(accessToken, agentId), api.listVoices(accessToken)])
      .then(([agentData, voiceList]) => {
        if (!active) return;
        setAgent(agentData);
        setVoices(voiceList);
        setError(null);
        setSavedMessage(null);
      })
      .catch((err) => {
        if (!active) return;
        setError(err instanceof Error ? err.message : "Failed to load agent.");
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [accessToken, agentId]);

  const handleSave = async (payload: AgentPayload) => {
    if (!accessToken || !agentId) return;
    setSavedMessage(null);
    const updated = await api.updateAgent(accessToken, agentId, payload);
    setAgent(updated);
    setSavedMessage("Agent saved. Changes apply to new conversations.");
  };

  return (
    <div className="max-w-3xl mx-auto flex flex-col gap-6">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold text-white">
            {agent ? agent.name : "Edit Agent"}
          </h1>
          <p className="text-sm text-gray-400 mt-1">
            Configure instructions, voice, and private knowledge documents.
          </p>
        </div>
        {agent?.is_active && (
          <Link
            href={`/playground?agent=${agent.id}`}
            className="inline-flex items-center justify-center px-4 py-2 rounded-xl bg-blue-600 hover:bg-blue-500 text-xs font-semibold text-white transition-colors shrink-0"
          >
            Test in Playground
          </Link>
        )}
      </div>

      {/* Tabs */}
      {agent && (
        <div
          role="tablist"
          aria-label="Agent settings sections"
          className="flex items-center gap-2 border-b border-gray-800"
        >
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "configuration"}
            onClick={() => setActiveTab("configuration")}
            className={`px-4 py-2.5 text-sm font-medium border-b-2 transition-colors ${
              activeTab === "configuration"
                ? "border-blue-500 text-white"
                : "border-transparent text-gray-400 hover:text-gray-200"
            }`}
          >
            Configuration
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "knowledge"}
            onClick={() => setActiveTab("knowledge")}
            className={`px-4 py-2.5 text-sm font-medium border-b-2 transition-colors ${
              activeTab === "knowledge"
                ? "border-blue-500 text-white"
                : "border-transparent text-gray-400 hover:text-gray-200"
            }`}
          >
            Knowledge
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "tools"}
            onClick={() => setActiveTab("tools")}
            className={`px-4 py-2.5 text-sm font-medium border-b-2 transition-colors ${
              activeTab === "tools"
                ? "border-blue-500 text-white"
                : "border-transparent text-gray-400 hover:text-gray-200"
            }`}
          >
            Tools
          </button>
        </div>
      )}

      {savedMessage && activeTab === "configuration" && (
        <div
          role="status"
          className="rounded-xl border border-emerald-500/40 bg-emerald-950/30 px-4 py-3 text-sm text-emerald-200"
        >
          {savedMessage}
        </div>
      )}

      {error && (
        <div
          role="alert"
          className="rounded-xl border border-red-500/40 bg-red-950/40 px-4 py-3 text-sm text-red-200"
        >
          {error}
        </div>
      )}

      {loading ? (
        <div className="rounded-2xl border border-gray-800 bg-gray-900 p-8 text-center text-sm text-gray-400 font-mono">
          Loading agent…
        </div>
      ) : agent ? (
        <div className="rounded-2xl border border-gray-800 bg-gray-900 p-6 sm:p-8">
          {activeTab === "configuration" ? (
            <AgentForm
              initialValues={{
                name: agent.name,
                system_prompt: agent.system_prompt,
                greeting_message: agent.greeting_message,
                voice_id: agent.voice_id,
                is_active: agent.is_active,
              }}
              voices={voices}
              submitLabel="Save Changes"
              onSubmit={handleSave}
              onCancel={() => router.push("/agents")}
            />
          ) : activeTab === "knowledge" && accessToken ? (
            <AgentKnowledge accessToken={accessToken} agentId={agent.id} />
          ) : activeTab === "tools" && accessToken ? (
            <AgentTools accessToken={accessToken} agentId={agent.id} />
          ) : null}
        </div>
      ) : null}
    </div>
  );
}

export default function EditAgentPage() {
  return (
    <AppShell>
      <EditAgentContent />
    </AppShell>
  );
}
