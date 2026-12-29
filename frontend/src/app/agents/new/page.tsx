"use client";

import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import { AgentCreationWizard } from "@/components/AgentCreationWizard";
import { AppShell } from "@/components/AppShell";
import { useAuth } from "@/components/AuthProvider";
import { api, type VoiceOption } from "@/lib/api";

function NewAgentContent() {
  const router = useRouter();
  const { accessToken } = useAuth();
  const [voices, setVoices] = useState<VoiceOption[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!accessToken) return;
    api
      .listVoices(accessToken)
      .then((list) => setVoices(list))
      .catch((err) =>
        setError(err instanceof Error ? err.message : "Failed to load voices."),
      )
      .finally(() => setLoading(false));
  }, [accessToken]);

  return (
    <div className="max-w-4xl mx-auto flex flex-col gap-6">
      <div>
        <h1 className="text-2xl font-bold text-white">Create Agent</h1>
        <p className="text-sm text-gray-400 mt-1">
          Configure details, voice, optional knowledge documents, and tools in one guided flow.
        </p>
      </div>

      {error && (
        <div role="alert" className="rounded-xl border border-red-500/40 bg-red-950/40 p-4 text-sm text-red-200">
          {error}
        </div>
      )}

      {loading || !accessToken ? (
        <div className="rounded-2xl border border-gray-800 bg-gray-900 p-8 text-center text-sm text-gray-400 font-mono">
          Loading voice options…
        </div>
      ) : (
        <AgentCreationWizard
          accessToken={accessToken}
          voices={voices}
          onCancel={() => router.push("/agents")}
        />
      )}
    </div>
  );
}

export default function NewAgentPage() {
  return (
    <AppShell>
      <NewAgentContent />
    </AppShell>
  );
}
