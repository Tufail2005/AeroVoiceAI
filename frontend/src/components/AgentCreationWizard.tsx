"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { AgentKnowledge } from "@/components/AgentKnowledge";
import { AgentTools } from "@/components/AgentTools";
import { api, type Agent, type VoiceOption } from "@/lib/api";

const WIZARD_DRAFT_KEY = "aerovoice_agent_wizard_draft_id";

const STEPS = [
  { id: 1, label: "Details" },
  { id: 2, label: "Voice" },
  { id: 3, label: "Knowledge" },
  { id: 4, label: "Tools & Review" },
] as const;

const PROMPT_EXAMPLES = [
  {
    label: "Dental receptionist",
    name: "SmileCare Receptionist",
    greeting: "Hello, welcome to SmileCare Dental.",
    prompt:
      "You are a calm, helpful receptionist for a dental clinic. Answer questions in concise natural spoken English using only verified clinic documents and live tools.",
  },
  {
    label: "Real estate assistant",
    name: "Horizon Realty Assistant",
    greeting: "Hi, thanks for calling Horizon Realty.",
    prompt:
      "You are a friendly assistant for a residential real estate agency. Help callers clarify location, budget, and bedroom preferences using only live listings and approved documents.",
  },
  {
    label: "General support",
    name: "General Support Assistant",
    greeting: "Hi there, thanks for calling.",
    prompt:
      "You are a concise, courteous customer support assistant. Answer questions directly in plain spoken English.",
  },
];

interface AgentCreationWizardProps {
  accessToken: string;
  voices: VoiceOption[];
  onCancel: () => void;
}

export function AgentCreationWizard({
  accessToken,
  voices,
  onCancel,
}: AgentCreationWizardProps) {
  const [step, setStep] = useState<number>(1);
  const [draftAgent, setDraftAgent] = useState<Agent | null>(null);
  const [name, setName] = useState("");
  const [systemPrompt, setSystemPrompt] = useState("");
  const [greeting, setGreeting] = useState("");
  const [voiceId, setVoiceId] = useState(
    voices[0]?.voice_id ?? "aura-2-vesta-en",
  );
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [completedAgent, setCompletedAgent] = useState<Agent | null>(null);
  const [restoring, setRestoring] = useState(true);

  // Resume an existing inactive draft safely if present in sessionStorage.
  useEffect(() => {
    let active = true;
    const savedId =
      typeof window !== "undefined"
        ? window.sessionStorage.getItem(WIZARD_DRAFT_KEY)
        : null;
    if (!savedId) {
      setRestoring(false);
      return;
    }
    api
      .getAgent(accessToken, savedId)
      .then((agent) => {
        if (!active) return;
        if (!agent.is_active) {
          setDraftAgent(agent);
          setName(agent.name);
          setSystemPrompt(agent.system_prompt);
          setGreeting(agent.greeting_message ?? "");
          setVoiceId(agent.voice_id);
        } else {
          window.sessionStorage.removeItem(WIZARD_DRAFT_KEY);
        }
      })
      .catch(() => {
        if (typeof window !== "undefined") {
          window.sessionStorage.removeItem(WIZARD_DRAFT_KEY);
        }
      })
      .finally(() => {
        if (active) setRestoring(false);
      });
    return () => {
      active = false;
    };
  }, [accessToken]);

  const validateDetails = (): string | null => {
    const trimmedName = name.trim();
    const trimmedPrompt = systemPrompt.trim();
    if (!trimmedName) return "Agent name is required.";
    if (trimmedName.length > 80) return "Agent name must be 80 characters or fewer.";
    if (!trimmedPrompt) return "System prompt is required.";
    if (trimmedPrompt.length > 4000) return "System prompt must be 4000 characters or fewer.";
    if (greeting.trim().length > 300) return "Greeting message must be 300 characters or fewer.";
    return null;
  };

  const ensureDraftSaved = async (): Promise<Agent | null> => {
    const validationError = validateDetails();
    if (validationError) {
      setError(validationError);
      setStep(1);
      return null;
    }
    setBusy(true);
    setError(null);
    const payload = {
      name: name.trim(),
      system_prompt: systemPrompt.trim(),
      greeting_message: greeting.trim() || null,
      voice_id: voiceId,
      is_active: false, // Draft stays inactive until user explicitly finishes Step 4.
    };
    try {
      const saved = draftAgent
        ? await api.updateAgent(accessToken, draftAgent.id, payload)
        : await api.createAgent(accessToken, payload);
      setDraftAgent(saved);
      if (typeof window !== "undefined") {
        window.sessionStorage.setItem(WIZARD_DRAFT_KEY, saved.id);
      }
      return saved;
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save draft agent.");
      return null;
    } finally {
      setBusy(false);
    }
  };

  const handleNext = async () => {
    if (step === 1) {
      const err = validateDetails();
      if (err) {
        setError(err);
        return;
      }
      setError(null);
      setStep(2);
      return;
    }
    if (step === 2) {
      const saved = await ensureDraftSaved();
      if (saved) setStep(3);
      return;
    }
    if (step === 3) {
      setError(null);
      setStep(4);
    }
  };

  const handleFinish = async () => {
    const saved = draftAgent ?? (await ensureDraftSaved());
    if (!saved) return;
    setBusy(true);
    setError(null);
    try {
      const activated = await api.updateAgent(accessToken, saved.id, {
        name: name.trim(),
        system_prompt: systemPrompt.trim(),
        greeting_message: greeting.trim() || null,
        voice_id: voiceId,
        is_active: true,
      });
      if (typeof window !== "undefined") {
        window.sessionStorage.removeItem(WIZARD_DRAFT_KEY);
      }
      setCompletedAgent(activated);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to activate agent.");
    } finally {
      setBusy(false);
    }
  };

  const handleDiscardDraft = async () => {
    if (draftAgent) {
      if (!window.confirm("Discard this draft agent and any uploaded draft documents?")) {
        return;
      }
      setBusy(true);
      try {
        await api.deleteAgent(accessToken, draftAgent.id);
      } catch (err) {
        setError(err instanceof Error ? err.message : "Unable to discard draft.");
        setBusy(false);
        return;
      }
      setBusy(false);
    }
    if (typeof window !== "undefined") {
      window.sessionStorage.removeItem(WIZARD_DRAFT_KEY);
    }
    onCancel();
  };

  if (restoring) {
    return (
      <div className="rounded-2xl border border-gray-800 bg-gray-900 p-8 text-center text-sm text-gray-400 font-mono">
        Checking for saved draft…
      </div>
    );
  }

  if (completedAgent) {
    return (
      <div className="rounded-2xl border border-emerald-500/40 bg-emerald-950/20 p-6 sm:p-8 flex flex-col gap-4">
        <h2 className="text-xl font-bold text-white">Agent ready</h2>
        <p className="text-sm text-gray-300">
          <span className="font-semibold text-white">{completedAgent.name}</span> is active and
          ready for voice conversations.
        </p>
        <div className="flex flex-wrap gap-3 pt-2">
          <Link
            href={`/playground?agent=${encodeURIComponent(completedAgent.id)}`}
            className="px-5 py-2.5 rounded-xl bg-blue-600 hover:bg-blue-500 text-sm font-semibold text-white transition-colors"
          >
            Start Test Call
          </Link>
          <Link
            href={`/agents/${encodeURIComponent(completedAgent.id)}`}
            className="px-4 py-2.5 rounded-xl border border-gray-700 text-sm font-medium text-gray-200 hover:bg-gray-800 transition-colors"
          >
            Open Agent Settings
          </Link>
          <Link
            href="/agents"
            className="px-4 py-2.5 rounded-xl border border-gray-700 text-sm font-medium text-gray-300 hover:bg-gray-800 transition-colors"
          >
            Back to Agents
          </Link>
        </div>
      </div>
    );
  }

  const selectedVoice = voices.find((v) => v.voice_id === voiceId);

  return (
    <div className="flex flex-col gap-6">
      {/* Stepper */}
      <nav aria-label="Agent creation steps" className="grid grid-cols-4 gap-2">
        {STEPS.map((s) => {
          const isCurrent = s.id === step;
          const isDone = s.id < step;
          return (
            <button
              key={s.id}
              type="button"
              disabled={s.id > step && !draftAgent}
              onClick={() => {
                if (s.id <= step || draftAgent) setStep(s.id);
              }}
              className={`rounded-xl border px-3 py-2 text-left text-xs font-medium transition-colors ${
                isCurrent
                  ? "border-blue-500 bg-blue-950/40 text-white"
                  : isDone
                    ? "border-emerald-500/40 bg-emerald-950/20 text-emerald-200"
                    : "border-gray-800 bg-gray-900/60 text-gray-500"
              }`}
            >
              <span className="block font-mono text-[10px] opacity-80">
                Step {s.id}
              </span>
              <span className="truncate block">{s.label}</span>
            </button>
          );
        })}
      </nav>

      {error && (
        <div
          role="alert"
          className="rounded-xl border border-red-500/40 bg-red-950/40 px-4 py-3 text-sm text-red-200"
        >
          {error}
        </div>
      )}

      <div className="rounded-2xl border border-gray-800 bg-gray-900 p-6 sm:p-8 flex flex-col gap-6">
        {/* Step 1: Details */}
        {step === 1 && (
          <>
            <div className="rounded-xl border border-gray-800 bg-gray-950/60 p-4">
              <p className="text-xs font-medium text-gray-400 mb-2">
                Optional prompt starters
              </p>
              <div className="flex flex-wrap gap-2">
                {PROMPT_EXAMPLES.map((ex) => (
                  <button
                    key={ex.label}
                    type="button"
                    onClick={() => {
                      if (!name.trim()) setName(ex.name);
                      setSystemPrompt(ex.prompt);
                      setGreeting(ex.greeting);
                      setError(null);
                    }}
                    className="px-3 py-1.5 rounded-lg text-xs font-medium border border-gray-700 bg-gray-900 text-gray-300 hover:border-blue-500/60 hover:text-white transition-colors"
                  >
                    {ex.label}
                  </button>
                ))}
              </div>
            </div>

            <div>
              <div className="flex items-center justify-between mb-1.5">
                <label htmlFor="wizard-agent-name" className="text-sm font-medium text-gray-200">
                  Agent name
                </label>
                <span className="text-xs text-gray-500 font-mono">{name.length}/80</span>
              </div>
              <input
                id="wizard-agent-name"
                type="text"
                maxLength={80}
                value={name}
                onChange={(e) => setName(e.target.value)}
                placeholder="e.g. SmileCare Receptionist"
                className="w-full rounded-xl border border-gray-700 bg-gray-950 px-3.5 py-2.5 text-sm text-white placeholder:text-gray-500 focus:border-blue-500 focus:outline-none focus:ring-2 focus:ring-blue-500/40"
              />
            </div>

            <div>
              <div className="flex items-center justify-between mb-1.5">
                <label htmlFor="wizard-agent-prompt" className="text-sm font-medium text-gray-200">
                  System instructions
                </label>
                <span className="text-xs text-gray-500 font-mono">{systemPrompt.length}/4000</span>
              </div>
              <textarea
                id="wizard-agent-prompt"
                rows={5}
                maxLength={4000}
                value={systemPrompt}
                onChange={(e) => setSystemPrompt(e.target.value)}
                placeholder="Describe your agent's role, tone, and business rules..."
                className="w-full rounded-xl border border-gray-700 bg-gray-950 px-3.5 py-2.5 text-sm text-white placeholder:text-gray-500 focus:border-blue-500 focus:outline-none focus:ring-2 focus:ring-blue-500/40 resize-y"
              />
            </div>

            <div>
              <div className="flex items-center justify-between mb-1.5">
                <label htmlFor="wizard-agent-greeting" className="text-sm font-medium text-gray-200">
                  Welcome message <span className="text-gray-500 font-normal">(optional)</span>
                </label>
                <span className="text-xs text-gray-500 font-mono">{greeting.length}/300</span>
              </div>
              <input
                id="wizard-agent-greeting"
                type="text"
                maxLength={300}
                value={greeting}
                onChange={(e) => setGreeting(e.target.value)}
                placeholder="Spoken once when a call connects"
                className="w-full rounded-xl border border-gray-700 bg-gray-950 px-3.5 py-2.5 text-sm text-white placeholder:text-gray-500 focus:border-blue-500 focus:outline-none focus:ring-2 focus:ring-blue-500/40"
              />
            </div>
          </>
        )}

        {/* Step 2: Voice */}
        {step === 2 && (
          <div className="flex flex-col gap-4">
            <div>
              <h2 className="text-lg font-semibold text-white">Choose a voice</h2>
              <p className="text-xs text-gray-400 mt-1">
                Select one of the supported English Deepgram Aura voices. Clicking Next saves an
                inactive draft so you can upload documents and configure tools safely.
              </p>
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              {voices.map((v) => {
                const selected = v.voice_id === voiceId;
                return (
                  <button
                    key={v.voice_id}
                    type="button"
                    onClick={() => setVoiceId(v.voice_id)}
                    className={`rounded-xl border p-4 text-left transition-colors ${
                      selected
                        ? "border-blue-500 bg-blue-950/30"
                        : "border-gray-800 bg-gray-950 hover:border-gray-700"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-sm font-semibold text-white">{v.display_name}</span>
                      <span className="text-[11px] font-mono text-gray-400">{v.language}</span>
                    </div>
                    <p className="text-xs text-gray-400 mt-1">{v.description}</p>
                    <p className="text-[11px] font-mono text-gray-500 mt-1.5">{v.voice_id}</p>
                  </button>
                );
              })}
            </div>
          </div>
        )}

        {/* Step 3: Knowledge */}
        {step === 3 && draftAgent && (
          <div className="flex flex-col gap-4">
            <div className="flex items-center justify-between gap-3">
              <div>
                <h2 className="text-lg font-semibold text-white">Knowledge documents (optional)</h2>
                <p className="text-xs text-gray-400 mt-1">
                  Upload PDF or TXT files for your agent to reference, or skip this step and add
                  documents later.
                </p>
              </div>
              <button
                type="button"
                onClick={() => setStep(4)}
                className="shrink-0 px-3 py-1.5 rounded-lg border border-gray-700 text-xs font-medium text-gray-300 hover:bg-gray-800"
              >
                Skip for now
              </button>
            </div>
            <AgentKnowledge accessToken={accessToken} agentId={draftAgent.id} />
          </div>
        )}

        {/* Step 4: Tools & Review */}
        {step === 4 && draftAgent && (
          <div className="flex flex-col gap-6">
            <div>
              <h2 className="text-lg font-semibold text-white">Tools & review</h2>
              <p className="text-xs text-gray-400 mt-1">
                Enable optional business tools (remember to save tool changes), then review and
                activate your agent.
              </p>
            </div>
            <AgentTools accessToken={accessToken} agentId={draftAgent.id} />
            <div className="rounded-xl border border-gray-800 bg-gray-950 p-4 text-xs text-gray-300 grid grid-cols-1 sm:grid-cols-2 gap-3">
              <div>
                <span className="text-gray-500 block">Agent name</span>
                <span className="font-semibold text-white">{name.trim()}</span>
              </div>
              <div>
                <span className="text-gray-500 block">Voice</span>
                <span className="font-semibold text-white">
                  {selectedVoice?.display_name ?? voiceId}
                </span>
              </div>
              <div className="sm:col-span-2">
                <span className="text-gray-500 block">Welcome message</span>
                <span className="text-gray-200">{greeting.trim() || "None (listen immediately)"}</span>
              </div>
            </div>
          </div>
        )}

        {/* Footer navigation */}
        <div className="flex flex-wrap items-center justify-between gap-3 pt-4 border-t border-gray-800">
          <div className="flex items-center gap-2">
            {step > 1 && (
              <button
                type="button"
                disabled={busy}
                onClick={() => setStep((s) => Math.max(1, s - 1))}
                className="px-4 py-2 rounded-xl border border-gray-700 text-sm font-medium text-gray-200 hover:bg-gray-800 disabled:opacity-50"
              >
                Back
              </button>
            )}
            <button
              type="button"
              disabled={busy}
              onClick={handleDiscardDraft}
              className="px-4 py-2 rounded-xl border border-gray-800 text-sm font-medium text-gray-400 hover:text-red-300 hover:border-red-500/40 disabled:opacity-50"
            >
              {draftAgent ? "Discard draft" : "Cancel"}
            </button>
          </div>
          {step < 4 ? (
            <button
              type="button"
              disabled={busy}
              onClick={handleNext}
              className="px-5 py-2.5 rounded-xl bg-blue-600 hover:bg-blue-500 text-sm font-semibold text-white disabled:opacity-50"
            >
              {busy ? "Saving draft…" : step === 2 ? "Save draft & continue" : "Continue"}
            </button>
          ) : (
            <button
              type="button"
              disabled={busy}
              onClick={handleFinish}
              className="px-5 py-2.5 rounded-xl bg-emerald-600 hover:bg-emerald-500 text-sm font-semibold text-white disabled:opacity-50"
            >
              {busy ? "Activating…" : "Finish & Activate Agent"}
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
