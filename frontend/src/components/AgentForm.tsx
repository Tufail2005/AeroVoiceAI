"use client";

import { useState, type FormEvent } from "react";
import type { AgentPayload, VoiceOption } from "@/lib/api";

const PROMPT_EXAMPLES = [
  {
    label: "Dental receptionist",
    name: "SmileCare Receptionist",
    greeting: "Hello, welcome to SmileCare Dental. How can I help you today?",
    prompt:
      "You are a polite, helpful receptionist for a dental clinic. Answer general questions clearly in plain spoken English. You do not have access to clinic documents, live appointment calendars, or booking tools in this conversation, so let callers know if they ask to check or book an appointment.",
  },
  {
    label: "Real estate assistant",
    name: "Horizon Realty Assistant",
    greeting: "Hi, thanks for calling Horizon Realty. What are you looking for today?",
    prompt:
      "You are a friendly assistant for a residential real estate agency. Help callers clarify their location, budget, and bedroom preferences. You do not have access to live property listings or pricing databases in this conversation, so do not invent specific listings or prices.",
  },
  {
    label: "General support",
    name: "General Support Assistant",
    greeting: "Hi there, how can I assist you today?",
    prompt:
      "You are a concise, courteous customer support assistant. Help users think through their questions clearly and calmly. Do not claim access to external accounts, tickets, or tools that are not provided.",
  },
];

interface AgentFormProps {
  initialValues?: Partial<AgentPayload>;
  voices: VoiceOption[];
  submitLabel: string;
  onSubmit: (payload: AgentPayload) => Promise<void>;
  onCancel: () => void;
}

export function AgentForm({
  initialValues,
  voices,
  submitLabel,
  onSubmit,
  onCancel,
}: AgentFormProps) {
  const [name, setName] = useState(initialValues?.name ?? "");
  const [systemPrompt, setSystemPrompt] = useState(initialValues?.system_prompt ?? "");
  const [greeting, setGreeting] = useState(initialValues?.greeting_message ?? "");
  const [voiceId, setVoiceId] = useState(
    initialValues?.voice_id ?? voices[0]?.voice_id ?? "aura-asteria-en",
  );
  const [isActive, setIsActive] = useState(initialValues?.is_active ?? true);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const applyExample = (example: (typeof PROMPT_EXAMPLES)[number]) => {
    if (!name.trim()) setName(example.name);
    setSystemPrompt(example.prompt);
    setGreeting(example.greeting);
    setError(null);
  };

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    const trimmedName = name.trim();
    const trimmedPrompt = systemPrompt.trim();
    const trimmedGreeting = greeting.trim();

    if (!trimmedName) {
      setError("Agent name is required.");
      return;
    }
    if (trimmedName.length > 80) {
      setError("Agent name must be 80 characters or fewer.");
      return;
    }
    if (!trimmedPrompt) {
      setError("System prompt is required.");
      return;
    }
    if (trimmedPrompt.length > 4000) {
      setError("System prompt must be 4000 characters or fewer.");
      return;
    }
    if (trimmedGreeting.length > 300) {
      setError("Greeting message must be 300 characters or fewer.");
      return;
    }

    setSubmitting(true);
    setError(null);
    try {
      await onSubmit({
        name: trimmedName,
        system_prompt: trimmedPrompt,
        greeting_message: trimmedGreeting || null,
        voice_id: voiceId,
        is_active: isActive,
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save agent.");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <form onSubmit={handleSubmit} className="flex flex-col gap-6">
      {/* Optional prompt starters */}
      <div className="rounded-xl border border-gray-800 bg-gray-900/60 p-4">
        <p className="text-xs font-medium text-gray-400 mb-2.5">
          Optional prompt examples
        </p>
        <div className="flex flex-wrap gap-2">
          {PROMPT_EXAMPLES.map((example) => (
            <button
              key={example.label}
              type="button"
              onClick={() => applyExample(example)}
              className="px-3 py-1.5 rounded-lg text-xs font-medium border border-gray-700 bg-gray-950 text-gray-300 hover:border-blue-500/60 hover:text-white transition-colors focus:outline-none focus:ring-2 focus:ring-blue-400"
            >
              {example.label}
            </button>
          ))}
        </div>
      </div>

      <div>
        <div className="flex items-center justify-between mb-1.5">
          <label htmlFor="agent-name" className="text-sm font-medium text-gray-200">
            Agent name
          </label>
          <span className="text-xs text-gray-500 font-mono tabular-nums">
            {name.length}/80
          </span>
        </div>
        <input
          id="agent-name"
          type="text"
          required
          maxLength={80}
          value={name}
          onChange={(e) => setName(e.target.value)}
          placeholder="e.g. Front Desk Assistant"
          className="w-full rounded-xl border border-gray-700 bg-gray-950 px-3.5 py-2.5 text-sm text-white placeholder:text-gray-500 focus:border-blue-500 focus:outline-none focus:ring-2 focus:ring-blue-500/40"
        />
      </div>

      <div>
        <div className="flex items-center justify-between mb-1.5">
          <label htmlFor="agent-prompt" className="text-sm font-medium text-gray-200">
            System prompt
          </label>
          <span className="text-xs text-gray-500 font-mono tabular-nums">
            {systemPrompt.length}/4000
          </span>
        </div>
        <textarea
          id="agent-prompt"
          required
          rows={6}
          maxLength={4000}
          value={systemPrompt}
          onChange={(e) => setSystemPrompt(e.target.value)}
          placeholder="Describe your agent's role, tone, and boundaries..."
          className="w-full rounded-xl border border-gray-700 bg-gray-950 px-3.5 py-2.5 text-sm text-white placeholder:text-gray-500 focus:border-blue-500 focus:outline-none focus:ring-2 focus:ring-blue-500/40 resize-y"
        />
        <p className="text-xs text-gray-500 mt-1.5">
          Platform voice rules (concise spoken English, no markdown, no fabricated facts) are always applied automatically.
        </p>
      </div>

      <div>
        <div className="flex items-center justify-between mb-1.5">
          <label htmlFor="agent-greeting" className="text-sm font-medium text-gray-200">
            Greeting message <span className="text-gray-500 font-normal">(optional)</span>
          </label>
          <span className="text-xs text-gray-500 font-mono tabular-nums">
            {greeting.length}/300
          </span>
        </div>
        <input
          id="agent-greeting"
          type="text"
          maxLength={300}
          value={greeting}
          onChange={(e) => setGreeting(e.target.value)}
          placeholder="Spoken once when a conversation connects (leave blank to listen immediately)"
          className="w-full rounded-xl border border-gray-700 bg-gray-950 px-3.5 py-2.5 text-sm text-white placeholder:text-gray-500 focus:border-blue-500 focus:outline-none focus:ring-2 focus:ring-blue-500/40"
        />
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
        <div>
          <label htmlFor="agent-voice" className="block text-sm font-medium text-gray-200 mb-1.5">
            English voice
          </label>
          <select
            id="agent-voice"
            value={voiceId}
            onChange={(e) => setVoiceId(e.target.value)}
            className="w-full rounded-xl border border-gray-700 bg-gray-950 px-3.5 py-2.5 text-sm text-white focus:border-blue-500 focus:outline-none focus:ring-2 focus:ring-blue-500/40"
          >
            {voices.map((v) => (
              <option key={v.voice_id} value={v.voice_id}>
                {v.display_name} ({v.voice_id})
              </option>
            ))}
          </select>
        </div>

        <div className="flex items-end">
          <label className="flex items-center gap-3 rounded-xl border border-gray-800 bg-gray-950 px-4 py-2.5 w-full cursor-pointer">
            <input
              type="checkbox"
              checked={isActive}
              onChange={(e) => setIsActive(e.target.checked)}
              className="h-4 w-4 rounded border-gray-600 bg-gray-900 text-blue-600 focus:ring-blue-500"
            />
            <span className="text-sm text-gray-200">
              Active <span className="text-xs text-gray-500">(available in Playground)</span>
            </span>
          </label>
        </div>
      </div>

      {error && (
        <div
          role="alert"
          className="rounded-xl border border-red-500/40 bg-red-950/40 px-4 py-3 text-sm text-red-200"
        >
          {error}
        </div>
      )}

      <div className="flex items-center justify-end gap-3 pt-2 border-t border-gray-800">
        <button
          type="button"
          onClick={onCancel}
          className="px-4 py-2.5 rounded-xl border border-gray-700 text-sm font-medium text-gray-300 hover:bg-gray-800 hover:text-white transition-colors focus:outline-none focus:ring-2 focus:ring-blue-400"
        >
          Cancel
        </button>
        <button
          type="submit"
          disabled={submitting}
          className="px-5 py-2.5 rounded-xl bg-blue-600 hover:bg-blue-500 text-sm font-semibold text-white transition-colors disabled:opacity-50 focus:outline-none focus:ring-2 focus:ring-blue-400"
        >
          {submitting ? "Saving…" : submitLabel}
        </button>
      </div>
    </form>
  );
}
