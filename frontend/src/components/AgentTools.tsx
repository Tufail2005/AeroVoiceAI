"use client";

import { useCallback, useEffect, useState } from "react";
import {
  api,
  type AgentBusinessData,
  type AgentToolState,
} from "@/lib/api";

interface AgentToolsProps {
  accessToken: string;
  agentId: string;
}

function classificationBadge(classification: AgentToolState["classification"]) {
  if (classification === "confirmation_required") {
    return {
      label: "Confirmation required",
      cls: "border-amber-500/40 bg-amber-950/30 text-amber-200",
    };
  }
  if (classification === "prepares_write") {
    return {
      label: "Prepares booking",
      cls: "border-blue-500/40 bg-blue-950/30 text-blue-200",
    };
  }
  return {
    label: "Read-only",
    cls: "border-emerald-500/40 bg-emerald-950/30 text-emerald-200",
  };
}

export function AgentTools({ accessToken, agentId }: AgentToolsProps) {
  const [tools, setTools] = useState<AgentToolState[]>([]);
  const [businessData, setBusinessData] = useState<AgentBusinessData | null>(null);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [seeding, setSeeding] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);

  const loadAll = useCallback(async () => {
    setLoading(true);
    try {
      const [toolList, bizData] = await Promise.all([
        api.listAgentTools(accessToken, agentId),
        api.getAgentBusinessData(accessToken, agentId),
      ]);
      setTools(toolList);
      setBusinessData(bizData);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load tools.");
    } finally {
      setLoading(false);
    }
  }, [accessToken, agentId]);

  useEffect(() => {
    loadAll();
  }, [loadAll]);

  const toggleTool = (toolName: string) => {
    setStatusMessage(null);
    setError(null);
    setTools((prev) => {
      const target = prev.find((t) => t.tool_name === toolName);
      if (!target) return prev;
      const nextEnabled = !target.enabled;
      const nextSet = new Set(
        prev.filter((t) => t.enabled).map((t) => t.tool_name),
      );
      if (nextEnabled) {
        nextSet.add(toolName);
        for (const dep of target.requires_tools) {
          nextSet.add(dep);
        }
      } else {
        nextSet.delete(toolName);
        // Disable dependents automatically so UI stays valid.
        for (const t of prev) {
          if (t.requires_tools.includes(toolName)) {
            nextSet.delete(t.tool_name);
          }
        }
      }
      return prev.map((t) => ({ ...t, enabled: nextSet.has(t.tool_name) }));
    });
  };

  const handleSave = async () => {
    setSaving(true);
    setError(null);
    setStatusMessage(null);
    try {
      const enabledNames = tools.filter((t) => t.enabled).map((t) => t.tool_name);
      const updated = await api.updateAgentTools(accessToken, agentId, enabledNames);
      setTools(updated);
      setStatusMessage("Tool configuration saved. Changes apply to new conversations.");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save tool configuration.");
    } finally {
      setSaving(false);
    }
  };

  const handleSeed = async (domain: "dental" | "real_estate") => {
    const label = domain === "dental" ? "synthetic dental slots" : "synthetic property listings";
    if (!window.confirm(`Load ${label} for this agent? Existing records will be preserved.`)) {
      return;
    }
    setSeeding(domain);
    setError(null);
    setStatusMessage(null);
    try {
      const res = await api.seedAgentBusinessData(accessToken, agentId, domain);
      const msg =
        domain === "dental"
          ? `Loaded demo slots (${res.slots_created} created, ${res.slots_existing} already present).`
          : `Loaded demo properties (${res.properties_created} created, ${res.properties_existing} already present).`;
      setStatusMessage(msg);
      const bizData = await api.getAgentBusinessData(accessToken, agentId);
      setBusinessData(bizData);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load demo data.");
    } finally {
      setSeeding(null);
    }
  };

  const dentalTools = tools.filter((t) => t.domain === "dental");
  const propertyTools = tools.filter((t) => t.domain === "real_estate");

  const renderGroup = (title: string, items: AgentToolState[]) => (
    <div className="flex flex-col gap-3">
      <h3 className="text-sm font-semibold text-white uppercase tracking-wider font-mono">
        {title}
      </h3>
      <div className="flex flex-col gap-2.5">
        {items.map((tool) => {
          const badge = classificationBadge(tool.classification);
          return (
            <label
              key={tool.tool_name}
              className="flex items-start justify-between gap-4 rounded-xl border border-gray-800 bg-gray-950/60 p-4 cursor-pointer hover:border-gray-700 transition-colors"
            >
              <div className="flex flex-col gap-1 min-w-0">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="text-sm font-medium text-white">
                    {tool.display_name}
                  </span>
                  <span
                    className={`rounded-full border px-2 py-0.5 text-[10px] font-mono ${badge.cls}`}
                  >
                    {badge.label}
                  </span>
                </div>
                <p className="text-xs text-gray-400 leading-relaxed">
                  {tool.description}
                </p>
                {tool.requires_tools.length > 0 && (
                  <p className="text-[11px] text-gray-500 font-mono">
                    Requires: {tool.requires_tools.join(", ")}
                  </p>
                )}
              </div>
              <input
                type="checkbox"
                checked={tool.enabled}
                onChange={() => toggleTool(tool.tool_name)}
                className="mt-1 h-4 w-4 accent-blue-500 shrink-0"
              />
            </label>
          );
        })}
      </div>
    </div>
  );

  if (loading) {
    return (
      <div className="py-8 text-center text-sm text-gray-400 font-mono">
        Loading business tools…
      </div>
    );
  }

  return (
    <div className="flex flex-col gap-6">
      {statusMessage && (
        <div
          role="status"
          className="rounded-xl border border-emerald-500/40 bg-emerald-950/30 px-4 py-3 text-sm text-emerald-200"
        >
          {statusMessage}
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

      {renderGroup("Dental Receptionist Tools", dentalTools)}
      {renderGroup("Real Estate Assistant Tools", propertyTools)}

      <div className="flex flex-wrap items-center gap-3 pt-2 border-t border-gray-800">
        <button
          type="button"
          onClick={handleSave}
          disabled={saving}
          className="px-5 py-2.5 rounded-xl bg-blue-600 hover:bg-blue-500 text-sm font-semibold text-white disabled:opacity-50 transition-colors"
        >
          {saving ? "Saving…" : "Save Tool Configuration"}
        </button>
        <button
          type="button"
          onClick={() => handleSeed("dental")}
          disabled={seeding !== null}
          className="px-4 py-2.5 rounded-xl border border-gray-700 hover:border-gray-600 text-xs font-medium text-gray-200 disabled:opacity-50 transition-colors"
        >
          {seeding === "dental" ? "Loading slots…" : "Load Demo Slots"}
        </button>
        <button
          type="button"
          onClick={() => handleSeed("real_estate")}
          disabled={seeding !== null}
          className="px-4 py-2.5 rounded-xl border border-gray-700 hover:border-gray-600 text-xs font-medium text-gray-200 disabled:opacity-50 transition-colors"
        >
          {seeding === "real_estate" ? "Loading properties…" : "Load Demo Properties"}
        </button>
      </div>

      {businessData && (businessData.slots.length > 0 || businessData.properties.length > 0) && (
        <div className="flex flex-col gap-5 pt-4 border-t border-gray-800">
          {businessData.slots.length > 0 && (
            <div className="flex flex-col gap-2">
              <div className="flex items-center justify-between">
                <h4 className="text-sm font-semibold text-white">
                  Appointment Slots ({businessData.timezone})
                </h4>
                <button
                  type="button"
                  onClick={loadAll}
                  className="text-xs text-blue-400 hover:text-blue-300 font-mono"
                >
                  Refresh
                </button>
              </div>
              <div className="overflow-x-auto rounded-xl border border-gray-800">
                <table className="w-full text-left text-xs">
                  <thead className="bg-gray-950 text-gray-400 font-mono uppercase">
                    <tr>
                      <th className="px-3 py-2">Date</th>
                      <th className="px-3 py-2">Time</th>
                      <th className="px-3 py-2">Service</th>
                      <th className="px-3 py-2">Provider</th>
                      <th className="px-3 py-2">Status</th>
                      <th className="px-3 py-2">Ref</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-gray-800/80 text-gray-200">
                    {businessData.slots.slice(0, 15).map((slot) => (
                      <tr key={slot.id}>
                        <td className="px-3 py-2 whitespace-nowrap">{slot.local_date}</td>
                        <td className="px-3 py-2 whitespace-nowrap font-mono">{slot.local_time}</td>
                        <td className="px-3 py-2">{slot.service_name}</td>
                        <td className="px-3 py-2">{slot.provider_name}</td>
                        <td className="px-3 py-2">
                          <span
                            className={`rounded-full px-2 py-0.5 text-[10px] font-mono ${
                              slot.status === "booked"
                                ? "bg-amber-950/50 text-amber-200 border border-amber-500/30"
                                : "bg-emerald-950/50 text-emerald-200 border border-emerald-500/30"
                            }`}
                          >
                            {slot.status}
                          </span>
                        </td>
                        <td className="px-3 py-2 font-mono text-gray-400">
                          {slot.booking_reference ?? "—"}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {businessData.properties.length > 0 && (
            <div className="flex flex-col gap-2">
              <h4 className="text-sm font-semibold text-white">
                Demo Property Listings ({businessData.properties.length})
              </h4>
              <div className="overflow-x-auto rounded-xl border border-gray-800">
                <table className="w-full text-left text-xs">
                  <thead className="bg-gray-950 text-gray-400 font-mono uppercase">
                    <tr>
                      <th className="px-3 py-2">Ref</th>
                      <th className="px-3 py-2">Title</th>
                      <th className="px-3 py-2">Location</th>
                      <th className="px-3 py-2">Beds</th>
                      <th className="px-3 py-2">Price</th>
                      <th className="px-3 py-2">Status</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-gray-800/80 text-gray-200">
                    {businessData.properties.map((prop) => (
                      <tr key={prop.id}>
                        <td className="px-3 py-2 font-mono text-gray-400">{prop.listing_reference}</td>
                        <td className="px-3 py-2">{prop.title}</td>
                        <td className="px-3 py-2">{prop.location}, {prop.city}</td>
                        <td className="px-3 py-2 font-mono">{prop.bedrooms} BHK</td>
                        <td className="px-3 py-2 whitespace-nowrap">{prop.price_spoken}</td>
                        <td className="px-3 py-2">
                          <span
                            className={`rounded-full px-2 py-0.5 text-[10px] font-mono ${
                              prop.availability_status === "available"
                                ? "bg-emerald-950/50 text-emerald-200 border border-emerald-500/30"
                                : "bg-gray-800 text-gray-300 border border-gray-700"
                            }`}
                          >
                            {prop.availability_status}
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
