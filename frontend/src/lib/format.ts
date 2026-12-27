/** Formatting helpers for session history, durations, and latency metrics. */

export function formatDurationMs(ms: number | null | undefined): string {
  if (ms === null || ms === undefined || !Number.isFinite(ms)) return "—";
  if (ms < 1000) return `${Math.round(ms)} ms`;
  const totalSecs = ms / 1000;
  if (totalSecs < 60) return `${totalSecs.toFixed(1)} s`;
  const mins = Math.floor(totalSecs / 60);
  const secs = Math.round(totalSecs % 60);
  return `${mins}m ${secs}s`;
}

export function formatLatencyMs(ms: number | null | undefined): string {
  if (ms === null || ms === undefined || !Number.isFinite(ms)) return "N/A";
  if (ms < 1000) return `${Math.round(ms)} ms`;
  return `${(ms / 1000).toFixed(2)} s`;
}

export function formatPercent(ratio: number | null | undefined): string {
  if (ratio === null || ratio === undefined || !Number.isFinite(ratio)) return "—";
  return `${(ratio * 100).toFixed(1)}%`;
}

export function formatDateTime(iso: string | null | undefined): string {
  if (!iso) return "—";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return "—";
  return d.toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export function statusBadgeClasses(status: string): string {
  switch (status) {
    case "completed":
    case "booking_committed":
    case "sufficient":
    case "complete":
    case "confirmed":
      return "bg-emerald-500/15 text-emerald-300 border-emerald-500/30";
    case "active":
    case "initializing":
    case "recovered":
    case "idempotent_replay":
      return "bg-blue-500/15 text-blue-300 border-blue-500/30";
    case "disconnected":
    case "timed_out":
    case "confirmation_required":
    case "partial":
    case "weak":
    case "degraded":
    case "interrupted":
      return "bg-amber-500/15 text-amber-300 border-amber-500/30";
    case "failed":
    case "unauthorized":
    case "slot_conflict":
    case "outcome_unknown":
    case "server_interrupted":
    case "insufficient":
      return "bg-red-500/15 text-red-300 border-red-500/30";
    default:
      return "bg-gray-800 text-gray-300 border-gray-700";
  }
}
