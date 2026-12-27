export interface Organization {
  id: string;
  name: string;
  created_at: string;
  updated_at: string;
}

export interface UserProfile {
  id: string;
  email: string | null;
  organization: Organization | null;
}

export interface VoiceOption {
  voice_id: string;
  display_name: string;
  language: string;
  description: string;
}

export interface Agent {
  id: string;
  organization_id: string;
  name: string;
  system_prompt: string;
  greeting_message: string | null;
  voice_id: string;
  is_active: boolean;
  created_at: string;
  updated_at: string;
}

export interface AgentPayload {
  name: string;
  system_prompt: string;
  greeting_message?: string | null;
  voice_id: string;
  is_active: boolean;
}

export type DocumentStatus = "pending" | "processing" | "ready" | "failed" | "deleting";

export interface AgentDocument {
  id: string;
  organization_id: string;
  agent_id: string;
  original_filename: string;
  display_title: string;
  content_type: "application/pdf" | "text/plain";
  file_size_bytes: number;
  status: DocumentStatus;
  page_count: number | null;
  chunk_count: number;
  failure_code: string | null;
  sanitized_failure_message: string | null;
  processing_started_at: string | null;
  processed_at: string | null;
  created_at: string;
  updated_at: string;
}

export class ApiError extends Error {
  status: number;
  code: string;

  constructor(status: number, code: string, message: string) {
    super(message);
    this.status = status;
    this.code = code;
  }
}

const DEFAULT_BACKEND_URL = "http://localhost:8000";

export function getBackendBaseUrl(): string {
  const configured = process.env.NEXT_PUBLIC_BACKEND_URL?.trim();
  if (configured) return configured.replace(/\/+$/, "");
  if (process.env.NODE_ENV === "production") {
    throw new Error("NEXT_PUBLIC_BACKEND_URL is not configured for production.");
  }
  return DEFAULT_BACKEND_URL;
}

export function buildAuthHeaders(accessToken: string): Record<string, string> {
  return {
    Authorization: `Bearer ${accessToken}`,
    "Content-Type": "application/json",
  };
}

async function apiRequest<T>(
  path: string,
  accessToken: string,
  init?: RequestInit,
): Promise<T> {
  const url = `${getBackendBaseUrl()}${path}`;
  let response: Response;
  try {
    response = await fetch(url, {
      ...init,
      headers: {
        ...buildAuthHeaders(accessToken),
        ...(init?.headers ?? {}),
      },
    });
  } catch {
    throw new ApiError(0, "network_error", "Unable to reach the AeroVoiceAI server.");
  }

  if (response.status === 204) {
    return undefined as T;
  }

  let body: unknown = null;
  try {
    body = await response.json();
  } catch {
    body = null;
  }

  if (!response.ok) {
    const detail =
      typeof body === "object" && body !== null && "detail" in body
        ? (body as { detail: unknown }).detail
        : null;
    if (typeof detail === "object" && detail !== null) {
      const code =
        "code" in detail && typeof (detail as { code: unknown }).code === "string"
          ? (detail as { code: string }).code
          : "request_failed";
      const message =
        "message" in detail && typeof (detail as { message: unknown }).message === "string"
          ? (detail as { message: string }).message
          : `Request failed (${response.status}).`;
      throw new ApiError(response.status, code, message);
    }
    if (typeof detail === "string") {
      throw new ApiError(response.status, "request_failed", detail);
    }
    throw new ApiError(response.status, "request_failed", `Request failed (${response.status}).`);
  }

  return body as T;
}

export const api = {
  getMe: (token: string) => apiRequest<UserProfile>("/api/me", token),
  createOrganization: (token: string, name: string) =>
    apiRequest<Organization>("/api/organizations", token, {
      method: "POST",
      body: JSON.stringify({ name }),
    }),
  updateOrganization: (token: string, orgId: string, name: string) =>
    apiRequest<Organization>(`/api/organizations/${orgId}`, token, {
      method: "PATCH",
      body: JSON.stringify({ name }),
    }),
  listVoices: (token: string) => apiRequest<VoiceOption[]>("/api/voices", token),
  listAgents: (token: string) => apiRequest<Agent[]>("/api/agents", token),
  getAgent: (token: string, agentId: string) =>
    apiRequest<Agent>(`/api/agents/${agentId}`, token),
  createAgent: (token: string, payload: AgentPayload) =>
    apiRequest<Agent>("/api/agents", token, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  updateAgent: (token: string, agentId: string, payload: Partial<AgentPayload>) =>
    apiRequest<Agent>(`/api/agents/${agentId}`, token, {
      method: "PATCH",
      body: JSON.stringify(payload),
    }),
  deleteAgent: (token: string, agentId: string) =>
    apiRequest<void>(`/api/agents/${agentId}`, token, {
      method: "DELETE",
    }),
  listDocuments: (token: string, agentId: string) =>
    apiRequest<AgentDocument[]>(`/api/agents/${agentId}/documents`, token),
  getDocument: (token: string, agentId: string, documentId: string) =>
    apiRequest<AgentDocument>(
      `/api/agents/${agentId}/documents/${documentId}`,
      token,
    ),
  uploadDocument: async (
    token: string,
    agentId: string,
    file: File,
    displayTitle?: string,
  ): Promise<AgentDocument> => {
    const form = new FormData();
    form.append("file", file);
    if (displayTitle?.trim()) {
      form.append("display_title", displayTitle.trim());
    }
    const url = `${getBackendBaseUrl()}/api/agents/${agentId}/documents`;
    let response: Response;
    try {
      response = await fetch(url, {
        method: "POST",
        headers: {
          Authorization: `Bearer ${token}`,
        },
        body: form,
      });
    } catch {
      throw new ApiError(0, "network_error", "Unable to reach the AeroVoiceAI server.");
    }
    let body: unknown = null;
    try {
      body = await response.json();
    } catch {
      body = null;
    }
    if (!response.ok) {
      const detail =
        typeof body === "object" && body !== null && "detail" in body
          ? (body as { detail: unknown }).detail
          : null;
      if (typeof detail === "object" && detail !== null) {
        const code =
          "code" in detail && typeof (detail as { code: unknown }).code === "string"
            ? (detail as { code: string }).code
            : "upload_failed";
        const message =
          "message" in detail && typeof (detail as { message: unknown }).message === "string"
            ? (detail as { message: string }).message
            : `Upload failed (${response.status}).`;
        throw new ApiError(response.status, code, message);
      }
      throw new ApiError(response.status, "upload_failed", `Upload failed (${response.status}).`);
    }
    return body as AgentDocument;
  },
  retryDocument: (token: string, agentId: string, documentId: string) =>
    apiRequest<AgentDocument>(
      `/api/agents/${agentId}/documents/${documentId}/retry`,
      token,
      { method: "POST" },
    ),
  deleteDocument: (token: string, agentId: string, documentId: string) =>
    apiRequest<void>(`/api/agents/${agentId}/documents/${documentId}`, token, {
      method: "DELETE",
    }),
  listAgentTools: (token: string, agentId: string) =>
    apiRequest<AgentToolState[]>(`/api/agents/${agentId}/tools`, token),
  updateAgentTools: (
    token: string,
    agentId: string,
    enabledTools: string[],
  ) =>
    apiRequest<AgentToolState[]>(`/api/agents/${agentId}/tools`, token, {
      method: "PUT",
      body: JSON.stringify({ enabled_tools: enabledTools }),
    }),
  seedAgentBusinessData: (
    token: string,
    agentId: string,
    domain: "dental" | "real_estate" | "both",
  ) =>
    apiRequest<DemoSeedResult>(
      `/api/agents/${agentId}/business-data/seed`,
      token,
      {
        method: "POST",
        body: JSON.stringify({ domain }),
      },
    ),
  getAgentBusinessData: (token: string, agentId: string) =>
    apiRequest<AgentBusinessData>(
      `/api/agents/${agentId}/business-data`,
      token,
    ),
  listSessions: (token: string, params?: SessionFilterParams) => {
    const qs = new URLSearchParams();
    if (params?.agent_id) qs.set("agent_id", params.agent_id);
    if (params?.status) qs.set("status", params.status);
    if (params?.used_rag !== undefined) qs.set("used_rag", String(params.used_rag));
    if (params?.used_tools !== undefined) qs.set("used_tools", String(params.used_tools));
    if (params?.interrupted !== undefined) qs.set("interrupted", String(params.interrupted));
    if (params?.limit) qs.set("limit", String(params.limit));
    if (params?.cursor) qs.set("cursor", params.cursor);
    const suffix = qs.toString() ? `?${qs.toString()}` : "";
    return apiRequest<SessionListResponse>(`/api/sessions${suffix}`, token);
  },
  getSessionDetail: (token: string, sessionId: string) =>
    apiRequest<SessionDetailResponse>(`/api/sessions/${sessionId}`, token),
  deleteSession: (token: string, sessionId: string) =>
    apiRequest<void>(`/api/sessions/${sessionId}`, token, { method: "DELETE" }),
  getAnalyticsOverview: (token: string, range = "30d", agentId?: string) => {
    const qs = new URLSearchParams({ range });
    if (agentId) qs.set("agent_id", agentId);
    return apiRequest<AnalyticsOverview>(`/api/analytics/overview?${qs.toString()}`, token);
  },
  getAnalyticsLatency: (token: string, range = "30d", agentId?: string) => {
    const qs = new URLSearchParams({ range });
    if (agentId) qs.set("agent_id", agentId);
    return apiRequest<AnalyticsLatency>(`/api/analytics/latency?${qs.toString()}`, token);
  },
  getAnalyticsAgents: (token: string, range = "30d") =>
    apiRequest<AnalyticsAgentRow[]>(`/api/analytics/agents?range=${encodeURIComponent(range)}`, token),
  getAnalyticsTools: (token: string, range = "30d", agentId?: string) => {
    const qs = new URLSearchParams({ range });
    if (agentId) qs.set("agent_id", agentId);
    return apiRequest<AnalyticsToolRow[]>(`/api/analytics/tools?${qs.toString()}`, token);
  },
  getAnalyticsInterruptions: (token: string, range = "30d", agentId?: string) => {
    const qs = new URLSearchParams({ range });
    if (agentId) qs.set("agent_id", agentId);
    return apiRequest<AnalyticsInterruptions>(`/api/analytics/interruptions?${qs.toString()}`, token);
  },
  getAnalyticsKnowledge: (token: string, range = "30d", agentId?: string) => {
    const qs = new URLSearchParams({ range });
    if (agentId) qs.set("agent_id", agentId);
    return apiRequest<AnalyticsKnowledge>(`/api/analytics/knowledge?${qs.toString()}`, token);
  },
};

export interface SessionFilterParams {
  agent_id?: string;
  status?: string;
  used_rag?: boolean;
  used_tools?: boolean;
  interrupted?: boolean;
  limit?: number;
  cursor?: string;
}

export interface SessionSummary {
  id: string;
  agent_id: string | null;
  agent_name_snapshot: string;
  voice_id_snapshot: string;
  started_at: string;
  ready_at: string | null;
  ended_at: string | null;
  duration_ms: number | null;
  status: string;
  end_reason: string | null;
  transcripts_retained: boolean;
  total_user_turns: number;
  total_assistant_generations: number;
  confirmed_interruptions: number;
  temporary_pauses: number;
  recovered_pauses: number;
  rag_query_count: number;
  tool_execution_count: number;
  error_count: number;
  telemetry_status: string;
  init_metrics: Record<string, number | boolean | null>;
  is_terminal: boolean;
  median_response_ms: number | null;
}

export interface SessionListResponse {
  items: SessionSummary[];
  next_cursor: string | null;
  has_more: boolean;
}

export interface VoiceTurnRecord {
  turn_id: number;
  transcript_text: string | null;
  committed_at: string | null;
  status: string;
  resolution_reason: string | null;
  timing_metrics: Record<string, number | string | null>;
}

export interface VoiceGenerationRecord {
  generation_id: number;
  turn_id: number | null;
  generation_type: string;
  turn_category: string;
  response_text: string | null;
  completion_status: string;
  interruption_reason: string | null;
  started_at: string | null;
  completed_at: string | null;
  server_tx_status: string;
  browser_playback_status: string;
  latency_metrics: Record<string, number | string | null>;
}

export interface VoiceRetrievalRecord {
  event_key: string;
  turn_id: number | null;
  generation_id: number | null;
  status: string;
  strategy: string | null;
  evidence_status: string | null;
  embedding_ms: number | null;
  vector_search_ms: number | null;
  fts_search_ms: number | null;
  fusion_ms: number | null;
  total_ms: number | null;
  cancel_to_cleanup_ms: number | null;
  candidate_count: number;
  selected_count: number;
  sources: Array<{
    document_id?: string | null;
    document_title?: string | null;
    page_start?: number | null;
    page_end?: number | null;
    section_title?: string | null;
    chunk_type?: string | null;
    rrf_score?: number | null;
    semantic_distance?: number | null;
    fts_rank?: number | null;
  }>;
  reason: string | null;
  created_at: string;
}

export interface VoiceToolRecord {
  execution_id: string;
  turn_id: number | null;
  generation_id: number | null;
  tool_name: string;
  execution_status: string;
  confirmation_status: string | null;
  booking_reference: string | null;
  auth_duration_ms: number | null;
  execution_duration_ms: number | null;
  sanitized_summary: string | null;
  error_code: string | null;
  started_at: string | null;
  completed_at: string | null;
  created_at: string;
}

export interface VoiceInterruptionRecord {
  candidate_id: number;
  interrupted_generation_id: number | null;
  decision: string;
  reason: string | null;
  onset_at: string | null;
  pause_requested: boolean;
  pause_acknowledged: boolean;
  resume_requested: boolean;
  resume_acknowledged: boolean;
  cancellation_requested: boolean;
  playback_cleared: boolean;
  candidate_duration_ms: number | null;
  cancellation_latency_ms: number | null;
  recovery_latency_ms: number | null;
  pause_to_resume_ms: number | null;
  metadata: Record<string, string | number | boolean | null>;
  created_at: string;
}

export interface SessionDetailResponse {
  session: SessionSummary;
  turns: VoiceTurnRecord[];
  generations: VoiceGenerationRecord[];
  retrievals: VoiceRetrievalRecord[];
  tools: VoiceToolRecord[];
  interruptions: VoiceInterruptionRecord[];
}

export interface LatencySummary {
  count: number;
  p50: number | null;
  p95: number | null;
  min: number | null;
  max: number | null;
  unit: string;
  unavailable_reason: string | null;
}

export interface AnalyticsOverview {
  window: { start: string; end: string; range: string };
  total_sessions: number;
  completed_sessions: number;
  disconnected_sessions: number;
  timed_out_sessions: number;
  failed_sessions: number;
  incomplete_telemetry_sessions: number;
  completion_rate: number | null;
  avg_duration_ms: number | null;
  total_turns: number;
  avg_turns_per_session: number | null;
  rag_usage_rate: number | null;
  total_rag_queries: number;
  total_tool_executions: number;
  committed_bookings: number;
  confirmed_interruptions: number;
  temporary_pauses: number;
  recovered_pauses: number;
  response_latency: { count: number; p50_ms: number | null; p95_ms: number | null; unit: string };
  session_ready_latency: { count: number; p50_ms: number | null; p95_ms: number | null; unit: string };
  activity: Array<{ bucket: string; sessions: number; completed: number; failed: number }>;
}

export interface AnalyticsLatency {
  window: { start: string; end: string; range: string };
  overall: Record<string, LatencySummary>;
  by_category: Record<string, LatencySummary>;
}

export interface AnalyticsAgentRow {
  agent_id: string | null;
  agent_name: string;
  total_sessions: number;
  completed_sessions: number;
  failed_sessions: number;
  completion_rate: number | null;
  avg_duration_ms: number | null;
  total_turns: number;
  rag_queries: number;
  tool_executions: number;
  confirmed_interruptions: number;
}

export interface AnalyticsToolRow {
  tool_name: string;
  total_executions: number;
  succeeded: number;
  failed: number;
  p50_ms: number | null;
  p95_ms: number | null;
}

export interface AnalyticsInterruptions {
  total_candidates: number;
  confirmed: number;
  recovered_pauses: number;
  rejected: number;
  pauses_requested: number;
  pauses_acknowledged: number;
  cancel_p50_ms: number | null;
  recovery_p50_ms: number | null;
}

export interface AnalyticsKnowledge {
  total_events: number;
  completed: number;
  skipped: number;
  cancelled: number;
  failed: number;
  evidence: { sufficient: number; weak: number; insufficient: number };
  total_p50_ms: number | null;
  total_p95_ms: number | null;
}

export interface AgentToolState {
  tool_name: string;
  display_name: string;
  description: string;
  domain: "dental" | "real_estate";
  classification: "read_only" | "prepares_write" | "confirmation_required";
  requires_tools: string[];
  llm_callable: boolean;
  enabled: boolean;
}

export interface DemoSeedResult {
  agent_id: string;
  domain: string;
  slots_created: number;
  slots_existing: number;
  properties_created: number;
  properties_existing: number;
}

export interface BusinessSlotSummary {
  id: string;
  provider_name: string;
  service_name: string;
  starts_at: string;
  ends_at: string;
  local_date: string;
  local_time: string;
  status: "available" | "booked" | "inactive";
  booking_reference: string | null;
}

export interface BusinessPropertySummary {
  id: string;
  listing_reference: string;
  title: string;
  property_type: string;
  location: string;
  city: string;
  bedrooms: number;
  bathrooms: number;
  area_sqft: number;
  price_inr: number;
  price_spoken: string;
  furnishing_status: string;
  amenities: string[];
  availability_status: string;
}

export interface AgentBusinessData {
  agent_id: string;
  timezone: string;
  slots: BusinessSlotSummary[];
  properties: BusinessPropertySummary[];
}
