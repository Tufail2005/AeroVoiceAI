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
  const raw = process.env.NEXT_PUBLIC_BACKEND_URL?.trim() || DEFAULT_BACKEND_URL;
  return raw.replace(/\/+$/, "");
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
};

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
