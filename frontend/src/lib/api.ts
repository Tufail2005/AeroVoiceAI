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
};
