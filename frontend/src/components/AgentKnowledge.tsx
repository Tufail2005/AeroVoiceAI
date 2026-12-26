"use client";

import { useCallback, useEffect, useRef, useState, type DragEvent } from "react";
import { api, type AgentDocument, type DocumentStatus } from "@/lib/api";

const MAX_SIZE_BYTES = 5 * 1024 * 1024;
const POLL_INTERVAL_MS = 2500;
const ACCEPTED_EXTENSIONS = [".pdf", ".txt"];

interface AgentKnowledgeProps {
  accessToken: string;
  agentId: string;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function formatDate(iso: string): string {
  try {
    return new Date(iso).toLocaleDateString(undefined, {
      year: "numeric",
      month: "short",
      day: "numeric",
    });
  } catch {
    return iso;
  }
}

function statusBadge(status: DocumentStatus): {
  label: string;
  className: string;
} {
  switch (status) {
    case "ready":
      return {
        label: "Ready",
        className: "border-emerald-500/40 bg-emerald-500/10 text-emerald-300",
      };
    case "processing":
      return {
        label: "Processing…",
        className: "border-blue-500/40 bg-blue-500/10 text-blue-300 animate-pulse",
      };
    case "pending":
      return {
        label: "Queued",
        className: "border-yellow-500/40 bg-yellow-500/10 text-yellow-300",
      };
    case "failed":
      return {
        label: "Failed",
        className: "border-red-500/40 bg-red-500/10 text-red-300",
      };
    case "deleting":
    default:
      return {
        label: "Removing…",
        className: "border-gray-700 bg-gray-800 text-gray-400",
      };
  }
}

function validateLocalFile(file: File): string | null {
  const lower = file.name.toLowerCase();
  if (!ACCEPTED_EXTENSIONS.some((ext) => lower.endsWith(ext))) {
    return "Only PDF (.pdf) and plain text (.txt) files are supported.";
  }
  if (file.size === 0) {
    return "The selected file is empty.";
  }
  if (file.size > MAX_SIZE_BYTES) {
    return "File exceeds the maximum allowed size of 5 MB.";
  }
  return null;
}

export function AgentKnowledge({ accessToken, agentId }: AgentKnowledgeProps) {
  const [documents, setDocuments] = useState<AgentDocument[]>([]);
  const [loading, setLoading] = useState(true);
  const [uploading, setUploading] = useState(false);
  const [dragActive, setDragActive] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [busyDocId, setBusyDocId] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const activeAgentRef = useRef(agentId);
  activeAgentRef.current = agentId;

  const fetchDocuments = useCallback(async () => {
    const requestedAgent = agentId;
    try {
      const data = await api.listDocuments(accessToken, requestedAgent);
      if (activeAgentRef.current !== requestedAgent) return;
      setDocuments(data);
      setError(null);
    } catch (err) {
      if (activeAgentRef.current !== requestedAgent) return;
      setError(
        err instanceof Error ? err.message : "Failed to load documents.",
      );
    } finally {
      if (activeAgentRef.current === requestedAgent) {
        setLoading(false);
      }
    }
  }, [accessToken, agentId]);

  useEffect(() => {
    setDocuments([]);
    setLoading(true);
    setError(null);
    setConfirmDeleteId(null);
    void fetchDocuments();
  }, [fetchDocuments]);

  // Bounded polling only while any document is pending or processing.
  const hasInFlight = documents.some(
    (d) => d.status === "pending" || d.status === "processing",
  );
  useEffect(() => {
    if (!hasInFlight) return;
    const timer = setInterval(() => {
      void fetchDocuments();
    }, POLL_INTERVAL_MS);
    return () => clearInterval(timer);
  }, [hasInFlight, fetchDocuments]);

  const handleFiles = async (fileList: FileList | null) => {
    const file = fileList?.[0];
    if (!file || uploading) return;

    const validationError = validateLocalFile(file);
    if (validationError) {
      setError(validationError);
      return;
    }

    setError(null);
    setUploading(true);
    try {
      const created = await api.uploadDocument(accessToken, agentId, file);
      if (activeAgentRef.current !== agentId) return;
      setDocuments((prev) => [
        created,
        ...prev.filter((d) => d.id !== created.id),
      ]);
    } catch (err) {
      if (activeAgentRef.current !== agentId) return;
      setError(err instanceof Error ? err.message : "Upload failed.");
    } finally {
      if (activeAgentRef.current === agentId) {
        setUploading(false);
      }
      if (fileInputRef.current) {
        fileInputRef.current.value = "";
      }
    }
  };

  const handleDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    event.stopPropagation();
    setDragActive(false);
    void handleFiles(event.dataTransfer.files);
  };

  const handleRetry = async (docId: string) => {
    setError(null);
    setBusyDocId(docId);
    try {
      const updated = await api.retryDocument(accessToken, agentId, docId);
      setDocuments((prev) => prev.map((d) => (d.id === docId ? updated : d)));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to retry ingestion.");
    } finally {
      setBusyDocId(null);
    }
  };

  const handleDelete = async (docId: string) => {
    setError(null);
    setBusyDocId(docId);
    try {
      await api.deleteDocument(accessToken, agentId, docId);
      setDocuments((prev) => prev.filter((d) => d.id !== docId));
      setConfirmDeleteId(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete document.");
    } finally {
      setBusyDocId(null);
    }
  };

  return (
    <div className="flex flex-col gap-6">
      {/* Upload dropzone */}
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setDragActive(true);
        }}
        onDragLeave={() => setDragActive(false)}
        onDrop={handleDrop}
        className={`rounded-2xl border-2 border-dashed p-6 sm:p-8 text-center transition-colors ${
          dragActive
            ? "border-blue-500 bg-blue-950/20"
            : "border-gray-700 bg-gray-950/40 hover:border-gray-600"
        }`}
      >
        <input
          ref={fileInputRef}
          type="file"
          accept=".pdf,.txt,application/pdf,text/plain"
          onChange={(e) => void handleFiles(e.target.files)}
          className="hidden"
          aria-label="Upload PDF or TXT knowledge document"
        />
        <p className="text-sm font-medium text-white">
          {uploading
            ? "Uploading document…"
            : "Drag and drop a PDF or TXT document here"}
        </p>
        <p className="text-xs text-gray-400 mt-1">
          Supported formats: PDF (.pdf), Plain Text (.txt) · Max 5 MB · Up to 30 pages
        </p>
        <button
          type="button"
          disabled={uploading}
          onClick={() => fileInputRef.current?.click()}
          className="mt-4 inline-flex items-center justify-center rounded-xl bg-blue-600 hover:bg-blue-500 disabled:opacity-50 px-4 py-2 text-xs font-semibold text-white transition-colors"
        >
          {uploading ? "Uploading…" : "Choose File"}
        </button>
      </div>

      {error && (
        <div
          role="alert"
          className="rounded-xl border border-red-500/40 bg-red-950/40 px-4 py-3 text-sm text-red-200"
        >
          {error}
        </div>
      )}

      {/* Document list */}
      {loading ? (
        <div className="rounded-xl border border-gray-800 bg-gray-950/40 p-6 text-center text-sm text-gray-400 font-mono">
          Loading knowledge documents…
        </div>
      ) : documents.length === 0 ? (
        <div className="rounded-xl border border-gray-800 bg-gray-950/40 p-8 text-center">
          <p className="text-sm font-medium text-gray-200">
            No knowledge documents yet
          </p>
          <p className="text-xs text-gray-400 mt-1">
            Upload a pricing sheet, FAQ, or policy document so this agent can give
            grounded answers.
          </p>
        </div>
      ) : (
        <ul className="flex flex-col gap-3">
          {documents.map((doc) => {
            const badge = statusBadge(doc.status);
            const isBusy = busyDocId === doc.id;
            const isPdf = doc.content_type === "application/pdf";
            return (
              <li
                key={doc.id}
                className="rounded-xl border border-gray-800 bg-gray-950/60 p-4 flex flex-col gap-3"
              >
                <div className="flex flex-col sm:flex-row sm:items-start sm:justify-between gap-2">
                  <div className="min-w-0">
                    <p className="text-sm font-semibold text-white truncate">
                      {doc.display_title}
                    </p>
                    <p className="text-xs text-gray-400 mt-1 font-mono break-all">
                      {isPdf ? "PDF" : "TXT"} · {formatBytes(doc.file_size_bytes)} ·{" "}
                      {formatDate(doc.created_at)}
                      {doc.page_count !== null ? ` · ${doc.page_count} pg` : ""}
                      {doc.status === "ready" ? ` · ${doc.chunk_count} chunks` : ""}
                    </p>
                  </div>
                  <span
                    className={`inline-flex items-center self-start rounded-full border px-2.5 py-0.5 text-[11px] font-mono shrink-0 ${badge.className}`}
                  >
                    {badge.label}
                  </span>
                </div>

                {doc.status === "failed" && doc.sanitized_failure_message && (
                  <p className="text-xs text-red-300 bg-red-950/30 border border-red-500/30 rounded-lg px-3 py-2">
                    {doc.sanitized_failure_message}
                  </p>
                )}

                <div className="flex flex-wrap items-center justify-end gap-2">
                  {doc.status === "failed" && (
                    <button
                      type="button"
                      disabled={isBusy}
                      onClick={() => void handleRetry(doc.id)}
                      className="rounded-lg border border-blue-500/40 bg-blue-500/10 hover:bg-blue-500/20 disabled:opacity-50 px-3 py-1.5 text-xs font-medium text-blue-200 transition-colors"
                    >
                      {isBusy ? "Retrying…" : "Retry"}
                    </button>
                  )}

                  {confirmDeleteId === doc.id ? (
                    <div className="flex items-center gap-2">
                      <span className="text-xs text-gray-400">Delete permanently?</span>
                      <button
                        type="button"
                        disabled={isBusy}
                        onClick={() => void handleDelete(doc.id)}
                        className="rounded-lg bg-red-600 hover:bg-red-500 disabled:opacity-50 px-3 py-1.5 text-xs font-semibold text-white transition-colors"
                      >
                        {isBusy ? "Deleting…" : "Confirm"}
                      </button>
                      <button
                        type="button"
                        disabled={isBusy}
                        onClick={() => setConfirmDeleteId(null)}
                        className="rounded-lg border border-gray-700 hover:border-gray-500 px-3 py-1.5 text-xs font-medium text-gray-300 transition-colors"
                      >
                        Cancel
                      </button>
                    </div>
                  ) : (
                    <button
                      type="button"
                      disabled={isBusy}
                      onClick={() => setConfirmDeleteId(doc.id)}
                      className="rounded-lg border border-gray-700 hover:border-red-500/50 hover:text-red-300 disabled:opacity-50 px-3 py-1.5 text-xs font-medium text-gray-300 transition-colors"
                    >
                      Delete
                    </button>
                  )}
                </div>
              </li>
            );
          })}
        </ul>
      )}
    </div>
  );
}
