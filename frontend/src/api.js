export const API_BASE_URL =
  import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

async function parseJsonOrThrow(response) {
  const text = await response.text();
  let data = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    data = null;
  }

  if (!response.ok) {
    const detail = data?.detail || text || `HTTP ${response.status}`;
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return data;
}

export async function fetchHealth() {
  const res = await fetch(`${API_BASE_URL}/health`);
  return parseJsonOrThrow(res);
}

export async function fetchDocuments() {
  const res = await fetch(`${API_BASE_URL}/documents`);
  return parseJsonOrThrow(res);
}

export async function uploadPdf(file, force = false) {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("force", String(force));

  const res = await fetch(`${API_BASE_URL}/ingest`, {
    method: "POST",
    body: formData,
  });
  return parseJsonOrThrow(res);
}

export async function queryDocuments({ question, mode = "hybrid_rerank", top_k = 5 }) {
  const res = await fetch(`${API_BASE_URL}/query`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, mode, top_k }),
  });
  return parseJsonOrThrow(res);
}
