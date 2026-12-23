export const API_BASE_URL =
  import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

const POLL_INTERVAL_MS = 1500;
const MAX_CONSECUTIVE_POLL_ERRORS = 4;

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

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

export async function fetchHealth() {
  const res = await fetch(`${API_BASE_URL}/health`);
  return parseJsonOrThrow(res);
}

export async function fetchDocuments() {
  const res = await fetch(`${API_BASE_URL}/documents`);
  return parseJsonOrThrow(res);
}

export async function fetchIngestStatus(jobId) {
  const res = await fetch(`${API_BASE_URL}/ingest/status/${jobId}`);
  return parseJsonOrThrow(res);
}

export async function uploadPdf(
  file,
  { force = false, enableOcr = false, onProgress } = {}
) {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("force", String(force));
  formData.append("enable_ocr", String(enableOcr));

  const startRes = await fetch(`${API_BASE_URL}/ingest`, {
    method: "POST",
    body: formData,
  });
  const initial = await parseJsonOrThrow(startRes);

  // Backwards compatibility if an older sync backend responds directly
  if (!initial?.job_id) {
    return initial;
  }

  if (onProgress) {
    onProgress(initial);
  }

  let consecutiveErrors = 0;
  while (true) {
    await sleep(POLL_INTERVAL_MS);
    let job;
    try {
      job = await fetchIngestStatus(initial.job_id);
      consecutiveErrors = 0;
    } catch (err) {
      consecutiveErrors += 1;
      if (consecutiveErrors >= MAX_CONSECUTIVE_POLL_ERRORS) {
        throw err;
      }
      continue;
    }

    if (onProgress) {
      onProgress(job);
    }

    if (job.status === "done") {
      return job.result;
    }
    if (job.status === "error") {
      throw new Error(job.error || "PDF ingestion failed.");
    }
  }
}

export async function queryDocuments({
  question,
  mode = "hybrid_rerank",
  top_k = 5,
  document_ids = null,
}) {
  const payload = { question, mode, top_k };
  if (Array.isArray(document_ids) && document_ids.length > 0) {
    payload.document_ids = document_ids;
  }
  const res = await fetch(`${API_BASE_URL}/query`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return parseJsonOrThrow(res);
}
