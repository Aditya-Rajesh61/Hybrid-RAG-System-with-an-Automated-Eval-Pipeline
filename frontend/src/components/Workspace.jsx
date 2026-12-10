import { useEffect, useRef, useState } from "react";
import { fetchDocuments, queryDocuments, uploadPdf } from "../api.js";

const RETRIEVAL_MODES = [
  {
    value: "hybrid_rerank",
    label: "Hybrid + Rerank",
    tag: "v3",
    desc: "pgvector + tsvector RRF, cross-encoder rerank, refusal guardrail",
  },
  {
    value: "hybrid",
    label: "Hybrid RRF",
    tag: "v2",
    desc: "Parallel pgvector cosine + tsvector full-text merged via RRF",
  },
  {
    value: "vector",
    label: "Vector Only",
    tag: "v1",
    desc: "Dense pgvector cosine similarity baseline",
  },
];

const SAMPLE_QUERIES = [
  "What were PepsiCo's total Net Revenue and Operating Profit for 2025 and 2024?",
  "What was PepsiCo's diluted earnings per share (EPS) for 2025 and 2024?",
  "What is the recipe for chocolate chip cookies?",
];

function renderAnswerWithCitations(answer, onSelectCitation) {
  if (!answer) return null;
  const parts = answer.split(/(\[\d+(?:\s*,\s*\d+)*\])/g);

  return parts.map((part, idx) => {
    const match = part.match(/^\[(\d+(?:\s*,\s*\d+)*)\]$/);
    if (!match) {
      return <span key={idx}>{part}</span>;
    }

    const nums = match[1].split(",").map((n) => Number(n.trim()));
    return (
      <span key={idx} className="citation-group">
        {nums.map((num) => (
          <button
            key={`${idx}-${num}`}
            type="button"
            className="citation-chip mono"
            onClick={() => onSelectCitation(num)}
            title={`Inspect source [${num}]`}
          >
            [{num}]
          </button>
        ))}
      </span>
    );
  });
}

export default function Workspace({
  theme,
  onToggleTheme,
  health,
  healthError,
  onRefreshHealth,
  onBackToLanding,
}) {
  const [documents, setDocuments] = useState([]);
  const [docsLoading, setDocsLoading] = useState(false);

  const [selectedFile, setSelectedFile] = useState(null);
  const [forceIngest, setForceIngest] = useState(false);
  const [enableOcr, setEnableOcr] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(null);
  const [uploadStatus, setUploadStatus] = useState(null);

  const [mode, setMode] = useState("hybrid_rerank");
  const [topK, setTopK] = useState(5);
  const [question, setQuestion] = useState("");
  const [querying, setQuerying] = useState(false);
  const [queryError, setQueryError] = useState(null);

  const [history, setHistory] = useState([]);
  const [activeIndex, setActiveIndex] = useState(0);
  const [activeCitation, setActiveCitation] = useState(null);
  const [expandedChunks, setExpandedChunks] = useState({});

  const fileInputRef = useRef(null);
  const sourceRefs = useRef({});

  const loadDocuments = async () => {
    setDocsLoading(true);
    try {
      const list = await fetchDocuments();
      setDocuments(list);
    } catch {
      setDocuments([]);
    } finally {
      setDocsLoading(false);
    }
  };

  useEffect(() => {
    loadDocuments();
  }, []);

  const activeResult = history[activeIndex] || null;

  const handleUpload = async (e) => {
    e.preventDefault();
    if (!selectedFile) return;

    setUploading(true);
    setUploadStatus(null);
    setUploadProgress({ detail: `Uploading ${selectedFile.name}…`, progress: 0 });
    try {
      const res = await uploadPdf(selectedFile, {
        force: forceIngest,
        enableOcr,
        onProgress: (job) => {
          setUploadProgress({
            detail: job.detail || "Processing…",
            progress: typeof job.progress === "number" ? job.progress : 0,
          });
        },
      });
      if (res.skipped) {
        setUploadStatus({
          type: "info",
          text: `${res.filename} is already indexed (enable Force to re-ingest).`,
        });
      } else {
        const ocrNote =
          res.ocr_pages > 0 ? ` · ${res.ocr_pages} page${res.ocr_pages === 1 ? "" : "s"} OCR'd` : "";
        setUploadStatus({
          type: "ok",
          text: `Indexed ${res.filename}: ${res.chunks_inserted} chunks${ocrNote} in ${res.duration_sec}s.`,
        });
      }
      setSelectedFile(null);
      if (fileInputRef.current) fileInputRef.current.value = "";
      await Promise.all([loadDocuments(), onRefreshHealth()]);
    } catch (err) {
      setUploadStatus({
        type: "error",
        text: err.message || "Upload failed.",
      });
    } finally {
      setUploading(false);
      setUploadProgress(null);
    }
  };

  const runQuery = async (overrideQuestion) => {
    const q = (overrideQuestion ?? question).trim();
    if (!q || querying) return;

    setQuerying(true);
    setQueryError(null);
    setActiveCitation(null);
    setExpandedChunks({});

    try {
      const result = await queryDocuments({
        question: q,
        mode,
        top_k: topK,
      });
      setHistory((prev) => [result, ...prev]);
      setActiveIndex(0);
    } catch (err) {
      setQueryError(err.message || "Query failed.");
    } finally {
      setQuerying(false);
    }
  };

  const handleSubmitQuery = (e) => {
    e.preventDefault();
    runQuery();
  };

  const handleKeyDown = (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      runQuery();
    }
  };

  const handleSelectCitation = (citationId) => {
    setActiveCitation(citationId);
    const el = sourceRefs.current[citationId];
    if (el) {
      el.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  };

  const toggleChunkExpand = (chunkId) => {
    setExpandedChunks((prev) => ({
      ...prev,
      [chunkId]: !prev[chunkId],
    }));
  };

  return (
    <div className="workspace-shell">
      <header className="topbar">
        <div className="topbar-left">
          <button
            type="button"
            className="brand-button"
            onClick={onBackToLanding}
            title="Back to overview"
          >
            <span className="brand-mark" aria-hidden="true" />
            <span className="brand-name">Hybrid RAG</span>
          </button>
          <span className="divider-v" aria-hidden="true" />
          <div className="status-inline">
            <span
              className={`status-dot ${health ? "ok" : "err"}`}
              aria-hidden="true"
            />
            <span className="mono status-text">
              {health
                ? `${health.documents} doc${health.documents === 1 ? "" : "s"} · ${health.chunks} chunks`
                : healthError || "API offline"}
            </span>
          </div>
        </div>

        <div className="topbar-right">
          <button
            type="button"
            className="btn-ghost"
            onClick={onBackToLanding}
          >
            Overview
          </button>
          <button
            type="button"
            className="btn-ghost"
            onClick={onToggleTheme}
          >
            {theme === "dark" ? "Light mode" : "Dark mode"}
          </button>
        </div>
      </header>

      <div className="workspace-grid">
        {/* LEFT RAIL: Ingestion + Retrieval Config */}
        <aside className="rail">
          <section className="panel">
            <div className="panel-header">
              <h2>Documents</h2>
              <span className="mono muted">{documents.length}</span>
            </div>

            <form className="upload-form" onSubmit={handleUpload}>
              <label className="file-picker">
                <input
                  ref={fileInputRef}
                  type="file"
                  accept=".pdf,application/pdf"
                  onChange={(e) => setSelectedFile(e.target.files?.[0] || null)}
                />
                <span className="file-picker-label">
                  {selectedFile ? selectedFile.name : "Choose PDF file…"}
                </span>
              </label>

              <div className="upload-options">
                <label className="checkbox-row">
                  <input
                    type="checkbox"
                    checked={forceIngest}
                    disabled={uploading}
                    onChange={(e) => setForceIngest(e.target.checked)}
                  />
                  <span>Force re-ingest</span>
                </label>

                <label
                  className="checkbox-row"
                  title="Run Gemini Vision OCR on scanned or image-only pages (slower)"
                >
                  <input
                    type="checkbox"
                    checked={enableOcr}
                    disabled={uploading}
                    onChange={(e) => setEnableOcr(e.target.checked)}
                  />
                  <span>OCR image / scanned pages</span>
                </label>
              </div>

              <button
                type="submit"
                className="btn-secondary upload-submit"
                disabled={!selectedFile || uploading}
              >
                {uploading ? "Ingesting…" : "Upload & Index"}
              </button>
            </form>

            {uploading && uploadProgress && (
              <div className="progress-box">
                <div className="progress-head">
                  <span className="progress-detail">{uploadProgress.detail}</span>
                  <span className="mono muted small">
                    {uploadProgress.progress}%
                  </span>
                </div>
                <div className="progress-track" role="progressbar" aria-valuenow={uploadProgress.progress} aria-valuemin={0} aria-valuemax={100}>
                  <div
                    className="progress-fill"
                    style={{ width: `${Math.max(4, uploadProgress.progress)}%` }}
                  />
                </div>
              </div>
            )}

            {uploadStatus && (
              <p className={`notice notice-${uploadStatus.type}`}>
                {uploadStatus.text}
              </p>
            )}

            <div className="doc-list">
              {docsLoading ? (
                <p className="muted small">Loading documents…</p>
              ) : documents.length === 0 ? (
                <p className="muted small">No PDFs indexed yet.</p>
              ) : (
                documents.map((doc) => (
                  <div key={doc.id} className="doc-row">
                    <span className="doc-name" title={doc.filename}>
                      {doc.filename}
                    </span>
                    <span className="mono muted small">
                      {doc.chunk_count} chunks
                    </span>
                  </div>
                ))
              )}
            </div>
          </section>

          <section className="panel">
            <div className="panel-header">
              <h2>Retrieval Mode</h2>
            </div>

            <div className="mode-list" role="radiogroup" aria-label="Retrieval mode">
              {RETRIEVAL_MODES.map((m) => (
                <button
                  key={m.value}
                  type="button"
                  role="radio"
                  aria-checked={mode === m.value}
                  className={`mode-option ${mode === m.value ? "active" : ""}`}
                  onClick={() => setMode(m.value)}
                >
                  <div className="mode-option-top">
                    <span className="mode-label">{m.label}</span>
                    <span className="mono mode-tag">{m.tag}</span>
                  </div>
                  <span className="mode-desc">{m.desc}</span>
                </button>
              ))}
            </div>

            <div className="topk-row">
              <span className="small muted">Top-K chunks</span>
              <div className="segmented">
                {[3, 5, 8].map((k) => (
                  <button
                    key={k}
                    type="button"
                    className={`seg-btn mono ${topK === k ? "active" : ""}`}
                    onClick={() => setTopK(k)}
                  >
                    {k}
                  </button>
                ))}
              </div>
            </div>
          </section>
        </aside>

        {/* CENTER COLUMN: Structured Query & Grounded Answer */}
        <main className="center-col">
          <section className="panel query-panel">
            <form onSubmit={handleSubmitQuery}>
              <label htmlFor="rag-question" className="field-label">
                Query indexed documents
              </label>
              <textarea
                id="rag-question"
                className="query-input"
                rows={3}
                placeholder="Ask a factual, numerical, or policy question about your uploaded PDFs…"
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                onKeyDown={handleKeyDown}
              />

              <div className="query-actions">
                <span className="mono muted small">
                  Mode: {mode} · top_k={topK}
                </span>
                <button
                  type="submit"
                  className="btn-primary"
                  disabled={!question.trim() || querying}
                >
                  {querying ? "Running…" : "Run Query"}
                </button>
              </div>
            </form>

            <div className="sample-row">
              <span className="small muted">Examples:</span>
              {SAMPLE_QUERIES.map((sq, idx) => (
                <button
                  key={idx}
                  type="button"
                  className="sample-btn"
                  onClick={() => {
                    setQuestion(sq);
                    runQuery(sq);
                  }}
                >
                  {sq}
                </button>
              ))}
            </div>
          </section>

          {queryError && (
            <div className="panel notice notice-error">{queryError}</div>
          )}

          {activeResult ? (
            <article className="panel answer-panel">
              <div className="answer-meta">
                <div className="meta-pills">
                  <span className="pill mono">{activeResult.mode}</span>
                  <span className="pill mono">{activeResult.model}</span>
                  {activeResult.refused && (
                    <span className="pill pill-warn mono">refused</span>
                  )}
                </div>

                <div className="latency-strip mono">
                  <span>ret {activeResult.latency.retrieval_ms}ms</span>
                  {activeResult.latency.rerank_ms > 0 && (
                    <span>rerank {activeResult.latency.rerank_ms}ms</span>
                  )}
                  <span>gen {activeResult.latency.generation_ms}ms</span>
                  <strong>tot {activeResult.latency.total_ms}ms</strong>
                </div>
              </div>

              <h3 className="answer-question">{activeResult.question}</h3>

              {activeResult.refused && (
                <div className="notice notice-warn">
                  Confidence guardrail triggered: top cross-encoder score fell below
                  threshold, so LLM generation was skipped.
                </div>
              )}

              <div className="answer-body">
                {renderAnswerWithCitations(
                  activeResult.answer,
                  handleSelectCitation
                )}
              </div>
            </article>
          ) : (
            <section className="panel empty-state">
              <p className="empty-title">No query run yet</p>
              <p className="muted small">
                Submit a question above or select an example to inspect grounded
                answers, inline citations, and per-chunk retrieval scores.
              </p>
            </section>
          )}

          {history.length > 1 && (
            <section className="panel history-panel">
              <div className="panel-header">
                <h2>Session Runs</h2>
                <span className="mono muted">{history.length}</span>
              </div>
              <div className="history-list">
                {history.map((item, idx) => (
                  <button
                    key={idx}
                    type="button"
                    className={`history-row ${idx === activeIndex ? "active" : ""}`}
                    onClick={() => {
                      setActiveIndex(idx);
                      setActiveCitation(null);
                    }}
                  >
                    <span className="history-q">{item.question}</span>
                    <span className="mono muted small">
                      {item.mode} · {item.latency.total_ms}ms
                    </span>
                  </button>
                ))}
              </div>
            </section>
          )}
        </main>

        {/* RIGHT COLUMN: Chunk & Score Inspector */}
        <aside className="inspector">
          <div className="panel inspector-panel">
            <div className="panel-header">
              <h2>Chunk &amp; Score Inspector</h2>
              <span className="mono muted">
                {activeResult ? `${activeResult.sources.length} chunks` : "0"}
              </span>
            </div>

            {!activeResult || activeResult.sources.length === 0 ? (
              <p className="muted small">
                Retrieved chunks, page numbers, and RRF / cross-encoder scores will
                appear here after you run a query.
              </p>
            ) : (
              <div className="source-list">
                {activeResult.sources.map((src) => {
                  const isHighlighted = activeCitation === src.citation_id;
                  const isExpanded = !!expandedChunks[src.chunk_id];
                  const preview =
                    src.content.length > 280 && !isExpanded
                      ? `${src.content.slice(0, 280)}…`
                      : src.content;

                  return (
                    <div
                      key={`${src.citation_id}-${src.chunk_id}`}
                      ref={(el) => {
                        sourceRefs.current[src.citation_id] = el;
                      }}
                      className={`source-card ${isHighlighted ? "highlighted" : ""}`}
                    >
                      <div className="source-head">
                        <div className="source-id">
                          <span className="citation-badge mono">
                            [{src.citation_id}]
                          </span>
                          <span className="source-file" title={src.filename}>
                            {src.filename}
                          </span>
                        </div>
                        <span className="page-badge mono">
                          Page {src.page_number ?? "?"}
                        </span>
                      </div>

                      <div className="score-grid mono">
                        <span>score {src.score}</span>
                        {src.vector_rank != null && (
                          <span>vec #{src.vector_rank}</span>
                        )}
                        {src.keyword_rank != null && (
                          <span>kw #{src.keyword_rank}</span>
                        )}
                        {src.rrf_score != null && (
                          <span>rrf {src.rrf_score}</span>
                        )}
                        {src.rerank_score != null && (
                          <span>rerank {src.rerank_score}</span>
                        )}
                      </div>

                      <p className="source-text">{preview}</p>

                      {src.content.length > 280 && (
                        <button
                          type="button"
                          className="link-btn"
                          onClick={() => toggleChunkExpand(src.chunk_id)}
                        >
                          {isExpanded ? "Show less" : "Show full chunk"}
                        </button>
                      )}
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        </aside>
      </div>
    </div>
  );
}
