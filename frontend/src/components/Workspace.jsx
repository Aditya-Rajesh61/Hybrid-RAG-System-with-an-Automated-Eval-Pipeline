import { useEffect, useRef, useState } from "react";
import { fetchDocuments, queryDocuments, uploadPdf } from "../api.js";

const PARSE_MODES = [
  {
    value: false,
    label: "Quick Parse",
    desc: "Fast extraction for digital PDFs & reports",
  },
  {
    value: true,
    label: "Deep Scan (OCR)",
    desc: "Reads scanned pages, diagrams & handwritten slides",
  },
];

const TECHNICAL_RETRIEVAL_MODES = [
  {
    value: "hybrid_rerank",
    label: "Precision (Hybrid + Rerank)",
    desc: "Default: pgvector + tsvector RRF, MiniLM cross-encoder reranker, refusal guardrail",
  },
  {
    value: "hybrid",
    label: "Balanced (Hybrid RRF)",
    desc: "Parallel pgvector + tsvector merged via Reciprocal Rank Fusion",
  },
  {
    value: "vector",
    label: "Fast Search (Vector Only)",
    desc: "Dense pgvector cosine similarity baseline",
  },
];

const SAMPLE_QUERIES = [
  "Summarize the key financial highlights and revenue figures.",
  "What are the main risk factors mentioned in the document?",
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
            title={`Jump to source [${num}]`}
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
  const [showMoreInfo, setShowMoreInfo] = useState(false);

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

  useEffect(() => {
    if (!showMoreInfo) return undefined;
    const onKey = (e) => {
      if (e.key === "Escape") setShowMoreInfo(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [showMoreInfo]);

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
          text: `${res.filename} is already uploaded (check "Replace if already uploaded" to re-index).`,
        });
      } else {
        const ocrNote =
          res.ocr_pages > 0
            ? ` · ${res.ocr_pages} page${res.ocr_pages === 1 ? "" : "s"} scanned with OCR`
            : "";
        setUploadStatus({
          type: "ok",
          text: `Ready: ${res.filename} (${res.chunks_inserted} sections${ocrNote}) in ${res.duration_sec}s.`,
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
            <span className="status-text">
              {health
                ? `${health.documents} document${health.documents === 1 ? "" : "s"} ready`
                : healthError || "Connecting…"}
            </span>
          </div>
        </div>

        <div className="topbar-right">
          <button
            type="button"
            className="btn-ghost"
            onClick={() => setShowMoreInfo(true)}
          >
            More info
          </button>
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
        {/* LEFT RAIL: Upload & Documents */}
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
                  disabled={uploading}
                  onChange={(e) => setSelectedFile(e.target.files?.[0] || null)}
                />
                <span className="file-picker-label">
                  {selectedFile ? selectedFile.name : "Choose PDF file…"}
                </span>
              </label>

              <div
                className="mode-list"
                role="radiogroup"
                aria-label="PDF scan mode"
              >
                {PARSE_MODES.map((pm) => {
                  const isActive = enableOcr === pm.value;
                  return (
                    <button
                      key={pm.label}
                      type="button"
                      role="radio"
                      aria-checked={isActive}
                      disabled={uploading}
                      className={`mode-option ${isActive ? "active" : ""}`}
                      onClick={() => setEnableOcr(pm.value)}
                    >
                      <span className="mode-label">{pm.label}</span>
                      <span className="mode-desc">{pm.desc}</span>
                    </button>
                  );
                })}
              </div>

              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={forceIngest}
                  disabled={uploading}
                  onChange={(e) => setForceIngest(e.target.checked)}
                />
                <span>Replace if already uploaded</span>
              </label>

              <button
                type="submit"
                className="btn-primary upload-submit"
                disabled={!selectedFile || uploading}
              >
                {uploading ? "Processing…" : "Upload PDF"}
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
                <div
                  className="progress-track"
                  role="progressbar"
                  aria-valuenow={uploadProgress.progress}
                  aria-valuemin={0}
                  aria-valuemax={100}
                >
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
                <p className="muted small">No PDFs uploaded yet.</p>
              ) : (
                documents.map((doc) => (
                  <div key={doc.id} className="doc-row">
                    <span className="doc-name" title={doc.filename}>
                      {doc.filename}
                    </span>
                    <span className="mono muted small">
                      {doc.chunk_count}
                    </span>
                  </div>
                ))
              )}
            </div>
          </section>
        </aside>

        {/* CENTER COLUMN: Question & Grounded Answer */}
        <main className="center-col">
          <section className="panel query-panel">
            <form onSubmit={handleSubmitQuery}>
              <label htmlFor="rag-question" className="field-label">
                Ask your documents
              </label>
              <textarea
                id="rag-question"
                className="query-input"
                rows={3}
                placeholder="Ask a question about any uploaded PDF…"
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                onKeyDown={handleKeyDown}
              />

              <div className="query-actions">
                <span className="muted small">
                  Answers include clickable page citations.
                </span>
                <button
                  type="submit"
                  className="btn-primary"
                  disabled={!question.trim() || querying}
                >
                  {querying ? "Searching…" : "Ask"}
                </button>
              </div>
            </form>

            <div className="sample-row">
              <span className="small muted">Try:</span>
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
              <div className="answer-head">
                <h3 className="answer-question">{activeResult.question}</h3>
                <button
                  type="button"
                  className="btn-ghost"
                  onClick={() => setShowMoreInfo(true)}
                >
                  More info
                </button>
              </div>

              {activeResult.refused && (
                <div className="notice notice-warn">
                  Not enough relevant information was found in your uploaded
                  documents to answer this reliably.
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
              <p className="empty-title">Ready when you are</p>
              <p className="muted small">
                Upload a PDF on the left and ask a question above. Matching
                passages and page numbers will appear on the right.
              </p>
            </section>
          )}

          {history.length > 1 && (
            <section className="panel history-panel">
              <div className="panel-header">
                <h2>Recent Questions</h2>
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
                    {item.refused && (
                      <span className="pill pill-warn mono">not found</span>
                    )}
                  </button>
                ))}
              </div>
            </section>
          )}
        </main>

        {/* RIGHT COLUMN: Clean Sources Panel */}
        <aside className="inspector">
          <div className="panel inspector-panel">
            <div className="panel-header">
              <h2>Sources</h2>
              <span className="mono muted">
                {activeResult ? `${activeResult.sources.length}` : "0"}
              </span>
            </div>

            {!activeResult || activeResult.sources.length === 0 ? (
              <p className="muted small">
                Cited passages and page numbers will appear here after you ask a
                question.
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

                      <p className="source-text">{preview}</p>

                      {src.content.length > 280 && (
                        <button
                          type="button"
                          className="link-btn"
                          onClick={() => toggleChunkExpand(src.chunk_id)}
                        >
                          {isExpanded ? "Show less" : "Show full passage"}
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

      {/* MORE INFO MODAL: Technical Pipeline, Telemetry & Advanced Retrieval */}
      {showMoreInfo && (
        <div
          className="modal-backdrop"
          role="dialog"
          aria-modal="true"
          aria-labelledby="more-info-title"
          onClick={() => setShowMoreInfo(false)}
        >
          <div className="modal-card" onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <div>
                <h2 id="more-info-title">Technical Details</h2>
                <p className="muted small">
                  Pipeline architecture, retrieval telemetry, and advanced
                  settings
                </p>
              </div>
              <button
                type="button"
                className="btn-ghost"
                onClick={() => setShowMoreInfo(false)}
              >
                Close
              </button>
            </div>

            <div className="modal-body">
              <section className="info-section">
                <h3>System Architecture</h3>
                <div className="tech-grid">
                  <div className="tech-item">
                    <span className="tech-label">Parsing</span>
                    <span className="tech-value">
                      Quick Parse: batched <code className="mono">pymupdf4llm</code>{" "}
                      per-page Markdown. Deep Scan: selective{" "}
                      <code className="mono">gemini-3.5-flash-lite</code> Vision
                      OCR on image-only pages.
                    </span>
                  </div>
                  <div className="tech-item">
                    <span className="tech-label">Indexing &amp; Storage</span>
                    <span className="tech-value">
                      Local 384-dim <code className="mono">BAAI/bge-small-en-v1.5</code>{" "}
                      embeddings in PostgreSQL (<code className="mono">pgvector</code>{" "}
                      HNSW + <code className="mono">tsvector</code> GIN).
                      {health
                        ? ` Currently ${health.documents} docs · ${health.chunks} chunks.`
                        : ""}
                    </span>
                  </div>
                  <div className="tech-item">
                    <span className="tech-label">Retrieval &amp; Guardrail</span>
                    <span className="tech-value">
                      Parallel dense + keyword search fused via Reciprocal Rank
                      Fusion (RRF), reranked locally by{" "}
                      <code className="mono">cross-encoder/ms-marco-MiniLM-L-6-v2</code>{" "}
                      with a confidence refusal threshold.
                    </span>
                  </div>
                </div>
              </section>

              {activeResult && (
                <section className="info-section">
                  <h3>Last Query Telemetry</h3>
                  <div className="telemetry-pills mono">
                    <span className="pill">mode: {activeResult.mode}</span>
                    <span className="pill">model: {activeResult.model}</span>
                    <span className="pill">
                      ret: {activeResult.latency.retrieval_ms}ms
                    </span>
                    {activeResult.latency.rerank_ms > 0 && (
                      <span className="pill">
                        rerank: {activeResult.latency.rerank_ms}ms
                      </span>
                    )}
                    <span className="pill">
                      gen: {activeResult.latency.generation_ms}ms
                    </span>
                    <span className="pill">
                      total: {activeResult.latency.total_ms}ms
                    </span>
                    {activeResult.refused && (
                      <span className="pill pill-warn">refused</span>
                    )}
                  </div>

                  {activeResult.sources.length > 0 && (
                    <div className="score-table-wrap">
                      <table className="score-table mono">
                        <thead>
                          <tr>
                            <th>Cite</th>
                            <th>Page</th>
                            <th>Vec</th>
                            <th>KW</th>
                            <th>RRF</th>
                            <th>Rerank</th>
                          </tr>
                        </thead>
                        <tbody>
                          {activeResult.sources.map((src) => (
                            <tr key={`${src.citation_id}-${src.chunk_id}`}>
                              <td>[{src.citation_id}]</td>
                              <td>{src.page_number ?? "?"}</td>
                              <td>
                                {src.vector_rank != null
                                  ? `#${src.vector_rank}`
                                  : "—"}
                              </td>
                              <td>
                                {src.keyword_rank != null
                                  ? `#${src.keyword_rank}`
                                  : "—"}
                              </td>
                              <td>
                                {src.rrf_score != null ? src.rrf_score : "—"}
                              </td>
                              <td>
                                {src.rerank_score != null
                                  ? src.rerank_score
                                  : src.score}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </section>
              )}

              <section className="info-section">
                <h3>Advanced Retrieval Settings</h3>
                <div
                  className="mode-list"
                  role="radiogroup"
                  aria-label="Retrieval mode"
                >
                  {TECHNICAL_RETRIEVAL_MODES.map((m) => (
                    <button
                      key={m.value}
                      type="button"
                      role="radio"
                      aria-checked={mode === m.value}
                      className={`mode-option ${mode === m.value ? "active" : ""}`}
                      onClick={() => setMode(m.value)}
                    >
                      <span className="mode-label">{m.label}</span>
                      <span className="mode-desc">{m.desc}</span>
                    </button>
                  ))}
                </div>

                <div className="topk-row">
                  <span className="small muted">Top-K retrieved chunks</span>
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
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
