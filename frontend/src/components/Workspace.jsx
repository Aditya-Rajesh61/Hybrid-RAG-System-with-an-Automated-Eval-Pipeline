import { useEffect, useRef, useState } from "react";
import { fetchDocuments, queryDocuments, uploadPdf } from "../api.js";

const PARSE_MODES = [
  {
    value: false,
    label: "Quick Parse",
    icon: "bi-lightning-charge",
    desc: "Fast extraction for digital PDFs & reports",
  },
  {
    value: true,
    label: "Deep Scan (OCR)",
    icon: "bi-eye",
    desc: "Reads scanned pages, diagrams & slides",
  },
];

const TECHNICAL_RETRIEVAL_MODES = [
  {
    value: "hybrid_rerank",
    shortLabel: "Hybrid + Rerank",
    label: "Precision (Hybrid + Rerank)",
    desc: "Default: pgvector + tsvector RRF, MiniLM cross-encoder reranker, refusal guardrail",
  },
  {
    value: "hybrid",
    shortLabel: "Hybrid RRF",
    label: "Balanced (Hybrid RRF)",
    desc: "Parallel pgvector + tsvector merged via Reciprocal Rank Fusion",
  },
  {
    value: "vector",
    shortLabel: "Vector Only",
    label: "Fast Search (Vector Only)",
    desc: "Dense pgvector cosine similarity baseline",
  },
];

const SAMPLE_QUERIES = [
  "Explain the main concepts covered in this document.",
  "Summarize the key sections and takeaways.",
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
      <span key={idx}>
        {nums.map((num) => (
          <button
            key={`${idx}-${num}`}
            type="button"
            className="btn btn-primary btn-sm rag-citation-btn"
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
  const activeModeMeta =
    TECHNICAL_RETRIEVAL_MODES.find((m) => m.value === mode) ||
    TECHNICAL_RETRIEVAL_MODES[0];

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
          text: `${res.filename} is already indexed (check "Replace if already uploaded" to re-index).`,
        });
      } else {
        const ocrNote =
          res.ocr_pages > 0
            ? ` · ${res.ocr_pages} page${res.ocr_pages === 1 ? "" : "s"} OCR`
            : "";
        setUploadStatus({
          type: "success",
          text: `Indexed ${res.filename} (${res.chunks_inserted} chunks${ocrNote}) in ${res.duration_sec}s.`,
        });
      }
      setSelectedFile(null);
      if (fileInputRef.current) fileInputRef.current.value = "";
      await Promise.all([loadDocuments(), onRefreshHealth()]);
    } catch (err) {
      setUploadStatus({
        type: "danger",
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
    <div className="min-vh-100 d-flex flex-column bg-body-tertiary">
      {/* Top Navbar */}
      <nav className="navbar sticky-top bg-body border-bottom py-2 shadow-sm">
        <div className="container-fluid px-3 px-lg-4">
          <div className="d-flex align-items-center gap-3">
            <button
              type="button"
              className="btn btn-link text-decoration-none text-body p-0 d-inline-flex align-items-center gap-2 fw-semibold"
              onClick={onBackToLanding}
              title="Back to overview"
            >
              <span className="rag-brand-icon bg-primary text-white">
                <i className="bi bi-layers-half" aria-hidden="true" />
              </span>
              <span>Hybrid RAG</span>
            </button>

            <span className="vr d-none d-sm-inline-block" />

            <div className="d-none d-sm-inline-flex align-items-center gap-2 small text-body-secondary">
              <span
                className={`rag-status-dot ${health ? "bg-success" : healthError ? "bg-danger" : "bg-warning"}`}
                aria-hidden="true"
              />
              <span className="font-mono">
                {health
                  ? `${health.documents} doc${health.documents === 1 ? "" : "s"} · ${health.chunks} chunks`
                  : healthError || "Connecting…"}
              </span>
            </div>
          </div>

          <div className="d-flex align-items-center gap-2">
            <button
              type="button"
              className="btn btn-outline-primary btn-sm d-inline-flex align-items-center gap-1"
              onClick={() => setShowMoreInfo(true)}
            >
              <i className="bi bi-sliders" aria-hidden="true" />
              <span className="d-none d-md-inline">{activeModeMeta.shortLabel}</span>
              <span className="d-md-none">Settings</span>
            </button>

            <button
              type="button"
              className="btn btn-outline-secondary btn-sm d-none d-sm-inline-flex align-items-center gap-1"
              onClick={onBackToLanding}
            >
              <i className="bi bi-house" aria-hidden="true" />
              <span>Overview</span>
            </button>

            <button
              type="button"
              className="btn btn-outline-secondary btn-sm"
              onClick={onToggleTheme}
              aria-label="Toggle color theme"
              title={theme === "dark" ? "Switch to light mode" : "Switch to dark mode"}
            >
              <i
                className={`bi ${theme === "dark" ? "bi-sun-fill" : "bi-moon-stars-fill"}`}
                aria-hidden="true"
              />
            </button>
          </div>
        </div>
      </nav>

      {/* Main 3-Column Bootstrap Workspace */}
      <div className="container-fluid px-3 px-lg-4 py-3 flex-grow-1">
        <div className="row g-3 align-items-start">
          {/* LEFT COLUMN: Upload & Document Library */}
          <aside className="col-12 col-lg-3">
            <div className="card border shadow-sm">
              <div className="card-header bg-transparent d-flex align-items-center justify-content-between py-2.5">
                <span className="fw-semibold small text-uppercase tracking-wide d-inline-flex align-items-center gap-2">
                  <i className="bi bi-folder2-open text-primary" aria-hidden="true" />
                  Documents
                </span>
                <span className="badge rounded-pill text-bg-secondary font-mono">
                  {documents.length}
                </span>
              </div>

              <div className="card-body">
                <form onSubmit={handleUpload} className="d-grid gap-3">
                  <div>
                    <label htmlFor="pdf-upload" className="form-label small fw-medium mb-1">
                      Upload PDF
                    </label>
                    <input
                      id="pdf-upload"
                      ref={fileInputRef}
                      type="file"
                      className="form-control form-control-sm"
                      accept=".pdf,application/pdf"
                      disabled={uploading}
                      onChange={(e) => setSelectedFile(e.target.files?.[0] || null)}
                    />
                  </div>

                  <div role="radiogroup" aria-label="PDF scan mode" className="d-grid gap-2">
                    {PARSE_MODES.map((pm) => {
                      const isActive = enableOcr === pm.value;
                      return (
                        <button
                          key={pm.label}
                          type="button"
                          role="radio"
                          aria-checked={isActive}
                          disabled={uploading}
                          className={`btn btn-sm rag-mode-card p-2 border ${
                            isActive
                              ? "border-primary bg-primary bg-opacity-10 text-body"
                              : "bg-body-tertiary text-body-secondary"
                          }`}
                          onClick={() => setEnableOcr(pm.value)}
                        >
                          <div className="d-flex align-items-center gap-2 fw-semibold small">
                            <i className={`bi ${pm.icon} text-primary`} aria-hidden="true" />
                            <span>{pm.label}</span>
                          </div>
                          <div className="text-body-secondary mt-1" style={{ fontSize: "0.75rem" }}>
                            {pm.desc}
                          </div>
                        </button>
                      );
                    })}
                  </div>

                  <div className="form-check">
                    <input
                      id="force-ingest-check"
                      className="form-check-input"
                      type="checkbox"
                      checked={forceIngest}
                      disabled={uploading}
                      onChange={(e) => setForceIngest(e.target.checked)}
                    />
                    <label className="form-check-label small text-body-secondary" htmlFor="force-ingest-check">
                      Replace if already uploaded
                    </label>
                  </div>

                  <button
                    type="submit"
                    className="btn btn-primary btn-sm fw-medium d-inline-flex align-items-center justify-content-center gap-2"
                    disabled={!selectedFile || uploading}
                  >
                    {uploading ? (
                      <>
                        <span className="spinner-border spinner-border-sm" aria-hidden="true" />
                        <span>Processing…</span>
                      </>
                    ) : (
                      <>
                        <i className="bi bi-cloud-arrow-up" aria-hidden="true" />
                        <span>Upload &amp; Index PDF</span>
                      </>
                    )}
                  </button>
                </form>

                {uploading && uploadProgress && (
                  <div className="mt-3 p-2 rounded bg-body-tertiary border">
                    <div className="d-flex justify-content-between small mb-1">
                      <span className="text-truncate me-2">{uploadProgress.detail}</span>
                      <span className="font-mono text-body-secondary">
                        {uploadProgress.progress}%
                      </span>
                    </div>
                    <div
                      className="progress"
                      style={{ height: "6px" }}
                      role="progressbar"
                      aria-valuenow={uploadProgress.progress}
                      aria-valuemin={0}
                      aria-valuemax={100}
                    >
                      <div
                        className="progress-bar progress-bar-striped progress-bar-animated"
                        style={{ width: `${Math.max(5, uploadProgress.progress)}%` }}
                      />
                    </div>
                  </div>
                )}

                {uploadStatus && (
                  <div
                    className={`alert alert-${uploadStatus.type} py-2 px-3 small mt-3 mb-0`}
                    role="alert"
                  >
                    {uploadStatus.text}
                  </div>
                )}
              </div>

              <div className="border-top">
                <div className="px-3 py-2 bg-body-tertiary small fw-medium text-body-secondary d-flex justify-content-between">
                  <span>Indexed Files</span>
                  <span className="font-mono">Chunks</span>
                </div>
                <div className="rag-doc-list-scroll">
                  {docsLoading ? (
                    <div className="p-3 small text-body-secondary">
                      <span className="spinner-border spinner-border-sm me-2" aria-hidden="true" />
                      Loading documents…
                    </div>
                  ) : documents.length === 0 ? (
                    <div className="p-3 small text-body-secondary">
                      No PDFs indexed yet.
                    </div>
                  ) : (
                    <ul className="list-group list-group-flush">
                      {documents.map((doc) => (
                        <li
                          key={doc.id}
                          className="list-group-item d-flex justify-content-between align-items-center gap-2 py-2 px-3"
                        >
                          <span
                            className="small text-truncate d-inline-flex align-items-center gap-2"
                            title={doc.filename}
                          >
                            <i className="bi bi-file-earmark-text text-primary flex-shrink-0" aria-hidden="true" />
                            <span className="text-truncate">{doc.filename}</span>
                          </span>
                          <span className="badge text-bg-light border text-body-secondary font-mono flex-shrink-0">
                            {doc.chunk_count}
                          </span>
                        </li>
                      ))}
                    </ul>
                  )}
                </div>
              </div>
            </div>
          </aside>

          {/* CENTER COLUMN: Query, Grounded Answer & Recent History */}
          <main className="col-12 col-lg-5 d-grid gap-3">
            {/* Query Card */}
            <div className="card border shadow-sm">
              <div className="card-body">
                <form onSubmit={handleSubmitQuery}>
                  <div className="d-flex justify-content-between align-items-center mb-2">
                    <label htmlFor="rag-question" className="form-label fw-semibold mb-0">
                      Ask your documents
                    </label>
                    <span className="badge text-bg-light border text-body-secondary font-mono fw-normal">
                      {activeModeMeta.shortLabel} · top-{topK}
                    </span>
                  </div>

                  <textarea
                    id="rag-question"
                    className="form-control mb-2"
                    rows={3}
                    placeholder="Ask any question about your uploaded PDFs… (Press Enter to search)"
                    value={question}
                    onChange={(e) => setQuestion(e.target.value)}
                    onKeyDown={handleKeyDown}
                  />

                  <div className="d-flex flex-wrap justify-content-between align-items-center gap-2">
                    <span className="small text-body-secondary">
                      <i className="bi bi-info-circle me-1" aria-hidden="true" />
                      Answers include clickable page citations.
                    </span>
                    <button
                      type="submit"
                      className="btn btn-primary px-4 d-inline-flex align-items-center gap-2"
                      disabled={!question.trim() || querying}
                    >
                      {querying ? (
                        <>
                          <span className="spinner-border spinner-border-sm" aria-hidden="true" />
                          <span>Searching…</span>
                        </>
                      ) : (
                        <>
                          <i className="bi bi-send-fill" aria-hidden="true" />
                          <span>Ask</span>
                        </>
                      )}
                    </button>
                  </div>
                </form>

                <div className="mt-3 pt-2 border-top d-flex flex-wrap align-items-center gap-1.5">
                  <span className="small text-body-secondary me-1">Try:</span>
                  {SAMPLE_QUERIES.map((sq, idx) => (
                    <button
                      key={idx}
                      type="button"
                      className="btn btn-outline-secondary btn-sm rounded-pill py-0.5 px-2.5"
                      style={{ fontSize: "0.78rem" }}
                      disabled={querying}
                      onClick={() => {
                        setQuestion(sq);
                        runQuery(sq);
                      }}
                    >
                      {sq}
                    </button>
                  ))}
                </div>
              </div>
            </div>

            {queryError && (
              <div className="alert alert-danger d-flex align-items-center gap-2 mb-0" role="alert">
                <i className="bi bi-exclamation-triangle-fill" aria-hidden="true" />
                <span>{queryError}</span>
              </div>
            )}

            {/* Answer Card */}
            {activeResult ? (
              <article className="card border shadow-sm">
                <div className="card-header bg-transparent d-flex justify-content-between align-items-start gap-2 py-3">
                  <h2 className="h6 fw-semibold mb-0 lh-base">
                    {activeResult.question}
                  </h2>
                  <button
                    type="button"
                    className="btn btn-outline-secondary btn-sm flex-shrink-0"
                    onClick={() => setShowMoreInfo(true)}
                  >
                    <i className="bi bi-activity me-1" aria-hidden="true" />
                    Telemetry
                  </button>
                </div>

                <div className="card-body">
                  {activeResult.refused && (
                    <div className="alert alert-warning d-flex align-items-start gap-2 py-2 px-3 small mb-3">
                      <i className="bi bi-shield-exclamation mt-0.5" aria-hidden="true" />
                      <span>
                        <strong>Guardrail triggered:</strong> Not enough relevant
                        evidence was found in your uploaded documents to answer
                        this reliably.
                      </span>
                    </div>
                  )}

                  <div className="rag-answer-text">
                    {renderAnswerWithCitations(
                      activeResult.answer,
                      handleSelectCitation
                    )}
                  </div>
                </div>

                {activeResult.latency && (
                  <div className="card-footer bg-body-tertiary d-flex flex-wrap gap-2 align-items-center font-mono small text-body-secondary py-2">
                    <span className="badge text-bg-light border text-body-secondary fw-normal">
                      {activeResult.mode}
                    </span>
                    <span className="badge text-bg-light border text-body-secondary fw-normal">
                      {activeResult.model}
                    </span>
                    <span className="ms-auto">
                      Total: <strong>{activeResult.latency.total_ms}ms</strong>
                    </span>
                  </div>
                )}
              </article>
            ) : (
              <div className="card border shadow-sm text-center py-5 px-4">
                <div className="text-primary mb-2">
                  <i className="bi bi-chat-square-quote fs-2" aria-hidden="true" />
                </div>
                <p className="fw-semibold mb-1">Ready when you are</p>
                <p className="small text-body-secondary mb-0">
                  Upload a PDF on the left or ask a question about an already
                  indexed document above. Ranked passages and page citations will
                  appear on the right.
                </p>
              </div>
            )}

            {/* Recent Questions History */}
            {history.length > 1 && (
              <div className="card border shadow-sm">
                <div className="card-header bg-transparent d-flex justify-content-between align-items-center py-2">
                  <span className="fw-semibold small text-uppercase">
                    Recent Questions
                  </span>
                  <span className="badge rounded-pill text-bg-secondary font-mono">
                    {history.length}
                  </span>
                </div>
                <div className="list-group list-group-flush">
                  {history.map((item, idx) => (
                    <button
                      key={idx}
                      type="button"
                      className={`list-group-item list-group-item-action d-flex justify-content-between align-items-center gap-2 py-2 ${
                        idx === activeIndex ? "active" : ""
                      }`}
                      onClick={() => {
                        setActiveIndex(idx);
                        setActiveCitation(null);
                      }}
                    >
                      <span className="small text-truncate">{item.question}</span>
                      {item.refused && (
                        <span className="badge text-bg-warning font-mono flex-shrink-0">
                          refused
                        </span>
                      )}
                    </button>
                  ))}
                </div>
              </div>
            )}
          </main>

          {/* RIGHT COLUMN: Sources Inspector */}
          <aside className="col-12 col-lg-4">
            <div className="card border shadow-sm">
              <div className="card-header bg-transparent d-flex align-items-center justify-content-between py-2.5">
                <span className="fw-semibold small text-uppercase d-inline-flex align-items-center gap-2">
                  <i className="bi bi-journal-bookmark text-primary" aria-hidden="true" />
                  Sources
                </span>
                <span className="badge rounded-pill text-bg-secondary font-mono">
                  {activeResult ? activeResult.sources.length : 0}
                </span>
              </div>

              <div className="card-body rag-sources-scroll">
                {!activeResult || activeResult.sources.length === 0 ? (
                  <p className="small text-body-secondary mb-0">
                    Cited passages and exact page numbers will appear here after
                    you run a query.
                  </p>
                ) : (
                  <div className="d-grid gap-3">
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
                          className={`card border rag-source-card ${
                            isHighlighted ? "rag-highlighted bg-primary bg-opacity-10" : "bg-body-tertiary"
                          }`}
                        >
                          <div className="card-body p-3">
                            <div className="d-flex justify-content-between align-items-center gap-2 mb-2">
                              <div className="d-flex align-items-center gap-2 min-w-0">
                                <span className="badge text-bg-primary font-mono">
                                  [{src.citation_id}]
                                </span>
                                <span
                                  className="small fw-medium text-truncate"
                                  title={src.filename}
                                >
                                  {src.filename}
                                </span>
                              </div>
                              <span className="badge text-bg-light border text-body-secondary font-mono flex-shrink-0">
                                Page {src.page_number ?? "?"}
                              </span>
                            </div>

                            <p className="rag-source-text text-body-secondary mb-2">
                              {preview}
                            </p>

                            <div className="d-flex justify-content-between align-items-center">
                              {src.content.length > 280 ? (
                                <button
                                  type="button"
                                  className="btn btn-link btn-sm p-0 text-decoration-none"
                                  onClick={() => toggleChunkExpand(src.chunk_id)}
                                >
                                  {isExpanded ? "Show less" : "Show full passage"}
                                </button>
                              ) : (
                                <span />
                              )}

                              {src.rerank_score != null && (
                                <span className="font-mono text-body-tertiary" style={{ fontSize: "0.72rem" }}>
                                  rerank: {src.rerank_score}
                                </span>
                              )}
                            </div>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>
            </div>
          </aside>
        </div>
      </div>

      {/* TECHNICAL DETAILS & RETRIEVAL SETTINGS MODAL */}
      {showMoreInfo && (
        <div
          className="modal fade show d-block rag-modal-backdrop"
          tabIndex={-1}
          role="dialog"
          aria-modal="true"
          aria-labelledby="more-info-title"
          onClick={() => setShowMoreInfo(false)}
        >
          <div
            className="modal-dialog modal-lg modal-dialog-scrollable modal-dialog-centered"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="modal-content border shadow-lg">
              <div className="modal-header">
                <div>
                  <h2 id="more-info-title" className="modal-title h5 fw-semibold">
                    Technical Details &amp; Retrieval Controls
                  </h2>
                  <p className="small text-body-secondary mb-0">
                    Pipeline architecture, per-chunk retrieval telemetry, and search mode
                  </p>
                </div>
                <button
                  type="button"
                  className="btn-close"
                  aria-label="Close"
                  onClick={() => setShowMoreInfo(false)}
                />
              </div>

              <div className="modal-body d-grid gap-4">
                {/* System Architecture */}
                <section>
                  <h3 className="h6 fw-semibold text-uppercase text-body-secondary mb-2">
                    System Architecture
                  </h3>
                  <div className="row g-2">
                    <div className="col-md-4">
                      <div className="p-3 rounded border bg-body-tertiary h-100 small">
                        <div className="fw-semibold mb-1">Parsing &amp; OCR</div>
                        <div className="text-body-secondary">
                          Batched <code>pymupdf4llm</code> Markdown extraction + optional
                          Gemini Vision OCR on image-only pages.
                        </div>
                      </div>
                    </div>
                    <div className="col-md-4">
                      <div className="p-3 rounded border bg-body-tertiary h-100 small">
                        <div className="fw-semibold mb-1">Indexing &amp; Storage</div>
                        <div className="text-body-secondary">
                          384-dim <code>bge-small-en-v1.5</code> embeddings in PostgreSQL 16 (
                          <code>pgvector</code> HNSW + <code>tsvector</code> GIN).
                          {health ? ` (${health.documents} docs · ${health.chunks} chunks)` : ""}
                        </div>
                      </div>
                    </div>
                    <div className="col-md-4">
                      <div className="p-3 rounded border bg-body-tertiary h-100 small">
                        <div className="fw-semibold mb-1">Retrieval &amp; Guardrail</div>
                        <div className="text-body-secondary">
                          Parallel vector + keyword search fused via RRF, reranked by{" "}
                          <code>ms-marco-MiniLM-L-6-v2</code> with a confidence threshold.
                        </div>
                      </div>
                    </div>
                  </div>
                </section>

                {/* Last Query Telemetry */}
                {activeResult && (
                  <section>
                    <h3 className="h6 fw-semibold text-uppercase text-body-secondary mb-2">
                      Last Query Telemetry
                    </h3>
                    <div className="d-flex flex-wrap gap-2 font-mono small mb-3">
                      <span className="badge text-bg-light border text-body-secondary fw-normal">
                        mode: {activeResult.mode}
                      </span>
                      <span className="badge text-bg-light border text-body-secondary fw-normal">
                        model: {activeResult.model}
                      </span>
                      <span className="badge text-bg-light border text-body-secondary fw-normal">
                        ret: {activeResult.latency.retrieval_ms}ms
                      </span>
                      {activeResult.latency.rerank_ms > 0 && (
                        <span className="badge text-bg-light border text-body-secondary fw-normal">
                          rerank: {activeResult.latency.rerank_ms}ms
                        </span>
                      )}
                      <span className="badge text-bg-light border text-body-secondary fw-normal">
                        gen: {activeResult.latency.generation_ms}ms
                      </span>
                      <span className="badge text-bg-primary fw-normal">
                        total: {activeResult.latency.total_ms}ms
                      </span>
                      {activeResult.refused && (
                        <span className="badge text-bg-warning">refused</span>
                      )}
                    </div>

                    {activeResult.sources.length > 0 && (
                      <div className="table-responsive">
                        <table className="table table-sm table-striped table-bordered font-mono small mb-0">
                          <thead>
                            <tr>
                              <th>Cite</th>
                              <th>Page</th>
                              <th>Vec Rank</th>
                              <th>KW Rank</th>
                              <th>RRF</th>
                              <th>Rerank</th>
                            </tr>
                          </thead>
                          <tbody>
                            {activeResult.sources.map((src) => (
                              <tr key={`${src.citation_id}-${src.chunk_id}`}>
                                <td>[{src.citation_id}]</td>
                                <td>{src.page_number ?? "?"}</td>
                                <td>{src.vector_rank != null ? `#${src.vector_rank}` : "—"}</td>
                                <td>{src.keyword_rank != null ? `#${src.keyword_rank}` : "—"}</td>
                                <td>{src.rrf_score != null ? src.rrf_score : "—"}</td>
                                <td>{src.rerank_score != null ? src.rerank_score : src.score}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    )}
                  </section>
                )}

                {/* Advanced Retrieval Settings */}
                <section>
                  <h3 className="h6 fw-semibold text-uppercase text-body-secondary mb-2">
                    Retrieval Settings
                  </h3>
                  <div className="d-grid gap-2 mb-3" role="radiogroup" aria-label="Retrieval mode">
                    {TECHNICAL_RETRIEVAL_MODES.map((m) => (
                      <button
                        key={m.value}
                        type="button"
                        role="radio"
                        aria-checked={mode === m.value}
                        className={`btn btn-sm rag-mode-card p-2.5 border ${
                          mode === m.value
                            ? "border-primary bg-primary bg-opacity-10 text-body"
                            : "bg-body-tertiary text-body-secondary"
                        }`}
                        onClick={() => setMode(m.value)}
                      >
                        <div className="fw-semibold small">{m.label}</div>
                        <div className="text-body-secondary" style={{ fontSize: "0.78rem" }}>
                          {m.desc}
                        </div>
                      </button>
                    ))}
                  </div>

                  <div className="d-flex justify-content-between align-items-center">
                    <span className="small text-body-secondary">Top-K retrieved chunks</span>
                    <div className="btn-group btn-group-sm" role="group" aria-label="Top K chunks">
                      {[3, 5, 8].map((k) => (
                        <button
                          key={k}
                          type="button"
                          className={`btn font-mono ${
                            topK === k ? "btn-primary" : "btn-outline-secondary"
                          }`}
                          onClick={() => setTopK(k)}
                        >
                          {k}
                        </button>
                      ))}
                    </div>
                  </div>
                </section>
              </div>

              <div className="modal-footer">
                <button
                  type="button"
                  className="btn btn-primary btn-sm px-4"
                  onClick={() => setShowMoreInfo(false)}
                >
                  Done
                </button>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
