import { useEffect, useRef, useState } from "react";
import { fetchDocuments, queryDocuments, uploadPdf } from "../api.js";

const PARSE_MODES = [
  {
    value: false,
    label: "Quick Parse",
    icon: "bi-lightning-charge",
    desc: "Fast extraction for digital PDFs",
  },
  {
    value: true,
    label: "Deep Scan (OCR)",
    icon: "bi-eye",
    desc: "For scanned pages & slides",
  },
];

const TECHNICAL_RETRIEVAL_MODES = [
  {
    value: "hybrid_rerank",
    shortLabel: "Hybrid + Rerank",
    label: "Precision (Hybrid + Rerank)",
    desc: "Vector + keyword search with cross-encoder reranking and refusal guardrail",
  },
  {
    value: "hybrid",
    shortLabel: "Hybrid RRF",
    label: "Balanced (Hybrid RRF)",
    desc: "Parallel vector + keyword search merged via Reciprocal Rank Fusion",
  },
  {
    value: "vector",
    shortLabel: "Vector Only",
    label: "Fast Search (Vector Only)",
    desc: "Dense cosine similarity baseline",
  },
];

const SAMPLE_QUERIES = [
  "Summarize the main topics in this document.",
  "What are the key takeaways?",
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
  health,
  healthError,
  onRefreshHealth,
  onBackToLanding,
}) {
  const [documents, setDocuments] = useState([]);
  const [selectedDocIds, setSelectedDocIds] = useState([]);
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
      setSelectedDocIds((prev) => {
        const validIds = new Set(list.map((d) => d.id));
        const kept = prev.filter((id) => validIds.has(id));
        return kept;
      });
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

  const toggleDocSelection = (docId) => {
    setSelectedDocIds((prev) =>
      prev.includes(docId) ? prev.filter((id) => id !== docId) : [...prev, docId]
    );
  };

  const scopeLabel =
    selectedDocIds.length === 0 || selectedDocIds.length === documents.length
      ? `All PDFs (${documents.length})`
      : `${selectedDocIds.length} PDF${selectedDocIds.length === 1 ? "" : "s"} selected`;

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
          text: `${res.filename} is already indexed.`,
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

    const docIdsToFilter =
      selectedDocIds.length > 0 && selectedDocIds.length < documents.length
        ? selectedDocIds
        : null;

    try {
      const result = await queryDocuments({
        question: q,
        mode,
        top_k: topK,
        document_ids: docIdsToFilter,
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
    <div className="min-vh-100 d-flex flex-column">
      {/* Compact Top Navbar */}
      <nav className="navbar sticky-top bg-white border-bottom py-2">
        <div className="container-fluid px-3 px-lg-4">
          <div className="d-flex align-items-center gap-3">
            <button
              type="button"
              className="btn btn-link text-decoration-none text-dark p-0 d-inline-flex align-items-center gap-2 fw-semibold"
              onClick={onBackToLanding}
              title="Back to overview"
            >
              <span className="rag-brand-icon bg-primary text-white">
                <i className="bi bi-layers-half" aria-hidden="true" />
              </span>
              <span>Hybrid RAG</span>
            </button>

            <span className="vr d-none d-sm-inline-block" />

            <div className="d-none d-sm-inline-flex align-items-center gap-2 small text-secondary">
              <span
                className={`rag-status-dot ${health ? "bg-success" : healthError ? "bg-danger" : "bg-warning"}`}
                aria-hidden="true"
              />
              <span>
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
              <span>{activeModeMeta.shortLabel}</span>
            </button>

            <button
              type="button"
              className="btn btn-outline-secondary btn-sm d-none d-sm-inline-flex align-items-center gap-1"
              onClick={onBackToLanding}
            >
              <i className="bi bi-house" aria-hidden="true" />
              <span>Overview</span>
            </button>
          </div>
        </div>
      </nav>

      {/* Compact 3-Column Workspace */}
      <div className="container-fluid px-3 px-lg-4 py-3 flex-grow-1">
        <div className="row g-3 align-items-start">
          {/* LEFT COLUMN: Upload & Document Scope */}
          <aside className="col-12 col-lg-3">
            <div className="card border bg-white">
              <div className="card-header bg-white d-flex align-items-center justify-content-between py-2">
                <span className="fw-semibold small d-inline-flex align-items-center gap-2">
                  <i className="bi bi-folder2-open text-primary" aria-hidden="true" />
                  Documents
                </span>
                <span className="badge rounded-pill text-bg-light border text-secondary fw-normal">
                  {documents.length}
                </span>
              </div>

              <div className="card-body p-3">
                <form onSubmit={handleUpload} className="d-grid gap-2">
                  <input
                    id="pdf-upload"
                    ref={fileInputRef}
                    type="file"
                    className="form-control form-control-sm"
                    accept=".pdf,application/pdf"
                    disabled={uploading}
                    onChange={(e) => setSelectedFile(e.target.files?.[0] || null)}
                  />

                  <div role="radiogroup" aria-label="PDF scan mode" className="d-grid gap-1">
                    {PARSE_MODES.map((pm) => {
                      const isActive = enableOcr === pm.value;
                      return (
                        <button
                          key={pm.label}
                          type="button"
                          role="radio"
                          aria-checked={isActive}
                          disabled={uploading}
                          className={`btn btn-sm rag-mode-card py-1 px-2 border ${
                            isActive
                              ? "border-primary bg-primary bg-opacity-10 text-dark"
                              : "bg-light text-secondary"
                          }`}
                          onClick={() => setEnableOcr(pm.value)}
                        >
                          <div className="d-flex align-items-center gap-2 fw-medium small">
                            <i className={`bi ${pm.icon} text-primary`} aria-hidden="true" />
                            <span>{pm.label}</span>
                          </div>
                          <div className="text-secondary" style={{ fontSize: "0.74rem" }}>
                            {pm.desc}
                          </div>
                        </button>
                      );
                    })}
                  </div>

                  <div className="form-check mt-1">
                    <input
                      id="force-ingest-check"
                      className="form-check-input"
                      type="checkbox"
                      checked={forceIngest}
                      disabled={uploading}
                      onChange={(e) => setForceIngest(e.target.checked)}
                    />
                    <label className="form-check-label small text-secondary" htmlFor="force-ingest-check">
                      Replace if already uploaded
                    </label>
                  </div>

                  <button
                    type="submit"
                    className="btn btn-primary btn-sm d-inline-flex align-items-center justify-content-center gap-2"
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
                        <span>Upload PDF</span>
                      </>
                    )}
                  </button>
                </form>

                {uploading && uploadProgress && (
                  <div className="mt-2 p-2 rounded bg-light border">
                    <div className="d-flex justify-content-between small mb-1">
                      <span className="text-truncate me-2">{uploadProgress.detail}</span>
                      <span className="text-secondary">{uploadProgress.progress}%</span>
                    </div>
                    <div
                      className="progress"
                      style={{ height: "5px" }}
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
                    className={`alert alert-${uploadStatus.type} py-2 px-2 small mt-2 mb-0`}
                    role="alert"
                  >
                    {uploadStatus.text}
                  </div>
                )}
              </div>

              {/* Per-PDF Scope Selector */}
              <div className="border-top">
                <div className="px-3 py-2 bg-light small fw-medium text-secondary d-flex justify-content-between align-items-center">
                  <span>Filter PDFs</span>
                  {selectedDocIds.length > 0 && (
                    <button
                      type="button"
                      className="btn btn-link btn-sm p-0 text-decoration-none"
                      style={{ fontSize: "0.75rem" }}
                      onClick={() => setSelectedDocIds([])}
                    >
                      Search all
                    </button>
                  )}
                </div>
                <div className="rag-doc-list-scroll">
                  {docsLoading ? (
                    <div className="p-3 small text-secondary">Loading…</div>
                  ) : documents.length === 0 ? (
                    <div className="p-3 small text-secondary">No PDFs indexed yet.</div>
                  ) : (
                    <ul className="list-group list-group-flush">
                      {documents.map((doc) => {
                        const isChecked = selectedDocIds.includes(doc.id);
                        return (
                          <li
                            key={doc.id}
                            className={`list-group-item rag-doc-row d-flex justify-content-between align-items-center gap-2 py-2 px-3 ${
                              isChecked ? "bg-primary bg-opacity-10" : ""
                            }`}
                            onClick={() => toggleDocSelection(doc.id)}
                          >
                            <div className="d-flex align-items-center gap-2 min-w-0">
                              <input
                                type="checkbox"
                                className="form-check-input mt-0 flex-shrink-0"
                                checked={isChecked}
                                onChange={() => toggleDocSelection(doc.id)}
                                onClick={(e) => e.stopPropagation()}
                                aria-label={`Filter by ${doc.filename}`}
                              />
                              <span className="small text-truncate" title={doc.filename}>
                                {doc.filename}
                              </span>
                            </div>
                            <span className="badge text-bg-light border text-secondary fw-normal flex-shrink-0">
                              {doc.chunk_count}
                            </span>
                          </li>
                        );
                      })}
                    </ul>
                  )}
                </div>
              </div>
            </div>
          </aside>

          {/* CENTER COLUMN: Query & Answer */}
          <main className="col-12 col-lg-5 d-grid gap-3">
            <div className="card border bg-white">
              <div className="card-body p-3">
                <form onSubmit={handleSubmitQuery}>
                  <div className="d-flex justify-content-between align-items-center mb-2">
                    <label htmlFor="rag-question" className="form-label fw-semibold small mb-0">
                      Ask your documents
                    </label>
                    <span className="badge text-bg-light border text-secondary fw-normal">
                      {scopeLabel}
                    </span>
                  </div>

                  <textarea
                    id="rag-question"
                    className="form-control form-control-sm mb-2"
                    rows={3}
                    placeholder="Ask a question about your PDFs… (Press Enter to search)"
                    value={question}
                    onChange={(e) => setQuestion(e.target.value)}
                    onKeyDown={handleKeyDown}
                  />

                  <div className="d-flex flex-wrap justify-content-between align-items-center gap-2">
                    <span className="small text-secondary">
                      Click any PDF on the left to narrow your search.
                    </span>
                    <button
                      type="submit"
                      className="btn btn-primary btn-sm px-3 d-inline-flex align-items-center gap-1"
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

                <div className="mt-2 pt-2 border-top d-flex flex-wrap align-items-center gap-1">
                  <span className="small text-secondary me-1">Try:</span>
                  {SAMPLE_QUERIES.map((sq, idx) => (
                    <button
                      key={idx}
                      type="button"
                      className="btn btn-outline-secondary btn-sm rounded-pill py-0 px-2"
                      style={{ fontSize: "0.76rem" }}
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
              <div className="alert alert-danger py-2 px-3 small mb-0" role="alert">
                {queryError}
              </div>
            )}

            {activeResult ? (
              <article className="card border bg-white">
                <div className="card-header bg-white d-flex justify-content-between align-items-start gap-2 py-2.5">
                  <h2 className="h6 fw-semibold mb-0 lh-base">{activeResult.question}</h2>
                  <button
                    type="button"
                    className="btn btn-outline-secondary btn-sm flex-shrink-0"
                    onClick={() => setShowMoreInfo(true)}
                  >
                    Details
                  </button>
                </div>

                <div className="card-body p-3">
                  {activeResult.refused && (
                    <div className="alert alert-warning py-2 px-3 small mb-3">
                      Not enough relevant information was found in the selected
                      documents to answer this reliably.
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
                  <div className="card-footer bg-light d-flex flex-wrap gap-2 align-items-center small text-secondary py-2">
                    <span>{activeModeMeta.shortLabel}</span>
                    <span>·</span>
                    <span>{activeResult.latency.total_ms} ms</span>
                    {activeResult.refused && (
                      <span className="badge text-bg-warning fw-medium ms-auto">
                        Refused
                      </span>
                    )}
                  </div>
                )}
              </article>
            ) : (
              <div className="card border bg-white text-center py-4 px-3">
                <p className="fw-semibold small mb-1">Ready when you are</p>
                <p className="small text-secondary mb-0">
                  Select specific PDFs on the left (or leave unchecked to search
                  all) and ask a question above.
                </p>
              </div>
            )}

            {history.length > 1 && (
              <div className="card border bg-white">
                <div className="card-header bg-white d-flex justify-content-between align-items-center py-2">
                  <span className="fw-semibold small">Recent Questions</span>
                  <span className="badge rounded-pill text-bg-light border text-secondary fw-normal">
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
                        <span className="badge text-bg-warning fw-medium flex-shrink-0">
                          Refused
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
            <div className="card border bg-white">
              <div className="card-header bg-white d-flex align-items-center justify-content-between py-2">
                <span className="fw-semibold small d-inline-flex align-items-center gap-2">
                  <i className="bi bi-journal-bookmark text-primary" aria-hidden="true" />
                  Sources
                </span>
                <span className="badge rounded-pill text-bg-light border text-secondary fw-normal">
                  {activeResult ? activeResult.sources.length : 0}
                </span>
              </div>

              <div className="card-body p-3 rag-sources-scroll">
                {!activeResult || activeResult.sources.length === 0 ? (
                  <p className="small text-secondary mb-0">
                    Cited passages and page numbers will appear here after you
                    ask a question.
                  </p>
                ) : (
                  <div className="d-grid gap-2">
                    {activeResult.sources.map((src) => {
                      const isHighlighted = activeCitation === src.citation_id;
                      const isExpanded = !!expandedChunks[src.chunk_id];
                      const preview =
                        src.content.length > 260 && !isExpanded
                          ? `${src.content.slice(0, 260)}…`
                          : src.content;

                      return (
                        <div
                          key={`${src.citation_id}-${src.chunk_id}`}
                          ref={(el) => {
                            sourceRefs.current[src.citation_id] = el;
                          }}
                          className={`card border rag-source-card ${
                            isHighlighted ? "rag-highlighted bg-primary bg-opacity-10" : "bg-light"
                          }`}
                        >
                          <div className="card-body p-2.5">
                            <div className="d-flex justify-content-between align-items-center gap-2 mb-1">
                              <div className="d-flex align-items-center gap-2 min-w-0">
                                <span className="badge text-bg-primary fw-medium">
                                  [{src.citation_id}]
                                </span>
                                <span
                                  className="small fw-medium text-truncate"
                                  title={src.filename}
                                >
                                  {src.filename}
                                </span>
                              </div>
                              <span className="badge text-bg-white border text-secondary fw-normal flex-shrink-0">
                                Page {src.page_number ?? "?"}
                              </span>
                            </div>

                            <p className="rag-source-text text-secondary mb-1">
                              {preview}
                            </p>

                            {src.content.length > 260 && (
                              <button
                                type="button"
                                className="btn btn-link btn-sm p-0 text-decoration-none"
                                onClick={() => toggleChunkExpand(src.chunk_id)}
                              >
                                {isExpanded ? "Show less" : "Show full passage"}
                              </button>
                            )}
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
            <div className="modal-content border shadow">
              <div className="modal-header py-2.5">
                <h2 id="more-info-title" className="modal-title h6 fw-semibold mb-0">
                  Retrieval Settings &amp; Telemetry
                </h2>
                <button
                  type="button"
                  className="btn-close"
                  aria-label="Close"
                  onClick={() => setShowMoreInfo(false)}
                />
              </div>

              <div className="modal-body d-grid gap-3">
                {activeResult && (
                  <section>
                    <h3 className="small fw-semibold text-secondary mb-2">
                      Last Query Telemetry
                    </h3>
                    <div className="d-flex flex-wrap gap-2 small mb-3">
                      <span className="badge text-bg-light border text-secondary fw-normal">
                        Mode: {activeResult.mode}
                      </span>
                      <span className="badge text-bg-light border text-secondary fw-normal">
                        Model: {activeResult.model}
                      </span>
                      <span className="badge text-bg-light border text-secondary fw-normal">
                        Retrieval: {activeResult.latency.retrieval_ms} ms
                      </span>
                      {activeResult.latency.rerank_ms > 0 && (
                        <span className="badge text-bg-light border text-secondary fw-normal">
                          Rerank: {activeResult.latency.rerank_ms} ms
                        </span>
                      )}
                      <span className="badge text-bg-light border text-secondary fw-normal">
                        Generation: {activeResult.latency.generation_ms} ms
                      </span>
                      <span className="badge text-bg-primary fw-normal">
                        Total: {activeResult.latency.total_ms} ms
                      </span>
                    </div>

                    {activeResult.sources.length > 0 && (
                      <div className="table-responsive">
                        <table className="table table-sm table-striped table-bordered small mb-0">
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

                <section>
                  <h3 className="small fw-semibold text-secondary mb-2">
                    Retrieval Mode
                  </h3>
                  <div className="d-grid gap-2 mb-3" role="radiogroup" aria-label="Retrieval mode">
                    {TECHNICAL_RETRIEVAL_MODES.map((m) => (
                      <button
                        key={m.value}
                        type="button"
                        role="radio"
                        aria-checked={mode === m.value}
                        className={`btn btn-sm rag-mode-card p-2 border ${
                          mode === m.value
                            ? "border-primary bg-primary bg-opacity-10 text-dark"
                            : "bg-light text-secondary"
                        }`}
                        onClick={() => setMode(m.value)}
                      >
                        <div className="fw-semibold small">{m.label}</div>
                        <div className="text-secondary" style={{ fontSize: "0.78rem" }}>
                          {m.desc}
                        </div>
                      </button>
                    ))}
                  </div>

                  <div className="d-flex justify-content-between align-items-center">
                    <span className="small text-secondary">Top-K retrieved chunks</span>
                    <div className="btn-group btn-group-sm" role="group" aria-label="Top K chunks">
                      {[3, 5, 8].map((k) => (
                        <button
                          key={k}
                          type="button"
                          className={`btn ${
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

              <div className="modal-footer py-2">
                <button
                  type="button"
                  className="btn btn-primary btn-sm px-3"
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
