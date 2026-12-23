export default function LandingPage({
  theme,
  onToggleTheme,
  health,
  healthError,
  onEnterWorkspace,
}) {
  return (
    <div className="min-vh-100 d-flex flex-column bg-body">
      {/* Top Navbar */}
      <nav className="navbar navbar-expand-md sticky-top bg-body border-bottom py-3">
        <div className="container">
          <div className="d-flex align-items-center gap-2">
            <span className="rag-brand-icon bg-primary text-white shadow-sm">
              <i className="bi bi-layers-half" aria-hidden="true" />
            </span>
            <span className="fw-semibold fs-5 tracking-tight">Hybrid RAG</span>
            <span className="badge text-bg-secondary bg-opacity-10 text-body-secondary border fw-normal d-none d-sm-inline-block">
              Document Intelligence
            </span>
          </div>

          <div className="d-flex align-items-center gap-2">
            <button
              type="button"
              className="btn btn-outline-secondary btn-sm d-inline-flex align-items-center gap-2"
              onClick={onToggleTheme}
              aria-label="Toggle color theme"
            >
              <i
                className={`bi ${theme === "dark" ? "bi-sun-fill" : "bi-moon-stars-fill"}`}
                aria-hidden="true"
              />
              <span className="d-none d-sm-inline">
                {theme === "dark" ? "Light" : "Dark"}
              </span>
            </button>
            <button
              type="button"
              className="btn btn-primary btn-sm d-inline-flex align-items-center gap-1 px-3"
              onClick={onEnterWorkspace}
            >
              <span>Workspace</span>
              <i className="bi bi-arrow-right" aria-hidden="true" />
            </button>
          </div>
        </div>
      </nav>

      {/* Hero Section */}
      <main className="flex-grow-1 rag-hero-section">
        <div className="container py-5 my-md-4">
          <div className="row justify-content-center text-center">
            <div className="col-lg-9 col-xl-8">
              <div className="d-inline-flex align-items-center gap-2 px-3 py-1 rounded-pill border bg-body-tertiary mb-4">
                <span
                  className={`rag-status-dot ${health ? "bg-success" : healthError ? "bg-danger" : "bg-warning"}`}
                  aria-hidden="true"
                />
                <span className="font-mono small text-body-secondary">
                  {health
                    ? `Engine Ready · ${health.documents} doc${health.documents === 1 ? "" : "s"} · ${health.chunks} chunks`
                    : healthError
                      ? "Backend waking up or offline"
                      : "Connecting to backend…"}
                </span>
              </div>

              <h1 className="display-5 fw-bold lh-sm mb-3">
                Ask questions across your PDFs, with verifiable page citations.
              </h1>

              <p className="lead text-body-secondary mb-4 mx-auto" style={{ maxWidth: "42rem" }}>
                Upload financial filings, technical reports, or scanned slide decks.
                Every answer is grounded strictly in your indexed documents with
                clickable page citations—and cleanly refuses out-of-scope queries.
              </p>

              <div className="d-flex flex-wrap justify-content-center gap-3 mb-4">
                <button
                  type="button"
                  className="btn btn-primary btn-lg px-4 shadow-sm d-inline-flex align-items-center gap-2"
                  onClick={onEnterWorkspace}
                >
                  <span>Open Workspace</span>
                  <i className="bi bi-arrow-right" aria-hidden="true" />
                </button>
              </div>

              <div className="d-flex flex-wrap justify-content-center gap-2 text-body-secondary small font-mono">
                <span className="badge rounded-pill text-bg-light border text-body-secondary fw-normal px-3 py-2">
                  PostgreSQL 16 pgvector + tsvector
                </span>
                <span className="badge rounded-pill text-bg-light border text-body-secondary fw-normal px-3 py-2">
                  Parallel RRF + Cross-Encoder Rerank
                </span>
                <span className="badge rounded-pill text-bg-light border text-body-secondary fw-normal px-3 py-2">
                  Confidence Refusal Guardrail
                </span>
              </div>
            </div>
          </div>

          {/* 3-Step Pipeline Cards */}
          <div className="row g-4 mt-4 pt-2" aria-label="How it works">
            <div className="col-md-4">
              <div className="card h-100 border shadow-sm rag-feature-card">
                <div className="card-body p-4">
                  <div className="d-flex align-items-center justify-content-between mb-3">
                    <span className="badge text-bg-primary bg-opacity-10 text-primary p-2 rounded-3">
                      <i className="bi bi-file-earmark-pdf fs-5" aria-hidden="true" />
                    </span>
                    <span className="font-mono small text-body-tertiary">01</span>
                  </div>
                  <h2 className="h5 fw-semibold mb-2">Quick Parse &amp; Deep OCR</h2>
                  <p className="text-body-secondary small mb-0 lh-base">
                    Use Quick Parse for standard digital PDFs and long reports, or
                    enable Deep Scan (OCR) to extract text from scanned slides,
                    tables, and diagrams with SHA-256 deduplication.
                  </p>
                </div>
              </div>
            </div>

            <div className="col-md-4">
              <div className="card h-100 border shadow-sm rag-feature-card">
                <div className="card-body p-4">
                  <div className="d-flex align-items-center justify-content-between mb-3">
                    <span className="badge text-bg-primary bg-opacity-10 text-primary p-2 rounded-3">
                      <i className="bi bi-search fs-5" aria-hidden="true" />
                    </span>
                    <span className="font-mono small text-body-tertiary">02</span>
                  </div>
                  <h2 className="h5 fw-semibold mb-2">Precision Hybrid Search</h2>
                  <p className="text-body-secondary small mb-0 lh-base">
                    Unifies dense vector search (HNSW) and full-text keyword search
                    (GIN) via Reciprocal Rank Fusion, then reranks candidates locally
                    with a cross-encoder for high precision.
                  </p>
                </div>
              </div>
            </div>

            <div className="col-md-4">
              <div className="card h-100 border shadow-sm rag-feature-card">
                <div className="card-body p-4">
                  <div className="d-flex align-items-center justify-content-between mb-3">
                    <span className="badge text-bg-primary bg-opacity-10 text-primary p-2 rounded-3">
                      <i className="bi bi-patch-check fs-5" aria-hidden="true" />
                    </span>
                    <span className="font-mono small text-body-tertiary">03</span>
                  </div>
                  <h2 className="h5 fw-semibold mb-2">Cited, Grounded Answers</h2>
                  <p className="text-body-secondary small mb-0 lh-base">
                    Click any inline citation badge to jump straight to the exact
                    source passage and page number. Out-of-domain questions are
                    automatically refused instead of hallucinated.
                  </p>
                </div>
              </div>
            </div>
          </div>
        </div>
      </main>

      <footer className="border-top py-3 bg-body-tertiary">
        <div className="container d-flex flex-wrap justify-content-between align-items-center gap-2 small text-body-secondary">
          <span>Hybrid RAG &amp; Automated Eval Engine</span>
          <span className="font-mono">FastAPI · PostgreSQL 16 · React · Bootstrap 5</span>
        </div>
      </footer>
    </div>
  );
}
