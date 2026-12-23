export default function LandingPage({
  health,
  healthError,
  onEnterWorkspace,
}) {
  return (
    <div className="min-vh-100 d-flex flex-column">
      {/* Compact Top Navbar */}
      <nav className="navbar bg-white border-bottom py-2">
        <div className="container" style={{ maxWidth: "960px" }}>
          <div className="d-flex align-items-center gap-2">
            <span className="rag-brand-icon">
              <i className="bi bi-layers-half" aria-hidden="true" />
            </span>
            <span className="fw-semibold">Hybrid RAG</span>
          </div>

          <button
            type="button"
            className="btn btn-primary btn-sm px-3"
            onClick={onEnterWorkspace}
          >
            Open Workspace
          </button>
        </div>
      </nav>

      {/* Clean Minimal Hero */}
      <main className="flex-grow-1 d-flex align-items-center">
        <div className="container py-5" style={{ maxWidth: "960px" }}>
          <div className="text-center mx-auto mb-5" style={{ maxWidth: "600px" }}>
            <div className="d-inline-flex align-items-center gap-1 small text-secondary mb-3">
              {health ? (
                <>
                  <i className="bi bi-check2 text-success" aria-hidden="true" />
                  <span>
                    Ready · {health.documents} doc{health.documents === 1 ? "" : "s"} indexed
                  </span>
                </>
              ) : healthError ? (
                <>
                  <i className="bi bi-exclamation-circle text-danger" aria-hidden="true" />
                  <span>Backend offline</span>
                </>
              ) : (
                <span>Connecting…</span>
              )}
            </div>

            <h1 className="h2 fw-bold lh-sm mb-3">
              Ask questions across your PDFs, with verifiable page citations.
            </h1>

            <p className="text-secondary mb-4">
              Upload reports, notes, or scanned slides. Every answer is grounded
              strictly in your selected documents with clickable page citations.
            </p>

            <button
              type="button"
              className="btn btn-primary px-4 py-2 d-inline-flex align-items-center gap-2"
              onClick={onEnterWorkspace}
            >
              <span>Open Workspace</span>
              <i className="bi bi-arrow-right" aria-hidden="true" />
            </button>
          </div>

          <div className="row g-3" aria-label="How it works">
            <div className="col-md-4">
              <div className="card h-100 border bg-white rag-feature-card">
                <div className="card-body p-3">
                  <div className="d-flex align-items-center gap-2 mb-2">
                    <i className="bi bi-file-earmark-pdf rag-accent" aria-hidden="true" />
                    <h2 className="h6 fw-semibold mb-0">Quick Parse &amp; OCR</h2>
                  </div>
                  <p className="text-secondary small mb-0">
                    Fast extraction for digital PDFs, or Deep Scan OCR for
                    scanned slides and diagrams.
                  </p>
                </div>
              </div>
            </div>

            <div className="col-md-4">
              <div className="card h-100 border bg-white rag-feature-card">
                <div className="card-body p-3">
                  <div className="d-flex align-items-center gap-2 mb-2">
                    <i className="bi bi-search rag-accent" aria-hidden="true" />
                    <h2 className="h6 fw-semibold mb-0">Hybrid Search</h2>
                  </div>
                  <p className="text-secondary small mb-0">
                    Combines semantic search, exact keyword matching, and
                    reranking across all or selected PDFs.
                  </p>
                </div>
              </div>
            </div>

            <div className="col-md-4">
              <div className="card h-100 border bg-white rag-feature-card">
                <div className="card-body p-3">
                  <div className="d-flex align-items-center gap-2 mb-2">
                    <i className="bi bi-patch-check rag-accent" aria-hidden="true" />
                    <h2 className="h6 fw-semibold mb-0">Cited Answers</h2>
                  </div>
                  <p className="text-secondary small mb-0">
                    Jump straight to the exact source page, with automatic
                    refusal for out-of-scope questions.
                  </p>
                </div>
              </div>
            </div>
          </div>
        </div>
      </main>
    </div>
  );
}
