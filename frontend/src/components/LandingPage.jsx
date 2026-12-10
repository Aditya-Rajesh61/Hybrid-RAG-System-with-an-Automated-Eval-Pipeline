export default function LandingPage({
  theme,
  onToggleTheme,
  health,
  healthError,
  onEnterWorkspace,
}) {
  return (
    <div className="landing-shell">
      <header className="topbar">
        <div className="brand">
          <span className="brand-mark" aria-hidden="true" />
          <span className="brand-name">Hybrid RAG</span>
          <span className="brand-tag">Document Intelligence</span>
        </div>

        <button
          type="button"
          className="btn-ghost"
          onClick={onToggleTheme}
          aria-label="Toggle color theme"
        >
          {theme === "dark" ? "Light mode" : "Dark mode"}
        </button>
      </header>

      <main className="landing-main">
        <section className="hero">
          <p className="eyebrow">POSTGRESQL PGVECTOR + TSVECTOR + RERANKING</p>
          <h1>Grounded question answering for dense, real-world PDFs.</h1>
          <p className="hero-copy">
            Parse long filings and technical manuals into page-indexed Markdown,
            retrieve candidates with parallel vector and keyword search fused via
            Reciprocal Rank Fusion, rerank for relevance with a refusal guardrail,
            and inspect every cited source before trusting an answer.
          </p>

          <div className="hero-actions">
            <button
              type="button"
              className="btn-primary"
              onClick={onEnterWorkspace}
            >
              Open Workspace →
            </button>

            <div className="status-inline">
              <span
                className={`status-dot ${health ? "ok" : "err"}`}
                aria-hidden="true"
              />
              {health ? (
                <span className="mono">
                  API connected · {health.documents} doc
                  {health.documents === 1 ? "" : "s"} · {health.chunks} chunks
                </span>
              ) : (
                <span className="mono">
                  {healthError ? "API offline (start uvicorn on :8000)" : "Checking API…"}
                </span>
              )}
            </div>
          </div>
        </section>

        <section className="pipeline-grid" aria-label="Pipeline architecture">
          <article className="pipeline-card">
            <span className="step-num mono">01</span>
            <h2>Structured Ingestion</h2>
            <p>
              Converts PDFs into clean per-page Markdown with exact page numbers
              and section headers, then embeds chunks into 384-dim vectors with{" "}
              <span className="mono">gemini-embedding-001</span>.
            </p>
          </article>

          <article className="pipeline-card">
            <span className="step-num mono">02</span>
            <h2>Hybrid Retrieval &amp; Reranking</h2>
            <p>
              Runs <span className="mono">pgvector</span> cosine search and{" "}
              <span className="mono">tsvector</span> full-text search in parallel,
              merges via RRF, and scores top 20 candidates with a relevance
              reranker.
            </p>
          </article>

          <article className="pipeline-card">
            <span className="step-num mono">03</span>
            <h2>Citations &amp; Refusal Guardrail</h2>
            <p>
              Generates strictly grounded answers with inline{" "}
              <span className="mono">[Page X]</span> citations and automatically
              refuses out-of-domain queries when rerank confidence falls below
              threshold.
            </p>
          </article>
        </section>
      </main>
    </div>
  );
}
