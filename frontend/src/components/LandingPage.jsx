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
          <p className="eyebrow">DOCUMENT INTELLIGENCE</p>
          <h1>Ask questions across your PDFs, with verifiable page citations.</h1>
          <p className="hero-copy">
            Upload financial reports, study notes, or scanned slides. Every
            answer is grounded strictly in your uploaded documents with exact
            page references—and clearly tells you when the answer isn&apos;t in
            your files.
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
                  Ready · {health.documents} doc
                  {health.documents === 1 ? "" : "s"} indexed
                </span>
              ) : (
                <span className="mono">
                  {healthError ? "Server waking up or offline" : "Connecting…"}
                </span>
              )}
            </div>
          </div>
        </section>

        <section className="pipeline-grid" aria-label="How it works">
          <article className="pipeline-card">
            <span className="step-num mono">01</span>
            <h2>Quick Parse &amp; Deep OCR</h2>
            <p>
              Use Quick Parse for standard digital PDFs and long reports, or
              enable Deep Scan (OCR) to read scanned pages, diagrams, and
              handwritten slides.
            </p>
          </article>

          <article className="pipeline-card">
            <span className="step-num mono">02</span>
            <h2>Precision Search</h2>
            <p>
              Combines semantic understanding with exact keyword matching and
              relevance reranking so both broad concepts and exact figures are
              found accurately.
            </p>
          </article>

          <article className="pipeline-card">
            <span className="step-num mono">03</span>
            <h2>Cited, Grounded Answers</h2>
            <p>
              Click any inline citation to jump straight to the exact source
              page. Out-of-scope questions are automatically refused instead of
              guessed.
            </p>
          </article>
        </section>
      </main>
    </div>
  );
}
