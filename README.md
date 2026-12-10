# Hybrid RAG System with Automated Eval Pipeline

**Document Intelligence & Hybrid RAG engine for complex, real-world PDFs (financial filings, technical reports, and scanned slide decks) — combining PostgreSQL `pgvector` + `tsvector` Reciprocal Rank Fusion, relevance reranking, confidence-based refusal guardrails, selective Gemini Vision OCR, and an automated LLM-as-a-Judge evaluation harness.**

[![Live App (Vercel)](https://img.shields.io/badge/Live_Demo-Vercel-000000?style=flat-square&logo=vercel)](https://hybrid-rag-system-with-an-automated.vercel.app)
[![API Docs (Swagger)](https://img.shields.io/badge/API_Docs-Swagger_UI-009688?style=flat-square&logo=fastapi)](https://hybrid-rag-system-with-an-automated-eval.onrender.com/docs)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PostgreSQL 16 + pgvector](https://img.shields.io/badge/PostgreSQL-16_+_pgvector-4169E1?style=flat-square&logo=postgresql&logoColor=white)](https://github.com/pgvector/pgvector)

- **Live Web App:** https://hybrid-rag-system-with-an-automated.vercel.app
- **Live API Docs (Swagger):** https://hybrid-rag-system-with-an-automated-eval.onrender.com/docs
- **Health Check:** https://hybrid-rag-system-with-an-automated-eval.onrender.com/health

> **Note on live demo performance:** The live deployment runs on free-tier cloud infrastructure (Render `0.1 CPU / 512 MB RAM` + free Gemini API quotas). Querying pre-indexed documents takes ~2–4s; for fastest ingestion of very large (150+ page) PDFs, run locally using the instructions below.

---

## Architecture

```mermaid
flowchart LR
    A["PDF Upload\n(Quick Parse or Deep Scan OCR)"] --> B["PyMuPDF4LLM + Native Fallback\n+ Optional Gemini Vision OCR"]
    B --> C["Header & Recursive Chunker\n+ Gemini Embeddings (384-dim)"]
    C --> D[("PostgreSQL 16\npgvector (HNSW) + tsvector (GIN)")]

    Q["User Query"] --> E["Parallel Retrieval\nVector Search + Keyword Search (OR-fallback)"]
    D --> E
    E --> F["Reciprocal Rank Fusion (RRF)\nTop-20 Candidates"]
    F --> G["Relevance Reranker\nGemini Flash-Lite JSON Scoring -> Top-5"]
    G --> H{"Confidence Guardrail\ntop_score >= 3.0?"}
    H -- "No" --> R["Clean Refusal\n(Skips LLM Call)"]
    H -- "Yes" --> I["Gemini Flash-Lite\nStrict Grounded Prompt"]
    I --> J["Cited Answer + [Page X]\nSources & Technical Details Modal"]
```

---

## Evaluation Benchmarks (`v1` -> `v2` -> `v3`)

Evaluated on a 342-page SEC Form 10-K (`q4-2025-form-10k.pdf`, 839 indexed chunks) across 10 curated questions (4 semantic, 4 exact-keyword/numerical, 2 out-of-domain guardrail tests) using [`eval/run_eval.py`](eval/run_eval.py) and [`eval/judge.py`](eval/judge.py) (`top_k=5`). Full per-question breakdown in [`eval/REPORT.md`](eval/REPORT.md).

| Mode | Context Term Hit Rate | Avg Faithfulness | Avg Answer Relevance | Citation Rate | Refusal Accuracy | Avg Retrieval (ms) | Avg Rerank (ms) | Avg Generation (ms) | Avg Total (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`vector` (v1)** | 100.0% | 1.00 | 1.00 | 80.0% | 80.0% | 505.1 | 0.0 | 3,668.6 | 4,179.2 |
| **`hybrid` (v2)** | 100.0% | 1.00 | 1.00 | 70.0% | 80.0% | 217.0 | 0.0 | 2,628.1 | 2,845.2 |
| **`hybrid_rerank` (v3)** | **100.0%** | **1.00** | **1.00** | 50.0%\* | **100.0%** | 291.8 | 4,447.8 | **1,918.3** | 6,658.2 |

### Key Takeaways
- **100% Refusal Accuracy with Zero Wasted LLM Calls:** Adding reranking + a confidence guardrail raised Refusal Accuracy from `80%` (`vector` / `hybrid`) to **`100%`**, short-circuiting generation on out-of-domain queries before invoking the answer LLM.
- **48% Faster Generation on Cleaner Context:** `hybrid_rerank` reduced average Gemini generation time from `3,669 ms` (`vector`) down to **`1,918 ms`** by surfacing sharper top-5 chunks and skipping LLM calls on refused queries.
- **OR-Fallback + Tag Cleanup Unlocked Hard Financial Acronyms:** Stripping `<mark>`/`<u>` HTML artifacts during ingestion and falling back to an OR-based `tsquery` when strict `plainto_tsquery` under-matches resolved tricky GAAP vocabulary gaps (e.g., *"diluted EPS"* -> *"net income attributable to PepsiCo per common share – diluted"*).

*\*Note: `Citation Rate` checks single `[1]` brackets; Gemini frequently emits grouped citations like `[1, 2]` when reranking places multiple high-signal chunks side by side.*

---

## Key Engineering Highlights

- **Single-Database Hybrid Search (`PostgreSQL 16`):** Combines HNSW dense cosine search (`pgvector`) and GIN full-text search (`tsvector` with automatic `OR`-fallback) in one transactional database — no separate vector DB sync drift.
- **Parallel RRF Fusion:** Executes vector and keyword queries concurrently via `ThreadPoolExecutor` and fuses top-20 candidates with Reciprocal Rank Fusion (`1 / (60 + rank)`), preserving `vector_rank`, `keyword_rank`, and `rrf_score` for full observability.
- **Structured Parsing + Selective Vision OCR:** Uses `pymupdf4llm` in page batches to preserve Markdown tables and headers, automatically falls back to native PyMuPDF text extraction on slides with full-page background gradients, and supports opt-in **Deep Scan (OCR)** via `gemini-3.5-flash-lite` Vision on image-only / handwritten pages.
- **Async Ingestion with Live Progress & Rate-Limit Backoff:** Streams uploads to disk, processes large PDFs in background worker threads (`POST /ingest` + `GET /ingest/status/{job_id}`), and automatically backs off on Gemini API `429` quota windows.
- **Lightweight Cloud-Ready Architecture (~120 MB RAM):** Uses `gemini-embedding-001` (`output_dimensionality=384`, L2-normalized) and `gemini-3.5-flash-lite` JSON reranking so the containerized FastAPI backend runs comfortably on a **512 MB** container.
- **Clean Workspace UI + Technical Inspector:** Minimalist React + Vite interface with Dark/Light mode, Quick Parse vs Deep Scan (OCR) upload, clickable `[1]` page citations, and a **More info** modal revealing architecture, latency telemetry, per-chunk RRF/rerank scores, and advanced retrieval controls.

---

## Project Structure

```text
.
├── backend/
│   ├── app/
│   │   ├── main.py                # FastAPI routes (/health, /documents, /ingest, /ingest/status/{job_id}, /query)
│   │   ├── db.py                  # PostgreSQL connection & pgvector/tsvector schema
│   │   ├── ingestion/
│   │   │   ├── parser.py          # Batched pymupdf4llm parser + native fallback + Gemini Vision OCR
│   │   │   ├── chunker.py         # Header + recursive chunker with page_number metadata
│   │   │   ├── embedder.py        # Gemini Embedding API (gemini-embedding-001, 384-dim) with rate-limit backoff
│   │   │   └── pipeline.py        # SHA-256 deduplicated transactional ingestion
│   │   ├── retrieval/
│   │   │   ├── vector.py          # pgvector cosine similarity search (v1)
│   │   │   ├── keyword.py         # PostgreSQL tsvector search with OR-fallback
│   │   │   ├── hybrid.py          # Parallel retrieval + Reciprocal Rank Fusion (v2)
│   │   │   └── reranker.py        # Gemini Flash-Lite JSON relevance reranker (v3)
│   │   └── generation/
│   │       └── generator.py       # Grounded Gemini generator with retry/timeout
│   ├── scripts/                   # CLI tools (test_parse.py, ingest.py)
│   ├── Dockerfile                 # Lightweight Python 3.11-slim production container
│   └── requirements.txt
├── eval/
│   ├── dataset.json               # 10 curated 10-K + out-of-domain evaluation questions
│   ├── judge.py                   # Lightweight Gemini JSON LLM-as-a-Judge
│   ├── run_eval.py                # Automated v1/v2/v3 benchmark runner
│   └── REPORT.md                  # Generated comparison report
├── frontend/                      # React + Vite UI (Landing + Workspace + More Info modal)
├── docker-compose.yml             # Local PostgreSQL 16 + pgvector container (port 5433)
└── .env.example
```

---

## Run Locally

### Prerequisites
- **Python 3.11+**
- **Node.js 18+** & **npm**
- **Docker Desktop** (for local PostgreSQL 16 + `pgvector`)
- A **Google Gemini API key** (from [Google AI Studio](https://aistudio.google.com/apikey))

### 1. Clone & Start Local PostgreSQL (`pgvector:pg16`)
```bash
git clone https://github.com/Aditya-Rajesh61/Hybrid-RAG-System-with-an-Automated-Eval-Pipeline.git
cd Hybrid-RAG-System-with-an-Automated-Eval-Pipeline

docker compose up -d
```
> Docker exposes PostgreSQL on port `5433` (`localhost:5433`) to avoid conflicting with any local PostgreSQL installation on `5432`.

### 2. Configure Environment Variables
Copy `.env.example` to `.env` at the project root:

```powershell
# Windows PowerShell
Copy-Item .env.example .env
```
```bash
# macOS / Linux
cp .env.example .env
```

Edit `.env` and set your `GEMINI_API_KEY`:
```env
DATABASE_URL=postgresql://rag_user:rag_password@localhost:5433/rag_db
GEMINI_API_KEY=your_actual_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
EMBEDDING_MODEL=gemini-embedding-001
EMBEDDING_DIM=384
RERANK_SCORE_THRESHOLD=3.0
```

### 3. Install Backend Dependencies
```powershell
# Windows PowerShell
python -m venv backend\.venv
.\backend\.venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt
```
```bash
# macOS / Linux
python3 -m venv backend/.venv
source backend/.venv/bin/activate
pip install -r backend/requirements.txt
```

### 4. Start the Backend API (Terminal 1)
```bash
uvicorn app.main:app --app-dir backend --reload --port 8000
```
The database tables and indexes (`pgvector` HNSW + `tsvector` GIN) are created automatically on startup. Verify at **http://127.0.0.1:8000/docs**.

### 5. Start the Frontend UI (Terminal 2)
```bash
cd frontend
npm install
npm run dev
```
Open **http://localhost:5173** in your browser. You can upload PDFs directly in the UI using **Quick Parse** or **Deep Scan (OCR)**.

### 6. Optional: CLI Batch Ingestion & Automated Evals
```bash
# Ingest all PDFs placed in data/
python backend/scripts/ingest.py

# Run the automated v1 / v2 / v3 evaluation suite (while uvicorn is running)
python eval/run_eval.py
```

---

## Production Deployment Stack

- **Database:** **Neon** (managed PostgreSQL 16 with `pgvector`, `ap-southeast-1`) — schema and indexes initialize automatically on FastAPI startup.
- **Backend:** **Render** (Docker Web Service built from [`backend/Dockerfile`](backend/Dockerfile)) with `DATABASE_URL`, `GEMINI_API_KEY`, `GEMINI_MODEL`, `EMBEDDING_MODEL`, `RERANK_SCORE_THRESHOLD`, and `FRONTEND_ORIGIN`.
- **Frontend:** **Vercel** (Vite static build from `frontend/`) with `VITE_API_URL` pointing to the Render backend.
