# Hybrid RAG System with Automated Eval Pipeline

**Document Intelligence & Hybrid RAG engine for complex, real-world PDFs (financial filings, technical reports, and scanned slide decks) — combining PostgreSQL `pgvector` + `tsvector` Reciprocal Rank Fusion, local Cross-Encoder reranking, confidence-based refusal guardrails, selective Gemini Vision OCR, and an automated LLM-as-a-Judge evaluation harness.**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![PostgreSQL 16 + pgvector](https://img.shields.io/badge/PostgreSQL-16_+_pgvector-4169E1?style=flat-square&logo=postgresql&logoColor=white)](https://github.com/pgvector/pgvector)
[![Docker Compose](https://img.shields.io/badge/Docker-Compose-2496ED?style=flat-square&logo=docker&logoColor=white)](https://docs.docker.com/compose/)

---

## Architecture

```mermaid
flowchart LR
    A["PDF Upload\n(Quick Parse or Deep Scan OCR)"] --> B["PyMuPDF4LLM\nBatched Per-Page Markdown + Optional Vision OCR"]
    B --> C["Local Embeddings\nBAAI/bge-small-en-v1.5 (384-dim)"]
    C --> D[("PostgreSQL 16\npgvector (HNSW) + tsvector (GIN)")]

    Q["User Query"] --> E["Parallel Retrieval\nVector Search + Keyword Search (OR-fallback)"]
    D --> E
    E --> F["Reciprocal Rank Fusion (RRF)\nTop-20 Candidates"]
    F --> G["Local Cross-Encoder Reranker\nms-marco-MiniLM-L-6-v2 -> Top-5"]
    G --> H{"Confidence Guardrail\ntop_score >= -5.0?"}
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
- **100% Refusal Accuracy with Zero Wasted LLM Calls:** Adding local Cross-Encoder reranking + a confidence guardrail raised Refusal Accuracy from `80%` (`vector` / `hybrid`) to **`100%`**, short-circuiting generation on out-of-domain queries before invoking the LLM.
- **48% Faster Generation on Cleaner Context:** `hybrid_rerank` reduced average Gemini generation time from `3,669 ms` (`vector`) down to **`1,918 ms`** by surfacing sharper top-5 chunks and skipping LLM calls on refused queries.
- **OR-Fallback + Tag Cleanup Unlocked Hard Financial Acronyms:** Stripping `<mark>`/`<u>` HTML artifacts during ingestion and falling back to an OR-based `tsquery` when strict `plainto_tsquery` under-matches resolved tricky GAAP vocabulary gaps (e.g., *"diluted EPS"* -> *"net income attributable to PepsiCo per common share – diluted"*).

*\*Note: `Citation Rate` checks single `[1]` brackets; Gemini frequently emits grouped citations like `[1, 2]` when reranking places multiple high-signal chunks side by side.*

---

## Key Engineering Highlights

- **Single-Database Hybrid Search (`PostgreSQL 16`):** Combines HNSW dense cosine search (`pgvector`) and GIN full-text search (`tsvector` with automatic `OR`-fallback) in one transactional database — no separate vector DB sync drift.
- **Parallel RRF Fusion:** Executes vector and keyword queries concurrently via `ThreadPoolExecutor` and fuses top-20 candidates with Reciprocal Rank Fusion (`1 / (60 + rank)`), preserving `vector_rank`, `keyword_rank`, and `rrf_score` for full observability.
- **Structured Parsing + Selective Vision OCR:** Uses `pymupdf4llm` in 10-page batches to preserve Markdown tables and headers with smooth live progress, and supports opt-in **Deep Scan (OCR)** via `gemini-3.5-flash-lite` Vision on image-only / handwritten pages.
- **Local Embeddings & Cross-Encoder Reranking (Zero Embedding Rate Limits):** Runs `BAAI/bge-small-en-v1.5` (384-dim) and `cross-encoder/ms-marco-MiniLM-L-6-v2` locally via `sentence-transformers` for fast reranking and unlimited PDF ingestion without hitting API embedding quotas.
- **Async Ingestion with Live Progress:** Streams uploads to disk and processes PDFs in background worker threads (`POST /ingest` + `GET /ingest/status/{job_id}`).
- **Automated Eval Harness:** Reproducible CLI benchmark (`eval/run_eval.py`) + strict JSON LLM-as-a-Judge (`eval/judge.py`) generating `eval/REPORT.md` and `eval/results.json`.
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
│   │   │   ├── parser.py          # Batched pymupdf4llm parser + optional Gemini Vision OCR
│   │   │   ├── chunker.py         # Header + recursive chunker with page_number metadata
│   │   │   ├── embedder.py        # Local BAAI/bge-small-en-v1.5 embeddings (384-dim)
│   │   │   └── pipeline.py        # SHA-256 deduplicated transactional ingestion
│   │   ├── retrieval/
│   │   │   ├── vector.py          # pgvector cosine similarity search (v1)
│   │   │   ├── keyword.py         # PostgreSQL tsvector search with OR-fallback
│   │   │   ├── hybrid.py          # Parallel retrieval + Reciprocal Rank Fusion (v2)
│   │   │   └── reranker.py        # Local cross-encoder/ms-marco-MiniLM-L-6-v2 reranker (v3)
│   │   └── generation/
│   │       └── generator.py       # Grounded Gemini generator with retry/timeout
│   ├── scripts/                   # CLI tools (test_parse.py, ingest.py)
│   ├── Dockerfile                 # Python 3.11-slim container with pre-cached local models
│   └── requirements.txt
├── eval/
│   ├── dataset.json               # 10 curated 10-K + out-of-domain evaluation questions
│   ├── judge.py                   # Lightweight Gemini JSON LLM-as-a-Judge
│   ├── run_eval.py                # Automated v1/v2/v3 benchmark runner
│   └── REPORT.md                  # Generated comparison report
├── frontend/
│   ├── src/                       # React + Vite UI (Landing + Workspace + More Info modal)
│   └── Dockerfile                 # Multi-stage Vite build + Nginx static server
├── docker-compose.yml             # Full-stack 1-command launcher (Postgres + Backend + Frontend)
└── .env.example
```

---

## Quickstart (1-Command Docker)

The fastest way to run the entire stack (PostgreSQL 16 + `pgvector`, FastAPI backend with pre-cached local models, and React UI) is with **Docker Desktop** and a free **Google Gemini API key** (from [Google AI Studio](https://aistudio.google.com/apikey)).

### 1. Clone & Configure `.env`
```bash
git clone https://github.com/Aditya-Rajesh61/Hybrid-RAG-System-with-an-Automated-Eval-Pipeline.git
cd Hybrid-RAG-System-with-an-Automated-Eval-Pipeline
```

```powershell
# Windows PowerShell
Copy-Item .env.example .env
```
```bash
# macOS / Linux
cp .env.example .env
```

Open `.env` and set your `GEMINI_API_KEY`:
```env
GEMINI_API_KEY=your_actual_gemini_api_key
```

### 2. Launch Everything with Docker Compose
```bash
docker compose up --build
```
*(The first build downloads CPU PyTorch and pre-caches `BAAI/bge-small-en-v1.5` and `cross-encoder/ms-marco-MiniLM-L-6-v2` into the image; subsequent starts take a few seconds.)*

- **Web App:** http://localhost:5173
- **API Docs (Swagger):** http://localhost:8000/docs
- **Health Check:** http://localhost:8000/health

---

## Local Development (Without Docker for Backend/Frontend)

If you prefer running FastAPI and Vite directly on your machine with hot-reload:

1. **Start PostgreSQL (`pgvector:pg16`) only:**
   ```bash
   docker compose up -d postgres
   ```
2. **Install Backend Dependencies & Start FastAPI (Terminal 1):**
   ```powershell
   # Windows PowerShell
   python -m venv backend\.venv
   .\backend\.venv\Scripts\Activate.ps1
   pip install -r backend\requirements.txt
   uvicorn app.main:app --app-dir backend --reload --port 8000
   ```
   ```bash
   # macOS / Linux
   python3 -m venv backend/.venv
   source backend/.venv/bin/activate
   pip install -r backend/requirements.txt
   uvicorn app.main:app --app-dir backend --reload --port 8000
   ```
3. **Start Frontend UI (Terminal 2):**
   ```bash
   cd frontend
   npm install
   npm run dev
   ```
4. **Optional: CLI Batch Ingestion & Automated Evals:**
   ```bash
   # Ingest all PDFs placed in data/
   python backend/scripts/ingest.py

   # Run the automated v1 / v2 / v3 evaluation suite (while the backend is running)
   python eval/run_eval.py
   ```
