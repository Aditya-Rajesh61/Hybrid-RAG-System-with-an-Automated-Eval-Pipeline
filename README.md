# Hybrid RAG System with Automated Eval Pipeline

**Production-grade Document Intelligence & Hybrid RAG engine for complex, real-world PDFs (such as 100–300+ page SEC Form 10-K filings) — combining PostgreSQL `pgvector` + `tsvector` Reciprocal Rank Fusion, relevance reranking, confidence-based refusal guardrails, and an automated LLM-as-a-Judge evaluation harness.**

[![Live App (Vercel)](https://img.shields.io/badge/Live_Demo-Vercel-000000?style=flat-square&logo=vercel)](https://hybrid-rag-system-with-an-automated.vercel.app)
[![API Docs (Swagger)](https://img.shields.io/badge/API_Docs-Swagger_UI-009688?style=flat-square&logo=fastapi)](https://hybrid-rag-system-with-an-automated-eval.onrender.com/docs)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PostgreSQL 16 + pgvector](https://img.shields.io/badge/PostgreSQL-16_+_pgvector-4169E1?style=flat-square&logo=postgresql&logoColor=white)](https://github.com/pgvector/pgvector)

- **Live Web App:** https://hybrid-rag-system-with-an-automated.vercel.app
- **Live API Docs (Swagger):** https://hybrid-rag-system-with-an-automated-eval.onrender.com/docs
- **Health Check:** https://hybrid-rag-system-with-an-automated-eval.onrender.com/health

---

## Architecture

```mermaid
flowchart LR
    A["PDF Filing (e.g. 10-K)"] --> B["PyMuPDF4LLM\nPer-Page Markdown + Clean Chunks"]
    B --> C["Gemini Embeddings\ngemini-embedding-001 (384-dim)"]
    C --> D[("PostgreSQL 16 (Neon)\npgvector (HNSW) + tsvector (GIN)")]

    Q["User Query"] --> E["Parallel Retrieval\nVector Search + Keyword Search (OR-fallback)"]
    D --> E
    E --> F["Reciprocal Rank Fusion (RRF)\nTop-20 Candidates"]
    F --> G["Relevance Reranker\nGemini Flash-Lite JSON Scoring -> Top-5"]
    G --> H{"Confidence Guardrail\ntop_score >= 3.0?"}
    H -- "No" --> R["Clean Refusal\n(Skips LLM Call)"]
    H -- "Yes" --> I["Gemini Flash-Lite\nStrict Grounded Prompt"]
    I --> J["Cited Answer + [Page X]\nChunk & Score Inspector"]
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
- **Lightweight Cloud-Ready Architecture (~120 MB RAM):** Uses `gemini-embedding-001` (`output_dimensionality=384`, L2-normalized) and `gemini-3.5-flash-lite` JSON reranking so the containerized FastAPI backend runs comfortably on a **512 MB** free tier and ingests a 120-page PDF in ~20 seconds.
- **SHA-256 Deduplicated Ingestion:** Parses born-digital PDFs into clean per-page Markdown (`pymupdf4llm`), preserves exact `page_number` and Markdown header hierarchy (`h1`/`h2`/`h3`), and skips duplicate uploads unless `force=true`.
- **Automated Eval Harness:** Reproducible CLI benchmark (`eval/run_eval.py`) + strict JSON LLM-as-a-Judge (`eval/judge.py`) generating `eval/REPORT.md` and `eval/results.json`.
- **Research Workstation UI:** Minimalist React + Vite frontend with Dark/Light mode, PDF upload, live `v1`/`v2`/`v3` mode switcher, clickable inline citations, and a Chunk & Score Inspector.

---

## Project Structure

```text
.
├── backend/
│   ├── app/
│   │   ├── main.py                # FastAPI routes (/health, /documents, /ingest, /query)
│   │   ├── db.py                  # PostgreSQL connection & pgvector/tsvector schema
│   │   ├── ingestion/
│   │   │   ├── parser.py          # pymupdf4llm per-page Markdown parser
│   │   │   ├── chunker.py         # Header + recursive chunker with page_number metadata
│   │   │   ├── embedder.py        # Gemini Embedding API (gemini-embedding-001, 384-dim)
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
├── frontend/                      # React + Vite UI (Landing + Research Workspace)
├── docker-compose.yml             # Local PostgreSQL 16 + pgvector container
└── .env.example
```

---

## Local Quickstart

### 1. Start PostgreSQL (`pgvector:pg16`)
```bash
docker compose up -d
```

### 2. Configure Environment
```bash
cp .env.example .env
# Add your GEMINI_API_KEY in .env
```

### 3. Install Backend & Ingest a PDF
```bash
python -m venv backend/.venv
# Windows PowerShell: .\backend\.venv\Scripts\Activate.ps1
# macOS/Linux:        source backend/.venv/bin/activate
pip install -r backend/requirements.txt

# Place any PDF in data/ and ingest it
python backend/scripts/ingest.py
```

### 4. Run Backend + Frontend
```bash
# Terminal 1 — FastAPI
uvicorn app.main:app --app-dir backend --reload --port 8000

# Terminal 2 — React + Vite
cd frontend && npm install && npm run dev
```

Open **http://localhost:5173** (UI) or **http://localhost:8000/docs** (Swagger API).

### 5. Run Automated Evals
```bash
python eval/run_eval.py
```

---

## Production Deployment Stack

- **Database:** **Neon** (managed PostgreSQL 16 with `pgvector`, `ap-southeast-1`) — schema and indexes initialize automatically on FastAPI startup.
- **Backend:** **Render** (Docker Web Service built from [`backend/Dockerfile`](backend/Dockerfile)) with `DATABASE_URL`, `GEMINI_API_KEY`, `GEMINI_MODEL`, `EMBEDDING_MODEL`, `RERANK_SCORE_THRESHOLD`, and `FRONTEND_ORIGIN`.
- **Frontend:** **Vercel** (Vite static build from `frontend/`) with `VITE_API_URL` pointing to the Render backend.
