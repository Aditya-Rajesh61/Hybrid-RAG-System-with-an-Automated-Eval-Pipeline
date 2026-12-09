"""Automated RAG evaluation harness comparing vector, hybrid, and hybrid_rerank."""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

EVAL_DIR = Path(__file__).resolve().parent
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from judge import judge_answer  # noqa: E402

MODES: tuple[str, ...] = ("vector", "hybrid", "hybrid_rerank")
CITATION_RE = re.compile(r"\[\d+\]")
QUERY_RETRY_DELAYS = (3.0, 6.0, 10.0)


def post_query_with_retry(
    client: httpx.Client,
    url: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    """Call POST /query with retry/backoff on transient 429/502/503/504 errors."""
    last_exc: Exception | None = None
    for attempt in range(len(QUERY_RETRY_DELAYS) + 1):
        try:
            resp = client.post(url, json=payload)
            if resp.status_code in (429, 502, 503, 504):
                raise httpx.HTTPStatusError(
                    f"Transient HTTP {resp.status_code}: {resp.text[:200]}",
                    request=resp.request,
                    response=resp,
                )
            resp.raise_for_status()
            return resp.json()
        except (httpx.HTTPStatusError, httpx.TimeoutException) as exc:
            last_exc = exc
            is_retryable = isinstance(exc, httpx.TimeoutException) or (
                isinstance(exc, httpx.HTTPStatusError)
                and exc.response.status_code in (429, 502, 503, 504)
            )
            if not is_retryable or attempt >= len(QUERY_RETRY_DELAYS):
                raise
            delay = QUERY_RETRY_DELAYS[attempt]
            print(
                f"    [retry {attempt + 1}/{len(QUERY_RETRY_DELAYS)}] "
                f"transient error ({exc}); waiting {delay:.0f}s..."
            )
            time.sleep(delay)

    assert last_exc is not None
    raise last_exc


def has_context_term_hit(
    expected_terms: list[str],
    sources: list[dict[str, Any]],
) -> bool:
    """Return True if at least one expected term appears in the retrieved chunks."""
    if not expected_terms:
        return False
    combined = "\n".join(str(s.get("content") or "") for s in sources).lower()
    return any(term.lower() in combined for term in expected_terms)


def has_inline_citation(answer: str) -> bool:
    """Return True if ``answer`` contains an inline ``[1]``-style citation."""
    return bool(CITATION_RE.search(answer or ""))


def _mean(values: list[float]) -> float:
    return round(statistics.mean(values), 4) if values else 0.0


def _pct(numerator: int, denominator: int) -> float:
    return round((numerator / denominator) * 100.0, 1) if denominator > 0 else 0.0


def compute_mode_summary(
    mode: str,
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate evaluation metrics for a single retrieval mode."""
    total_q = len(records)
    in_domain = [r for r in records if not r["should_refuse"]]
    non_refused = [r for r in records if not r["refused"]]
    judged = [r for r in in_domain if r.get("judge") is not None]

    term_hits = sum(1 for r in in_domain if r["context_term_hit"])
    citations = sum(1 for r in non_refused if r["has_citation"])
    refusal_correct = sum(
        1 for r in records if bool(r["refused"]) == bool(r["should_refuse"])
    )

    return {
        "mode": mode,
        "total_questions": total_q,
        "in_domain_questions": len(in_domain),
        "context_term_hit_rate_pct": _pct(term_hits, len(in_domain)),
        "avg_faithfulness": _mean(
            [float(r["judge"]["faithfulness"]) for r in judged]
        ),
        "avg_answer_relevance": _mean(
            [float(r["judge"]["answer_relevance"]) for r in judged]
        ),
        "citation_rate_pct": _pct(citations, len(non_refused)),
        "refusal_accuracy_pct": _pct(refusal_correct, total_q),
        "avg_retrieval_ms": round(
            _mean([float(r["latency"]["retrieval_ms"]) for r in records]), 1
        ),
        "avg_rerank_ms": round(
            _mean([float(r["latency"]["rerank_ms"]) for r in records]), 1
        ),
        "avg_generation_ms": round(
            _mean([float(r["latency"]["generation_ms"]) for r in records]), 1
        ),
        "avg_total_ms": round(
            _mean([float(r["latency"]["total_ms"]) for r in records]), 1
        ),
    }


def render_markdown_report(
    summaries: list[dict[str, Any]],
    all_records: dict[str, list[dict[str, Any]]],
    dataset_path: Path,
    top_k: int,
) -> str:
    """Build a clean Markdown comparison report for ``eval/REPORT.md``."""
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines: list[str] = [
        "# Hybrid RAG Evaluation Report",
        "",
        f"- **Generated:** {timestamp}",
        f"- **Dataset:** `{dataset_path.name}` ({summaries[0]['total_questions']} questions, `top_k={top_k}`)",
        "",
        "## Mode Comparison Summary",
        "",
        "| Mode | Context Term Hit Rate | Avg Faithfulness | Avg Answer Relevance | Citation Rate | Refusal Accuracy | Avg Retrieval (ms) | Avg Rerank (ms) | Avg Generation (ms) | Avg Total (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for s in summaries:
        lines.append(
            f"| `{s['mode']}` "
            f"| {s['context_term_hit_rate_pct']:.1f}% "
            f"| {s['avg_faithfulness']:.2f} "
            f"| {s['avg_answer_relevance']:.2f} "
            f"| {s['citation_rate_pct']:.1f}% "
            f"| {s['refusal_accuracy_pct']:.1f}% "
            f"| {s['avg_retrieval_ms']:.1f} "
            f"| {s['avg_rerank_ms']:.1f} "
            f"| {s['avg_generation_ms']:.1f} "
            f"| {s['avg_total_ms']:.1f} |"
        )

    lines.extend(["", "## Per-Question Breakdown", ""])
    lines.append(
        "| ID | Category | Mode | Term Hit | Faithfulness | Relevance | Citation | Refused | Total (ms) |"
    )
    lines.append(
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |"
    )

    for mode in MODES:
        for r in all_records[mode]:
            j = r.get("judge")
            faith = f"{j['faithfulness']:.2f}" if j else "—"
            rel = f"{j['answer_relevance']:.2f}" if j else "—"
            hit = "—" if r["should_refuse"] else ("Yes" if r["context_term_hit"] else "No")
            cit = "—" if r["refused"] else ("Yes" if r["has_citation"] else "No")
            ref = "Yes" if r["refused"] else "No"
            lines.append(
                f"| {r['id']} | {r['category']} | `{mode}` | {hit} | {faith} | {rel} | {cit} | {ref} | {r['latency']['total_ms']:.1f} |"
            )

    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run automated RAG evaluation across vector, hybrid, and hybrid_rerank."
    )
    parser.add_argument(
        "--api-url",
        default="http://127.0.0.1:8000",
        help="Base URL of the running FastAPI backend.",
    )
    parser.add_argument(
        "--dataset",
        default=str(EVAL_DIR / "dataset.json"),
        help="Path to evaluation dataset JSON.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of chunks to retrieve per query.",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=2.5,
        help="Delay in seconds between API requests for rate-limit safety.",
    )
    args = parser.parse_args()

    dataset_path = Path(args.dataset).expanduser().resolve()
    dataset: list[dict[str, Any]] = json.loads(dataset_path.read_text(encoding="utf-8"))
    base_url = args.api_url.rstrip("/")

    with httpx.Client(timeout=60.0) as client:
        # 1. Verify FastAPI server is reachable
        try:
            health = client.get(f"{base_url}/health")
            health.raise_for_status()
            hdata = health.json()
            print(
                f"Backend healthy at {base_url} "
                f"(documents={hdata.get('documents')}, chunks={hdata.get('chunks')})"
            )
        except Exception as exc:
            print(
                f"Error: Could not reach {base_url}/health ({exc}).\n"
                "Start FastAPI first: uvicorn app.main:app --app-dir backend --port 8000",
                file=sys.stderr,
            )
            return 1

        all_records: dict[str, list[dict[str, Any]]] = {m: [] for m in MODES}

        for mode in MODES:
            print(f"\n=== Evaluating mode: {mode} ({len(dataset)} questions) ===")
            for idx, item in enumerate(dataset, start=1):
                qid = item["id"]
                question = item["question"]
                expected_terms = list(item.get("expected_terms") or [])
                should_refuse = bool(item.get("should_refuse", False))

                payload = post_query_with_retry(
                    client,
                    f"{base_url}/query",
                    {
                        "question": question,
                        "top_k": args.top_k,
                        "mode": mode,
                    },
                )

                answer = str(payload.get("answer") or "")
                sources = list(payload.get("sources") or [])
                refused = bool(payload.get("refused", False))
                latency = dict(payload.get("latency") or {})

                term_hit = has_context_term_hit(expected_terms, sources)
                cited = has_inline_citation(answer)

                judge_result: dict[str, Any] | None = None
                if not should_refuse and not refused:
                    time.sleep(args.sleep)
                    judge_result = judge_answer(question, answer, sources)

                record = {
                    "id": qid,
                    "category": item["category"],
                    "question": question,
                    "expected_terms": expected_terms,
                    "should_refuse": should_refuse,
                    "mode": mode,
                    "model": payload.get("model"),
                    "refused": refused,
                    "answer": answer,
                    "context_term_hit": term_hit,
                    "has_citation": cited,
                    "judge": judge_result,
                    "latency": latency,
                    "source_pages": [s.get("page_number") for s in sources],
                    "top_score": sources[0].get("score") if sources else None,
                    "sources": sources,
                }
                all_records[mode].append(record)

                judge_summary = (
                    f"faith={judge_result['faithfulness']:.2f} rel={judge_result['answer_relevance']:.2f}"
                    if judge_result
                    else "judge=skipped"
                )
                print(
                    f"  [{idx:02d}/{len(dataset):02d}] {qid} ({item['category']}) | "
                    f"hit={term_hit} | ref={refused} | {judge_summary} | "
                    f"tot={latency.get('total_ms', 0):.0f}ms"
                )

                time.sleep(args.sleep)

    summaries = [compute_mode_summary(mode, all_records[mode]) for mode in MODES]

    results_path = EVAL_DIR / "results.json"
    results_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "api_url": base_url,
        "top_k": args.top_k,
        "summaries": summaries,
        "results": all_records,
    }
    results_path.write_text(
        json.dumps(results_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    report_md = render_markdown_report(summaries, all_records, dataset_path, args.top_k)
    report_path = EVAL_DIR / "REPORT.md"
    report_path.write_text(report_md, encoding="utf-8")

    print("\n" + "=" * 80)
    print(report_md)
    print("=" * 80)
    print(f"Saved detailed logs to: {results_path}")
    print(f"Saved Markdown report to: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
