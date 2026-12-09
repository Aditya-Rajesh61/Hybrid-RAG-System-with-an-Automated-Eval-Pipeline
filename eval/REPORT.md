# Hybrid RAG Evaluation Report

- **Generated:** 2026-12-09 16:37 UTC
- **Dataset:** `dataset.json` (10 questions, `top_k=5`)

## Mode Comparison Summary

| Mode | Context Term Hit Rate | Avg Faithfulness | Avg Answer Relevance | Citation Rate | Refusal Accuracy | Avg Retrieval (ms) | Avg Rerank (ms) | Avg Generation (ms) | Avg Total (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `vector` | 100.0% | 1.00 | 1.00 | 80.0% | 80.0% | 505.1 | 0.0 | 3668.6 | 4179.2 |
| `hybrid` | 100.0% | 1.00 | 1.00 | 70.0% | 80.0% | 217.0 | 0.0 | 2628.1 | 2845.2 |
| `hybrid_rerank` | 100.0% | 1.00 | 1.00 | 50.0% | 100.0% | 291.8 | 4447.8 | 1918.3 | 6658.2 |

## Per-Question Breakdown

| ID | Category | Mode | Term Hit | Faithfulness | Relevance | Citation | Refused | Total (ms) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| q01 | semantic | `vector` | Yes | 1.00 | 1.00 | Yes | No | 7249.7 |
| q02 | semantic | `vector` | Yes | 1.00 | 1.00 | Yes | No | 5033.1 |
| q03 | semantic | `vector` | Yes | 1.00 | 1.00 | Yes | No | 4678.8 |
| q04 | semantic | `vector` | Yes | 1.00 | 1.00 | Yes | No | 3763.8 |
| q05 | keyword | `vector` | Yes | 1.00 | 1.00 | Yes | No | 2238.5 |
| q06 | keyword | `vector` | Yes | 1.00 | 1.00 | Yes | No | 1506.4 |
| q07 | keyword | `vector` | Yes | 1.00 | 1.00 | Yes | No | 2131.5 |
| q08 | keyword | `vector` | Yes | 1.00 | 1.00 | Yes | No | 1933.0 |
| q09 | out_of_domain | `vector` | — | — | — | No | No | 4947.6 |
| q10 | out_of_domain | `vector` | — | — | — | No | No | 8309.2 |
| q01 | semantic | `hybrid` | Yes | 1.00 | 1.00 | Yes | No | 1676.9 |
| q02 | semantic | `hybrid` | Yes | 1.00 | 1.00 | Yes | No | 6285.2 |
| q03 | semantic | `hybrid` | Yes | 1.00 | 1.00 | Yes | No | 3671.4 |
| q04 | semantic | `hybrid` | Yes | 1.00 | 1.00 | Yes | No | 3193.8 |
| q05 | keyword | `hybrid` | Yes | 1.00 | 1.00 | Yes | No | 1702.4 |
| q06 | keyword | `hybrid` | Yes | 1.00 | 1.00 | No | No | 1529.1 |
| q07 | keyword | `hybrid` | Yes | 1.00 | 1.00 | Yes | No | 1617.5 |
| q08 | keyword | `hybrid` | Yes | 1.00 | 1.00 | Yes | No | 6209.0 |
| q09 | out_of_domain | `hybrid` | — | — | — | No | No | 1334.6 |
| q10 | out_of_domain | `hybrid` | — | — | — | No | No | 1232.4 |
| q01 | semantic | `hybrid_rerank` | Yes | 1.00 | 1.00 | Yes | No | 10087.7 |
| q02 | semantic | `hybrid_rerank` | Yes | 1.00 | 1.00 | No | No | 4620.7 |
| q03 | semantic | `hybrid_rerank` | Yes | 1.00 | 1.00 | Yes | No | 6757.7 |
| q04 | semantic | `hybrid_rerank` | Yes | 1.00 | 1.00 | No | No | 7457.3 |
| q05 | keyword | `hybrid_rerank` | Yes | 1.00 | 1.00 | No | No | 6970.0 |
| q06 | keyword | `hybrid_rerank` | Yes | 1.00 | 1.00 | No | No | 9432.0 |
| q07 | keyword | `hybrid_rerank` | Yes | 1.00 | 1.00 | Yes | No | 6671.8 |
| q08 | keyword | `hybrid_rerank` | Yes | 1.00 | 1.00 | Yes | No | 6127.4 |
| q09 | out_of_domain | `hybrid_rerank` | — | — | — | — | Yes | 3789.3 |
| q10 | out_of_domain | `hybrid_rerank` | — | — | — | — | Yes | 4668.0 |
