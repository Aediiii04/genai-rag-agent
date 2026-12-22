"""
Reproducible RAG retrieval benchmark comparing:
  1. dense          (ChromaDB cosine similarity baseline — v1.0)
  2. hybrid         (Dense + Okapi BM25 + Reciprocal Rank Fusion, k=60)
  3. hybrid_rerank  (Hybrid RRF + FlashRank ONNX cross-encoder reranking — v2.0)

Usage:
    python -m eval.run_eval
    python -m eval.run_eval --dataset eval/dataset.json --out eval/results.json
"""

import argparse
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app import db
from app.rag import clear_documents, index_text_v2, retrieve_hybrid

EVAL_CHAT_ID = "__eval_bench_suite__"
MODES = ["dense", "hybrid", "hybrid_rerank"]


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return round(ordered[idx], 1)


def _summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"n": 0, "hit@1": 0.0, "hit@3": 0.0, "hit@5": 0.0, "mrr@5": 0.0, "avg_ms": 0.0, "p95_ms": 0.0}
    latencies = [r["latency_ms"] for r in records]
    return {
        "n": n,
        "hit@1": round(sum(r["hit@1"] for r in records) / n, 3),
        "hit@3": round(sum(r["hit@3"] for r in records) / n, 3),
        "hit@5": round(sum(r["hit@5"] for r in records) / n, 3),
        "mrr@5": round(sum(r["rr@5"] for r in records) / n, 3),
        "avg_ms": round(sum(latencies) / n, 1),
        "p95_ms": _percentile(latencies, 95),
    }


def run_benchmark(dataset_path: Path, out_path: Path, top_k: int = 5) -> dict[str, Any]:
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    passages = dataset["passages"]
    queries = dataset["queries"]

    db.init_db()
    # Ensure a clean slate before indexing
    clear_documents(EVAL_CHAT_ID)
    db.delete_chat(EVAL_CHAT_ID)

    summary_by_mode: dict[str, Any] = {}
    per_query: dict[str, dict[str, Any]] = {
        q["id"]: {"type": q["type"], "query": q["query"], "ranks": {}}
        for q in queries
    }

    try:
        db.create_chat(EVAL_CHAT_ID, title="Evaluation Benchmark (Temp)")
        print(f"Indexing {len(passages)} benchmark passages...")
        t_idx = time.perf_counter()
        for p in passages:
            index_text_v2(text=p["text"], name=p["title"], chat_id=EVAL_CHAT_ID)
        index_sec = round(time.perf_counter() - t_idx, 2)
        print(f"Indexed in {index_sec}s. Running warm-up query (loads embedder + FlashRank ONNX)...")

        # Warm-up excludes one-time model load from steady-state latency metrics
        retrieve_hybrid(
            query="warmup retrieval benchmark",
            chat_id=EVAL_CHAT_ID,
            final_k=top_k,
            mode="hybrid_rerank",
        )

        for mode in MODES:
            records: list[dict[str, Any]] = []
            for q in queries:
                relevant = set(q["relevant_sources"])
                t0 = time.perf_counter()
                res = retrieve_hybrid(
                    query=q["query"],
                    chat_id=EVAL_CHAT_ID,
                    final_k=top_k,
                    mode=mode,
                )
                elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

                first_rank: int | None = None
                for rank_i, chunk in enumerate(res["chunks"], start=1):
                    if chunk["source"] in relevant:
                        first_rank = rank_i
                        break

                rec = {
                    "id": q["id"],
                    "type": q["type"],
                    "rank": first_rank,
                    "hit@1": 1 if first_rank == 1 else 0,
                    "hit@3": 1 if first_rank is not None and first_rank <= 3 else 0,
                    "hit@5": 1 if first_rank is not None and first_rank <= 5 else 0,
                    "rr@5": (1.0 / first_rank) if (first_rank is not None and first_rank <= 5) else 0.0,
                    "latency_ms": elapsed_ms,
                }
                records.append(rec)
                per_query[q["id"]]["ranks"][mode] = first_rank

            lexical_recs = [r for r in records if r["type"] == "lexical"]
            semantic_recs = [r for r in records if r["type"] == "semantic"]
            summary_by_mode[mode] = {
                "overall": _summarize(records),
                "lexical": _summarize(lexical_recs),
                "semantic": _summarize(semantic_recs),
            }

        output = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "dataset": str(dataset_path),
            "corpus_size": len(passages),
            "query_count": len(queries),
            "top_k": top_k,
            "summary": summary_by_mode,
            "per_query": per_query,
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")

        # Print README-ready Markdown table
        print("\n### Retrieval Benchmark Summary (Overall)\n")
        print("| Mode | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Avg Latency (ms) | P95 Latency (ms) |")
        print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for mode in MODES:
            s = summary_by_mode[mode]["overall"]
            print(
                f"| `{mode}` | {s['hit@1']:.3f} | {s['hit@3']:.3f} | "
                f"{s['hit@5']:.3f} | {s['mrr@5']:.3f} | {s['avg_ms']:.1f} | {s['p95_ms']:.1f} |"
            )

        print("\n### Slice Breakdown (MRR@5)\n")
        print("| Mode | Lexical Queries | Semantic Queries |")
        print("| :--- | :---: | :---: |")
        for mode in MODES:
            lex = summary_by_mode[mode]["lexical"]["mrr@5"]
            sem = summary_by_mode[mode]["semantic"]["mrr@5"]
            print(f"| `{mode}` | {lex:.3f} | {sem:.3f} |")

        print("\n### Per-Query Rank (1 = best, `-` = outside top-5)\n")
        print("| ID | Type | Dense | Hybrid (RRF) | Hybrid + Rerank |")
        print("| :--- | :--- | :---: | :---: | :---: |")
        for qid, info in per_query.items():
            fmt = lambda r: str(r) if r is not None else "-"
            ranks = info["ranks"]
            print(
                f"| {qid} | {info['type']} | {fmt(ranks.get('dense'))} | "
                f"{fmt(ranks.get('hybrid'))} | {fmt(ranks.get('hybrid_rerank'))} |"
            )

        print(f"\nSaved JSON report to: {out_path}")
        return output
    finally:
        clear_documents(EVAL_CHAT_ID)
        db.delete_chat(EVAL_CHAT_ID)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Dense vs Hybrid RRF vs FlashRank Rerank")
    parser.add_argument("--dataset", type=Path, default=Path("eval/dataset.json"))
    parser.add_argument("--out", type=Path, default=Path("eval/results.json"))
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    run_benchmark(dataset_path=args.dataset, out_path=args.out, top_k=args.top_k)


if __name__ == "__main__":
    main()