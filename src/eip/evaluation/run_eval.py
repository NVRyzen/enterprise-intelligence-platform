"""Automated RAG evaluation.

Retrieval mode (no LLM calls unless ``--rewrite``):
    python -m eip.evaluation.run_eval --mode retrieval

End-to-end mode (calls Claude; measures citation accuracy and answer faithfulness
through the full multi-agent graph):
    python -m eip.evaluation.run_eval --mode e2e --limit 10

Ablations: ``--no-rerank``, ``--dense-only``, ``--sparse-only``, ``--rewrite``.
The evaluation uses an isolated temporary database seeded with ``data/sample_docs``.
Results are printed and written to ``data/eval/results/<timestamp>.json``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

from eip.config import Settings
from eip.evaluation.metrics import RelevantSpan, first_relevant_rank, mrr, ndcg_at_k, recall_at_k
from eip.retrieval.index import TenantIndex
from eip.security.principal import Clearance, Principal

ROOT = Path(__file__).resolve().parents[3]
DATASET = ROOT / "data" / "eval" / "retrieval_eval.jsonl"
RESULTS_DIR = ROOT / "data" / "eval" / "results"

EVAL_PRINCIPAL = Principal(
    user_id="eval",
    tenant_id="acme",
    roles=["admin"],
    department="engineering",
    clearance=Clearance.RESTRICTED,
)


def load_dataset(path: Path = DATASET) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _patch_search(mode: str) -> None:
    """Ablation: drop one side of the hybrid search."""
    original = TenantIndex.search

    def search(self, *args, **kwargs):
        dense, sparse = original(self, *args, **kwargs)
        return (dense, []) if mode == "dense" else ([], sparse)

    TenantIndex.search = search  # type: ignore[method-assign]


async def _build(settings: Settings):
    from eip.seed import seed
    from eip.services import build_services

    await seed(settings)
    return await build_services(settings, start_workers=False)


async def eval_retrieval(settings: Settings, k_values: list[int], rewrite: bool) -> dict:
    svc = await _build(settings)
    data = load_dataset()
    ranks, latencies, per_query = [], [], []
    for item in data:
        rel = [RelevantSpan(**r) for r in item["relevant"]]
        t0 = time.perf_counter()
        res = await svc.retriever.retrieve(
            EVAL_PRINCIPAL, item["question"], top_k=max(k_values), rewrite=rewrite
        )
        latencies.append((time.perf_counter() - t0) * 1000)
        rank = first_relevant_rank([(c.source, c.text) for c in res.chunks], rel)
        ranks.append(rank)
        per_query.append(
            {
                "id": item["id"],
                "question": item["question"],
                "rank": rank,
                "top_sources": [c.source for c in res.chunks],
            }
        )
    await svc.db.dispose()
    return {
        "n": len(data),
        **{f"recall@{k}": round(recall_at_k(ranks, k), 4) for k in k_values},
        "mrr": round(mrr(ranks), 4),
        **{f"ndcg@{k}": round(ndcg_at_k(ranks, k), 4) for k in k_values},
        "latency_ms_p50": round(statistics.median(latencies), 1),
        "misses": [q for q in per_query if q["rank"] is None or q["rank"] > max(k_values)],
        "per_query": per_query,
    }


async def eval_e2e(settings: Settings, limit: int | None) -> dict:
    from eip.services import QueryService

    svc = await _build(settings)
    qs = QueryService(svc)
    data = load_dataset()[: limit or None]
    rows, cit_valid, cit_total, faith_scores, costs = [], 0, 0, [], []
    for item in data:
        result = await qs.ask(EVAL_PRINCIPAL, item["question"], use_cache=False)
        v = result.get("verification") or {}
        c = v.get("citations") or {}
        f = v.get("faithfulness") or {}
        cit_valid += c.get("valid", 0)
        cit_total += c.get("total", 0) + len(c.get("dangling_markers", []))
        if f.get("total_claims"):
            faith_scores.append(f["score"])
        costs.append(result["cost"]["total_cost_usd"])
        rows.append(
            {
                "id": item["id"],
                "status": result.get("status"),
                "answer": result.get("answer"),
                "citation_accuracy": c.get("accuracy"),
                "faithfulness": f.get("score"),
                "cost_usd": result["cost"]["total_cost_usd"],
            }
        )
        print(
            f"  {item['id']}: status={result.get('status')} cit={c.get('accuracy')} faith={f.get('score')}"
        )
    await svc.db.dispose()
    return {
        "n": len(data),
        "citation_accuracy": round(cit_valid / cit_total, 4) if cit_total else None,
        "answer_faithfulness": round(statistics.mean(faith_scores), 4) if faith_scores else None,
        "verified_rate": round(sum(r["status"] == "answered" for r in rows) / len(rows), 4)
        if rows
        else None,
        "avg_cost_usd": round(statistics.mean(costs), 6) if costs else 0.0,
        "per_query": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["retrieval", "e2e"], default="retrieval")
    ap.add_argument("--k", type=int, nargs="+", default=[1, 3, 5])
    ap.add_argument(
        "--rewrite", action="store_true", help="enable LLM query rewriting (calls Claude)"
    )
    ap.add_argument("--no-rerank", action="store_true")
    ap.add_argument("--dense-only", action="store_true")
    ap.add_argument("--sparse-only", action="store_true")
    ap.add_argument("--embedder", choices=["fastembed", "hash"], default=None)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    tmp = Path(tempfile.mkdtemp(prefix="eip-eval-"))
    overrides: dict = {
        "database_url": f"sqlite+aiosqlite:///{tmp / 'eval.db'}",
        "analytics_db_dir": tmp / "analytics",
        "semantic_cache_enabled": False,
        "query_rewriting_enabled": args.rewrite,
    }
    if args.no_rerank:
        overrides["reranker_provider"] = "none"
    if args.embedder:
        overrides["embedding_provider"] = args.embedder
    if args.dense_only:
        _patch_search("dense")
    if args.sparse_only:
        _patch_search("sparse")
    settings = Settings(**overrides)

    if args.mode == "retrieval":
        report = asyncio.run(eval_retrieval(settings, sorted(args.k), args.rewrite))
    else:
        report = asyncio.run(eval_e2e(settings, args.limit))

    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    report = {"timestamp": datetime.now(UTC).isoformat(), "config": config, **report}
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"{args.mode}-{datetime.now(UTC):%Y%m%dT%H%M%S}.json"
    out.write_text(json.dumps(report, indent=2, default=str))
    summary = {k: v for k, v in report.items() if k not in ("per_query", "misses")}
    print(json.dumps(summary, indent=2))
    if report.get("misses"):
        print("\nMisses:")
        for m in report["misses"]:
            print(f"  {m['id']}: {m['question']}  (rank={m['rank']}, got {m['top_sources'][:3]})")
    print(f"\nFull report: {out}")


if __name__ == "__main__":
    main()
