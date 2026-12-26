"""Measure the pipeline instead of trusting it.

For every labelled question, each system ranks the corpus and we record where the first
correct passage landed. From those ranks: recall@k (was the right passage in the top k?)
and MRR (1/rank of the first correct passage, averaged). Latency is measured per query.

Run it with `python -m app.scorecard`. It writes results/scorecard.json so the numbers in
the README can be reproduced and diffed.
"""

import argparse
import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

from .config import settings as default_settings
from .search import MODES, SearchService

REPO_ROOT = Path(__file__).resolve().parents[2]
SYSTEMS = ("dense", "sparse", "hybrid", "hybrid+rerank")


def load_questions(data_dir: str) -> list[dict]:
    return json.loads((Path(data_dir) / "questions.json").read_text())["questions"]


def first_relevant_rank(chunk_ids: list[str], relevant: set[str]) -> int | None:
    for position, chunk_id in enumerate(chunk_ids, start=1):
        if chunk_id in relevant:
            return position
    return None


def summarise(ranks: list[int | None], latencies: list[float]) -> dict:
    total = len(ranks)
    metrics = {
        "recall@1": round(sum(1 for r in ranks if r == 1) / total, 3),
        "recall@5": round(sum(1 for r in ranks if r and r <= 5) / total, 3),
        "recall@10": round(sum(1 for r in ranks if r and r <= 10) / total, 3),
        "mrr": round(sum(1 / r for r in ranks if r) / total, 3),
        "misses": sum(1 for r in ranks if r is None),
    }
    ordered = sorted(latencies)
    metrics["latency_ms"] = {
        "mean": round(statistics.fmean(latencies), 1),
        "median": round(statistics.median(latencies), 1),
        "p95": round(ordered[min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))], 1),
    }
    return metrics


def run(service: SearchService, questions: list[dict], depth: int = 10) -> dict:
    # One throwaway query so the first measured query is not paying for model warm-up.
    service.search("warm up", mode="hybrid+rerank", top_k=1)
    per_question = []
    for item in questions:
        relevant = set(item["relevant"])
        row = {"id": item["id"], "question": item["question"], "relevant": sorted(relevant), "systems": {}}
        for system in SYSTEMS:
            started = time.perf_counter()
            hits = service.search(item["question"], mode=system, top_k=depth)
            took_ms = (time.perf_counter() - started) * 1000
            rank = first_relevant_rank([hit.chunk.id for hit in hits], relevant)
            row["systems"][system] = {
                "rank": rank,
                "top": hits[0].chunk.id if hits else None,
                "ms": round(took_ms, 1),
            }
        per_question.append(row)

    systems = {}
    for system in SYSTEMS:
        ranks = [row["systems"][system]["rank"] for row in per_question]
        latencies = [row["systems"][system]["ms"] for row in per_question]
        systems[system] = summarise(ranks, latencies)
    return {"systems": systems, "per_question": per_question}


def main() -> None:
    parser = argparse.ArgumentParser(description="Score every retrieval system on the labelled questions.")
    parser.add_argument("--data-dir", default=default_settings.data_dir)
    parser.add_argument("--out", default=str(REPO_ROOT / "results" / "scorecard.json"))
    parser.add_argument("--depth", type=int, default=10)
    args = parser.parse_args()

    settings = default_settings.model_copy(update={"data_dir": args.data_dir})
    service = SearchService.from_settings(settings)
    questions = load_questions(settings.data_dir)
    report = run(service, questions, depth=args.depth)
    report.update(
        {
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "questions": len(questions),
            "passages": len(service.chunks),
            "posts": len({chunk.doc for chunk in service.chunks}),
            "dense_model": settings.dense_model,
            "rerank_model": settings.rerank_model,
            "depth": args.depth,
        }
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))

    header = f"{'system':16} {'R@1':>6} {'R@5':>6} {'R@10':>6} {'MRR':>6} {'p95 ms':>7} {'miss':>5}"
    print(header)
    print("-" * len(header))
    for name, m in report["systems"].items():
        print(
            f"{name:16} {m['recall@1']:6.2f} {m['recall@5']:6.2f} {m['recall@10']:6.2f}"
            f" {m['mrr']:6.3f} {m['latency_ms']['p95']:7.0f} {m['misses']:5d}"
        )
    print(f"\n{len(questions)} questions, {len(service.chunks)} passages. Wrote {args.out}")


if __name__ == "__main__":
    main()
