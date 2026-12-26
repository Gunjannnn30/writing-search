"""Record real search responses into the frontend, for the static demo build.

The published demo has no backend behind it, so `npm run snapshot:build` needs answers it
can replay. This script produces them by calling the same SearchService the API uses, so
every number on the demo page came out of the real pipeline.

Run: python -m app.snapshot
"""

import json
import time
from datetime import datetime, timezone
from pathlib import Path

from .config import settings
from .search import MODES, SearchService
from .text import tokenize

REPO_ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    service = SearchService.from_settings(settings)
    examples = json.loads((Path(settings.data_dir) / "examples.json").read_text())["examples"]
    manifest = json.loads((Path(settings.data_dir) / "index" / "manifest.json").read_text())

    responses = {}
    for question in examples:
        for mode in MODES:
            started = time.perf_counter()
            hits = service.search(question, mode=mode)
            responses[f"{mode}|{question}"] = {
                "query": question,
                "mode": mode,
                "took_ms": round((time.perf_counter() - started) * 1000, 1),
                "count": len(hits),
                "results": [
                    {**hit.to_dict(tokenize(question)), "text": hit.chunk.text[:1200]} for hit in hits
                ],
            }

    snapshot = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "note": "Real responses recorded from the running API. Replayed by the static demo build.",
        "health": {
            "status": "ok",
            "passages": len(service.chunks),
            "posts": manifest.get("posts"),
            "dense_model": settings.dense_model,
            "rerank_model": settings.rerank_model,
            "index_built_at": manifest.get("built_at"),
        },
        "examples": examples,
        "responses": responses,
    }
    out = REPO_ROOT / "frontend" / "public" / "snapshot.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(snapshot, indent=1))
    print(f"wrote {out} ({out.stat().st_size // 1024} KB, {len(responses)} responses)")


if __name__ == "__main__":
    main()
