"""Build the index: chunk corpus -> BM25 statistics + dense vectors -> one Qdrant collection.

Run it with `python -m app.index`. It is the only slow step (a few seconds on CPU for
270 passages, most of it model loading), and it is idempotent: it rebuilds the collection
from scratch every time.
"""

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from .config import Settings, settings as default_settings
from .corpus import load_chunks
from .embed import Embedder
from .sparse import Bm25Stats
from .store import Store, make_client
from .text import tokenize


def build(settings: Settings, recreate: bool = True) -> dict:
    started = time.time()
    chunks = load_chunks(settings.data_dir)
    tokens = [tokenize(chunk.text) for chunk in chunks]
    stats = Bm25Stats.build(tokens)

    embedder = Embedder(settings.dense_model, settings.rerank_model)
    dense = embedder.embed_documents([chunk.text for chunk in chunks])
    sparse = [stats.doc_vector(t) for t in tokens]

    store = Store(make_client(settings), settings.collection, dim=len(dense[0]))
    store.ensure_collection(recreate=recreate)
    store.upsert(
        ids=list(range(len(chunks))),
        dense=dense,
        sparse=sparse,
        payloads=[
            {
                "chunk_id": chunk.id,
                "doc": chunk.doc,
                "title": chunk.title,
                "date": chunk.date,
                "url": chunk.url,
                "text": chunk.text,
            }
            for chunk in chunks
        ],
    )

    index_dir = Path(settings.data_dir) / "index"
    index_dir.mkdir(parents=True, exist_ok=True)
    (index_dir / "bm25_stats.json").write_text(stats.to_json())
    manifest = {
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dense_model": settings.dense_model,
        "rerank_model": settings.rerank_model,
        "dim": len(dense[0]),
        "chunks": len(chunks),
        "posts": len({chunk.doc for chunk in chunks}),
        "avg_tokens": round(stats.avg_len, 1),
        "corpus_sha256": hashlib.sha256(
            "".join(chunk.text for chunk in chunks).encode("utf-8")
        ).hexdigest()[:16],
        "build_seconds": round(time.time() - started, 1),
    }
    (index_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the search index.")
    parser.add_argument("--data-dir", default=default_settings.data_dir)
    args = parser.parse_args()
    manifest = build(default_settings.model_copy(update={"data_dir": args.data_dir}))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
