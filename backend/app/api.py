"""The HTTP surface. Three read endpoints and a health check, nothing else.

Deliberately thin: every decision lives in search.py, so the API can be tested with a
stub service and the pipeline can be tested without HTTP.
"""

import json
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from .config import settings
from .search import MODES, SearchService
from .text import tokenize


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Models load once at startup (~2 s). Doing it per request would add that to every query.
    app.state.service = SearchService.from_settings(settings)
    yield


app = FastAPI(title="Writing search", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in settings.cors_origins.split(",") if origin.strip()],
    allow_methods=["GET"],
    allow_headers=["*"],
)


def service() -> SearchService:
    return app.state.service


@app.get("/health")
def health() -> dict:
    manifest_path = Path(settings.data_dir) / "index" / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    return {
        "status": "ok",
        "passages": service().store.count(),
        "posts": manifest.get("posts"),
        "dense_model": settings.dense_model,
        "rerank_model": settings.rerank_model,
        "index_built_at": manifest.get("built_at"),
    }


@app.get("/search")
def search(
    q: str = Query(..., min_length=1, max_length=300, description="What you are looking for"),
    mode: str = Query("hybrid+rerank", description="One of: " + ", ".join(MODES)),
    top_k: int = Query(8, ge=1, le=20),
) -> dict:
    started = time.perf_counter()
    try:
        hits = service().search(q, mode=mode, top_k=top_k)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    terms = tokenize(q)
    return {
        "query": q,
        "mode": mode,
        "took_ms": round((time.perf_counter() - started) * 1000, 1),
        "count": len(hits),
        "results": [hit.to_dict(terms) for hit in hits],
    }


@app.get("/examples")
def examples() -> dict:
    """The suggested questions the UI shows as chips."""
    return json.loads((Path(settings.data_dir) / "examples.json").read_text())


@app.get("/documents")
def documents() -> dict:
    seen: dict[str, dict] = {}
    for chunk in service().chunks:
        entry = seen.setdefault(
            chunk.doc, {"doc": chunk.doc, "title": chunk.title, "date": chunk.date,
                        "url": chunk.url, "passages": 0}
        )
        entry["passages"] += 1
    posts = sorted(seen.values(), key=lambda row: row["date"], reverse=True)
    return {"count": len(posts), "posts": posts}


@app.get("/scorecard")
def scorecard() -> dict:
    path = Path(__file__).resolve().parents[2] / "results" / "scorecard.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="no scorecard yet: run python -m app.scorecard")
    return json.loads(path.read_text())
