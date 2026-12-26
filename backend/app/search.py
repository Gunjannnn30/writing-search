"""The search pipeline: two retrievers, a fusion step, a reranker, and an explanation.

    query
      |-- dense retriever  (bge-small-en-v1.5 + Qdrant cosine)
      |-- sparse retriever (BM25 weights + Qdrant sparse dot product)
      |
      +-- Qdrant RRF fusion -> candidate passages
                |
                +-- cross-encoder rerank -> final order, with every intermediate score kept

Every stage's score and rank is carried into the result so the UI can show why a passage
won instead of just asserting that it did.
"""

import json
from dataclasses import dataclass
from pathlib import Path

from qdrant_client import models

from .config import Settings
from .corpus import Chunk, load_chunks
from .embed import Embedder
from .sparse import Bm25Stats
from .store import Store, make_client
from .text import matched_terms, snippet, tokenize

MODES = ("hybrid+rerank", "hybrid", "dense", "sparse")


@dataclass
class Hit:
    rank: int
    chunk: Chunk
    scores: dict[str, float]
    ranks: dict[str, int | None]
    matched: list[str]

    def to_dict(self, terms: list[str]) -> dict:
        return {
            "rank": self.rank,
            "chunk_id": self.chunk.id,
            "title": self.chunk.title,
            "date": self.chunk.date,
            "url": self.chunk.url,
            "snippet": snippet(self.chunk.text, terms),
            "text": self.chunk.text,
            "matched_terms": self.matched,
            "scores": {k: round(v, 4) for k, v in self.scores.items()},
            "ranks": self.ranks,
            "why": explain(self),
        }


def explain(hit: Hit) -> str:
    """One sentence an interviewer would accept as an answer to "why did this win?"."""
    parts = []
    if "rerank" in hit.scores:
        parts.append(
            f"Reranker put it at position {hit.rank} with a score of {hit.scores['rerank']:.2f}"
        )
    found_by = []
    if hit.ranks.get("dense") is not None:
        found_by.append(f"embeddings #{hit.ranks['dense']}")
    if hit.ranks.get("sparse") is not None:
        found_by.append(f"keyword #{hit.ranks['sparse']}")
    if found_by:
        parts.append("Found by " + " and ".join(found_by))
    if hit.matched:
        parts.append(f"Matches the words {', '.join(hit.matched)}")
    else:
        parts.append("Shares no exact word with the query, so it is here on meaning alone")
    return ". ".join(parts) + "."


class SearchService:
    def __init__(self, store: Store, embedder, chunks: list[Chunk], stats: Bm25Stats,
                 settings: Settings) -> None:
        self.store = store
        self.embedder = embedder
        self.chunks = chunks
        self.stats = stats
        self.settings = settings

    @classmethod
    def from_settings(cls, settings: Settings, embedder=None) -> "SearchService":
        chunks = load_chunks(settings.data_dir)
        stats = Bm25Stats.from_json(
            (Path(settings.data_dir) / "index" / "bm25_stats.json").read_text()
        )
        manifest = json.loads((Path(settings.data_dir) / "index" / "manifest.json").read_text())
        store = Store(make_client(settings), settings.collection, dim=manifest["dim"])
        embedder = embedder or Embedder(settings.dense_model, settings.rerank_model)
        return cls(store, embedder, chunks, stats, settings)

    def _ranks(self, hits: list[tuple[int, float]]) -> tuple[dict[int, float], dict[int, int]]:
        return (
            {point_id: score for point_id, score in hits},
            {point_id: rank for rank, (point_id, _) in enumerate(hits, start=1)},
        )

    def search(self, query: str, mode: str = "hybrid+rerank", top_k: int | None = None) -> list[Hit]:
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}, expected one of {MODES}")
        top_k = top_k or self.settings.top_k
        terms = tokenize(query)
        if not terms:
            return []

        dense_vector = self.embedder.embed_query(query)
        sparse_vector = self.stats.query_vector(terms)
        candidates = max(self.settings.candidates, top_k)

        # Both retrievers always run: the extra two queries are milliseconds, and they are
        # what lets every result show all of its scores. A latency-tuned service would
        # skip this and keep only the scores of the mode it is serving.
        dense_scores, dense_ranks = self._ranks(self.store.dense_search(dense_vector, candidates))
        sparse_scores, sparse_ranks = self._ranks(self.store.sparse_search(sparse_vector, candidates))
        fused = self.store.hybrid_search(
            dense_vector, sparse_vector, limit=self.settings.fuse_limit, prefetch=candidates
        )
        fusion_scores, fusion_ranks = self._ranks(fused)

        if mode == "dense":
            order = list(dense_ranks)[:top_k]
        elif mode == "sparse":
            order = list(sparse_ranks)[:top_k]
        else:
            order = [point_id for point_id, _ in fused]

        rerank_scores: dict[int, float] = {}
        if mode == "hybrid+rerank" and order:
            passages = [self.chunks[i].text[: self.settings.rerank_chars] for i in order]
            for point_id, score in zip(order, self.embedder.rerank(query, passages)):
                rerank_scores[point_id] = score
            order = sorted(order, key=lambda i: rerank_scores[i], reverse=True)

        order = order[:top_k]
        hits: list[Hit] = []
        for rank, point_id in enumerate(order, start=1):
            chunk = self.chunks[point_id]
            scores = {"fusion": fusion_scores.get(point_id, 0.0)}
            if point_id in dense_scores:
                scores["dense"] = dense_scores[point_id]
            if point_id in sparse_scores:
                scores["sparse"] = sparse_scores[point_id]
            if point_id in rerank_scores:
                scores["rerank"] = rerank_scores[point_id]
            hits.append(
                Hit(
                    rank=rank,
                    chunk=chunk,
                    scores=scores,
                    ranks={
                        "dense": dense_ranks.get(point_id),
                        "sparse": sparse_ranks.get(point_id),
                        "fusion": fusion_ranks.get(point_id),
                    },
                    matched=matched_terms(chunk.text, terms),
                )
            )
        return hits
