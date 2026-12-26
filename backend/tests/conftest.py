"""Shared fixtures. Tests never download a model: FakeEmbedder stands in for both models,
so the suite runs in seconds and asserts on our code rather than on a model's weights."""

import sys
import zlib
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.corpus import Chunk  # noqa: E402
from app.sparse import Bm25Stats  # noqa: E402
from app.store import Store  # noqa: E402
from app.text import tokenize  # noqa: E402

DIM = 64


class FakeEmbedder:
    """Deterministic stand-in: a bag-of-words vector and a term-overlap reranker."""

    def __init__(self) -> None:
        self.dense_model = "fake-dense"
        self.rerank_model = "fake-rerank"

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * DIM
        for token in tokenize(text):
            vector[zlib.crc32(token.encode()) % DIM] += 1.0
        norm = sum(value * value for value in vector) ** 0.5 or 1.0
        return [value / norm for value in vector]

    def embed_documents(self, texts, batch_size=32):
        return [self._vector(text) for text in texts]

    def embed_query(self, text):
        return self._vector(text)

    def rerank(self, query, passages):
        wanted = set(tokenize(query))
        return [float(len(wanted & set(tokenize(passage)))) for passage in passages]


CHUNKS = [
    Chunk("post-a-000", "post-a", "Post A", "2026-01-01", "https://example.com/a",
          "Data leakage happens when the model sees information it will not have in production."),
    Chunk("post-a-001", "post-a", "Post A", "2026-01-01", "https://example.com/a",
          "Missing values can be dropped, filled with the median, or predicted from other columns."),
    Chunk("post-b-002", "post-b", "Post B", "2026-02-01", "https://example.com/b",
          "Recommendations get stuck in an echo chamber when the system only shows what you already like."),
    Chunk("post-b-003", "post-b", "Post B", "2026-02-01", "https://example.com/b",
          "Spotify turns each song into a vector and compares the vectors to find similar songs."),
    Chunk("post-c-004", "post-c", "Post C", "2026-03-01", "https://example.com/c",
          "Cross-validation splits the data into folds so every row is used for validation once."),
]


@pytest.fixture
def chunks():
    return CHUNKS


@pytest.fixture
def stats(chunks):
    return Bm25Stats.build([tokenize(chunk.text) for chunk in chunks])


@pytest.fixture
def store(chunks, stats):
    store = Store(__import__("qdrant_client").QdrantClient(":memory:"), "test", DIM)
    store.ensure_collection(recreate=True)
    store.upsert(
        ids=list(range(len(chunks))),
        dense=FakeEmbedder().embed_documents([chunk.text for chunk in chunks]),
        sparse=[stats.doc_vector(tokenize(chunk.text)) for chunk in chunks],
        payloads=[
            {"chunk_id": c.id, "doc": c.doc, "title": c.title, "date": c.date, "url": c.url, "text": c.text}
            for c in chunks
        ],
    )
    return store


@pytest.fixture
def embedder():
    return FakeEmbedder()
