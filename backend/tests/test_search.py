import pytest

from app.config import Settings
from app.search import MODES, SearchService


def build(store, embedder, chunks, stats):
    settings = Settings(top_k=3, fuse_limit=4, candidates=4, rerank_chars=200)
    return SearchService(store, embedder, chunks, stats, settings)


def test_hybrid_rerank_returns_ranked_hits_with_every_stage(store, embedder, chunks, stats):
    hits = build(store, embedder, chunks, stats).search("data leakage in production", mode="hybrid+rerank")
    assert 0 < len(hits) <= 3
    assert [hit.rank for hit in hits] == list(range(1, len(hits) + 1))
    first = hits[0]
    assert first.chunk.id == "post-a-000"
    assert {"dense", "sparse", "fusion", "rerank"} <= set(first.scores)
    assert first.ranks["fusion"] is not None
    assert first.to_dict(["data", "leakage"])["why"].startswith("Reranker put it at position 1")


def test_dense_mode_carries_no_rerank_score(store, embedder, chunks, stats):
    hits = build(store, embedder, chunks, stats).search("echo chamber", mode="dense")
    assert hits and "rerank" not in hits[0].scores


def test_sparse_mode_ranks_on_words_alone(store, embedder, chunks, stats):
    hits = build(store, embedder, chunks, stats).search("cross validation folds", mode="sparse")
    assert hits[0].chunk.id == "post-c-004"


def test_every_mode_returns_something_for_a_known_phrase(store, embedder, chunks, stats):
    service = build(store, embedder, chunks, stats)
    for mode in MODES:
        assert service.search("spotify song vector", mode=mode), mode


def test_unknown_mode_is_rejected(store, embedder, chunks, stats):
    with pytest.raises(ValueError):
        build(store, embedder, chunks, stats).search("anything", mode="magic")


def test_stopword_only_query_returns_nothing(store, embedder, chunks, stats):
    assert build(store, embedder, chunks, stats).search("the and of", mode="hybrid") == []


def test_to_dict_exposes_scores_ranks_and_a_snippet(store, embedder, chunks, stats):
    hit = build(store, embedder, chunks, stats).search("data leakage", mode="hybrid+rerank")[0]
    payload = hit.to_dict(["data", "leakage"])
    assert payload["chunk_id"] == hit.chunk.id
    assert payload["url"] == "https://example.com/a"
    assert payload["matched_terms"] == ["data", "leakage"]
    assert payload["why"].endswith(".")
    assert isinstance(payload["scores"]["fusion"], float)
