from app.config import Settings
from app.scorecard import first_relevant_rank, run, summarise
from app.search import SearchService


def test_first_relevant_rank_finds_the_earliest_hit():
    assert first_relevant_rank(["a", "b", "c"], {"b", "c"}) == 2
    assert first_relevant_rank(["a", "b"], {"z"}) is None


def test_summarise_computes_recall_and_mrr():
    metrics = summarise([1, 2, None, 5], [10.0, 20.0, 30.0, 40.0])
    assert metrics["recall@1"] == 0.25
    assert metrics["recall@5"] == 0.75
    assert metrics["recall@10"] == 0.75
    assert metrics["mrr"] == round((1 + 0.5 + 0.2) / 4, 3)
    assert metrics["misses"] == 1
    assert metrics["latency_ms"]["median"] == 25.0


def test_run_scores_every_system(store, embedder, chunks, stats):
    service = SearchService(store, embedder, chunks, stats, Settings(top_k=3, fuse_limit=4, candidates=4))
    questions = [
        {"id": "q1", "question": "data leakage in production", "relevant": ["post-a-000"]},
        {"id": "q2", "question": "echo chamber recommendations", "relevant": ["post-b-002"]},
    ]
    report = run(service, questions)
    assert set(report["systems"]) == {"dense", "sparse", "hybrid", "hybrid+rerank"}
    assert report["per_question"][0]["systems"]["hybrid+rerank"]["rank"] is not None
    assert 0.0 <= report["systems"]["hybrid"]["mrr"] <= 1.0
