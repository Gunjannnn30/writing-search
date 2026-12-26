from app.text import tokenize


def test_collection_holds_every_passage(store, chunks):
    assert store.count() == len(chunks)


def test_dense_search_finds_the_passage_about_the_query(store, embedder, chunks):
    hits = store.dense_search(embedder.embed_query("echo chamber recommendations"), limit=2)
    assert chunks[hits[0][0]].id == "post-b-002"


def test_sparse_search_finds_the_exact_words(store, stats, chunks):
    hits = store.sparse_search(stats.query_vector(tokenize("cross validation folds")), limit=2)
    assert chunks[hits[0][0]].id == "post-c-004"


def test_hybrid_search_returns_a_fused_ranking(store, stats, embedder, chunks):
    hits = store.hybrid_search(
        embedder.embed_query("data leakage in production"),
        stats.query_vector(tokenize("data leakage in production")),
        limit=3,
        prefetch=5,
    )
    assert chunks[hits[0][0]].id == "post-a-000"
    scores = [score for _, score in hits]
    assert scores == sorted(scores, reverse=True)
