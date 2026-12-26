from app.sparse import Bm25Stats, term_index
from app.text import tokenize


def test_idf_is_higher_for_a_rarer_term(stats):
    assert stats.idf("leakage") > stats.idf("data")
    assert stats.idf("data") > 0


def test_term_index_is_stable_and_positive():
    assert term_index("leakage") == term_index("leakage")
    assert 0 <= term_index("leakage") < 2**31


def test_repeating_a_term_increases_its_weight_but_with_diminishing_returns(stats):
    once = dict(zip(*[stats.doc_vector(tokenize("data leakage")).indices, stats.doc_vector(tokenize("data leakage")).values]))
    twice_tokens = tokenize("data leakage") + ["data"]
    twice = stats.doc_vector(twice_tokens)
    single = stats.doc_vector(tokenize("data leakage"))
    idx = term_index("data")
    w1 = single.values[single.indices.index(idx)]
    w2 = twice.values[twice.indices.index(idx)]
    assert w2 > w1
    assert w2 < 2 * w1


def test_query_vector_holds_each_term_once(stats):
    vector = stats.query_vector(tokenize("data data leakage"))
    assert len(vector.indices) == 2
    assert set(vector.values) == {1.0}


def test_stats_round_trip_through_json(stats):
    restored = Bm25Stats.from_json(stats.to_json())
    assert restored.n_docs == stats.n_docs
    assert restored.avg_len == stats.avg_len
    assert restored.idf("leakage") == stats.idf("leakage")
