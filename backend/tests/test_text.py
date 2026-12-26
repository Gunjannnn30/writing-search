from app.text import matched_terms, snippet, tokenize


def test_tokenize_lowercases_and_drops_stopwords():
    assert tokenize("The Model Sees The DATA") == ["model", "sees", "data"]


def test_tokenize_keeps_numbers_and_short_words():
    assert tokenize("top 10 bugs, 128-byte buffer") == ["top", "10", "bugs", "128", "byte", "buffer"]


def test_snippet_centres_on_the_first_matching_term():
    text = "a" * 300 + " leakage " + "b" * 300
    cut = snippet(text, ["leakage"], width=100)
    assert "leakage" in cut
    assert cut.startswith("…") and cut.endswith("…")


def test_snippet_falls_back_to_the_start_when_nothing_matches():
    assert snippet("short passage", ["absent"]) == "short passage"


def test_matched_terms_keeps_query_order_and_ignores_absent_words():
    assert matched_terms("data leakage in production", ["leakage", "absent", "data"]) == ["leakage", "data"]
