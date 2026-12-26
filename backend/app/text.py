"""Tokenising and snippets.

Everything downstream (BM25 weights, term highlighting, coverage scoring) works on the
output of `tokenize`, so this file decides what "the same word" means for the whole app.
"""

import re

# Words carry no signal for retrieval, so they are dropped before scoring.
STOPWORDS = frozenset(
    """a about after all also am an and any are as at be because been before being but by can
    could did do does doing done for from had has have having he her here hers him his how i if
    in into is it its itself just me more most my no nor not now of off on once only or other
    our out over own same she should so some such than that the their them then there these they
    this those through to too under until up very was we were what when where which while who
    whom why will with would you your yours""".split()
)

_WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def tokenize(text: str) -> list[str]:
    """Lowercase, split on anything that is not a letter or digit, drop stopwords.

    No stemming and no lemmatising: "recommend" and "recommendations" are different
    tokens here. That is a real weakness, documented in the README.
    """
    return [w for w in _WORD.findall(text.lower()) if w not in STOPWORDS and len(w) > 1]


def snippet(text: str, terms: list[str], width: int = 260) -> str:
    """A window of `text` around the first query term that appears, for the result card."""
    lowered = text.lower()
    at = -1
    for term in terms:
        found = lowered.find(term)
        if found != -1 and (at == -1 or found < at):
            at = found
    if at == -1:
        return text[:width].strip() + ("…" if len(text) > width else "")
    start = max(0, at - width // 3)
    end = min(len(text), start + width)
    cut = text[start:end].strip()
    return ("…" if start > 0 else "") + cut + ("…" if end < len(text) else "")


def matched_terms(text: str, terms: list[str]) -> list[str]:
    """Which query terms actually occur in this passage, in query order."""
    present = set(tokenize(text))
    return [t for t in terms if t in present]
