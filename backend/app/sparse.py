"""BM25 weights, stored as Qdrant sparse vectors.

Qdrant scores a sparse query as the dot product of query and document vectors, so the
whole of BM25 lives in the document vector: value = idf * saturated term frequency.
The query vector is just the query's unique terms, each with weight 1.0.

Why not a learned sparse model such as SPLADE? It would add another ~100 MB model for a
few points of recall on a 270-passage corpus. BM25 is the honest baseline, and here you
can read every number it uses.
"""

import json
import math
import zlib
from collections import Counter
from dataclasses import dataclass, field

from qdrant_client import models

K1 = 1.5  # how fast repeated terms stop helping
B = 0.75  # how much long passages are penalised


def term_index(term: str) -> int:
    """A stable 31-bit id for a term, so the same word gets the same index in every vector.

    Two different terms can collide (about 1 in 2^31 per pair). Collisions add a little
    noise to scores; on 30k-word vocabularies it is not worth a lookup table.
    """
    return zlib.crc32(term.encode("utf-8")) % (2**31)


@dataclass
class Bm25Stats:
    """Corpus statistics BM25 needs: how many passages, how long they are, how rare each term is."""

    n_docs: int
    avg_len: float
    df: dict[str, int] = field(default_factory=dict)

    @classmethod
    def build(cls, tokenised_docs: list[list[str]]) -> "Bm25Stats":
        df: Counter[str] = Counter()
        total = 0
        for tokens in tokenised_docs:
            total += len(tokens)
            df.update(set(tokens))
        n = len(tokenised_docs)
        return cls(n_docs=n, avg_len=(total / n if n else 0.0), df=dict(df))

    def idf(self, term: str) -> float:
        """Rarer terms weigh more. Always positive, so a match never counts against a passage."""
        df = self.df.get(term, 0)
        return math.log(1 + (self.n_docs - df + 0.5) / (df + 0.5))

    def doc_vector(self, tokens: list[str]) -> models.SparseVector:
        length = len(tokens) or 1
        weights: dict[int, float] = {}
        for term, tf in Counter(tokens).items():
            norm = (tf * (K1 + 1)) / (tf + K1 * (1 - B + B * length / (self.avg_len or 1)))
            idx = term_index(term)
            weights[idx] = weights.get(idx, 0.0) + self.idf(term) * norm
        return models.SparseVector(indices=list(weights), values=list(weights.values()))

    def query_vector(self, tokens: list[str]) -> models.SparseVector:
        unique = list(dict.fromkeys(tokens))
        return models.SparseVector(indices=[term_index(t) for t in unique], values=[1.0] * len(unique))

    def to_json(self) -> str:
        return json.dumps({"n_docs": self.n_docs, "avg_len": self.avg_len, "df": self.df})

    @classmethod
    def from_json(cls, raw: str) -> "Bm25Stats":
        data = json.loads(raw)
        return cls(n_docs=data["n_docs"], avg_len=data["avg_len"], df=data["df"])
