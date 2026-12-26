"""The two neural models: one that turns text into a dense vector, one that re-scores results.

Both come from fastembed, which runs ONNX models on CPU through onnxruntime. No torch,
no GPU: the whole thing fits in a container small enough for a free tier.
"""

from fastembed import TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder


class Embedder:
    def __init__(self, dense_model: str, rerank_model: str) -> None:
        self.dense_model = dense_model
        self.rerank_model = rerank_model
        self._dense = TextEmbedding(model_name=dense_model)
        self._rerank = TextCrossEncoder(model_name=rerank_model)

    def embed_documents(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        """Embed passages in batches. Used only when building the index."""
        return [vector.tolist() for vector in self._dense.embed(texts, batch_size=batch_size)]

    def embed_query(self, text: str) -> list[float]:
        """Embed a search query.

        `query_embed` is not the same call as `embed`: BGE models expect an instruction
        prefix on the query side ("Represent this sentence for searching relevant
        passages: ..."). fastembed adds it for models that declare one. Skipping this
        quietly costs a few points of recall.
        """
        return next(iter(self._dense.query_embed(text))).tolist()

    def rerank(self, query: str, passages: list[str]) -> list[float]:
        """Score each passage against the query, higher is better. Raw cross-encoder logits."""
        if not passages:
            return []
        return [float(score) for score in self._rerank.rerank(query, passages)]
