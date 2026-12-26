"""Qdrant access: one collection, two named vector fields, three ways to query it."""

from qdrant_client import QdrantClient, models

from .config import Settings


def make_client(settings: Settings) -> QdrantClient:
    """A server when SEARCH_QDRANT_URL is set, otherwise Qdrant embedded on disk."""
    if settings.qdrant_url:
        return QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key or None)
    return QdrantClient(path=settings.qdrant_path)


class Store:
    def __init__(self, client: QdrantClient, collection: str, dim: int) -> None:
        self.client = client
        self.collection = collection
        self.dim = dim

    def ensure_collection(self, recreate: bool = False) -> None:
        existing = {c.name for c in self.client.get_collections().collections}
        if self.collection in existing and not recreate:
            return
        if self.collection in existing:
            self.client.delete_collection(self.collection)
        self.client.create_collection(
            self.collection,
            vectors_config={"dense": models.VectorParams(size=self.dim, distance=models.Distance.COSINE)},
            sparse_vectors_config={"sparse": models.SparseVectorParams()},
        )

    def upsert(self, ids: list[int], dense: list[list[float]], sparse: list[models.SparseVector],
               payloads: list[dict], batch: int = 128) -> None:
        for start in range(0, len(ids), batch):
            stop = start + batch
            points = [
                models.PointStruct(
                    id=ids[i],
                    vector={"dense": dense[i], "sparse": sparse[i]},
                    payload=payloads[i],
                )
                for i in range(start, min(stop, len(ids)))
            ]
            self.client.upsert(self.collection, points=points)

    def count(self) -> int:
        return self.client.count(self.collection, exact=True).count

    def dense_search(self, vector: list[float], limit: int) -> list[tuple[int, float]]:
        hits = self.client.query_points(self.collection, query=vector, using="dense", limit=limit).points
        return [(int(h.id), float(h.score)) for h in hits]

    def sparse_search(self, vector: models.SparseVector, limit: int) -> list[tuple[int, float]]:
        hits = self.client.query_points(self.collection, query=vector, using="sparse", limit=limit).points
        return [(int(h.id), float(h.score)) for h in hits]

    def hybrid_search(self, vector: list[float], sparse: models.SparseVector, limit: int,
                      prefetch: int = 40) -> list[tuple[int, float]]:
        """Both retrievers run, Qdrant merges the two ranked lists with Reciprocal Rank Fusion.

        RRF ignores the raw scores (which are on incomparable scales) and adds
        1 / (60 + rank) for each list a passage appears in. Simple, no tuning, hard to beat.
        """
        hits = self.client.query_points(
            self.collection,
            prefetch=[
                models.Prefetch(query=vector, using="dense", limit=prefetch),
                models.Prefetch(query=sparse, using="sparse", limit=prefetch),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
        ).points
        return [(int(h.id), float(h.score)) for h in hits]

    def payloads(self, ids: list[int]) -> dict[int, dict]:
        if not ids:
            return {}
        records = self.client.retrieve(self.collection, ids=ids, with_payload=True)
        return {int(r.id): (r.payload or {}) for r in records}
