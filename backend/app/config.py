"""Settings, all overridable from the environment with a SEARCH_ prefix."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SEARCH_", env_file=".env", extra="ignore")

    # Where Qdrant lives. Set SEARCH_QDRANT_URL for a real server (docker-compose does),
    # leave it empty to run Qdrant embedded on disk, which is how tests and local dev run.
    qdrant_url: str = ""
    qdrant_api_key: str = ""
    qdrant_path: str = "data/index/qdrant"
    collection: str = "writing"

    dense_model: str = "BAAI/bge-small-en-v1.5"
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"

    # How many passages each retriever proposes, how many survive fusion,
    # and how many are shown after reranking.
    candidates: int = 40
    fuse_limit: int = 12
    top_k: int = 8

    # Passages are cut to this many characters before the cross-encoder sees them:
    # the answer almost always sits in the opening of a passage, and this is the
    # cheapest latency win in the pipeline.
    rerank_chars: int = 600

    data_dir: str = "data"
    cors_origins: str = "http://localhost:3000"


settings = Settings()
