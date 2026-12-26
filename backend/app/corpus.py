"""Loading the passage corpus.

The corpus is the user's own published writing, chunked once by `scripts/chunk_posts.py`
and stored as data/chunks.json. Each passage keeps the post it came from so results can
link back to the original post.
"""

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    id: str
    doc: str
    title: str
    date: str
    url: str
    text: str


def load_chunks(data_dir: str | Path) -> list[Chunk]:
    raw = json.loads((Path(data_dir) / "chunks.json").read_text())
    return [
        Chunk(
            id=row["id"],
            doc=row["doc"],
            title=row["title"],
            date=row["date"],
            url=row["url"],
            text=row["text"],
        )
        for row in raw["chunks"]
    ]
