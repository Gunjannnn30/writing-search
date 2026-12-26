"""Fetch my published Substack posts and cut them into passages.

Only public posts: the Substack API returns what anyone can read, no login needed.
Run it from the repo root: python scripts/chunk_posts.py
"""

import json
import re
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

FEED = "https://gunjanjain30.substack.com/api/v1/posts?limit=50"
DATA = Path(__file__).resolve().parents[1] / "backend" / "data"
TARGET_CHARS, MAX_CHARS = 600, 900


class ToText(HTMLParser):
    """Substack gives HTML. This keeps the words and the headings, drops everything else."""

    def __init__(self):
        super().__init__()
        self.out: list[str] = []
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self.skip += 1
        if tag in ("p", "div", "br", "li", "blockquote", "tr"):
            self.out.append("\n")
        if tag in ("h1", "h2", "h3", "h4"):
            self.out.append("\n## ")

    def handle_endtag(self, tag):
        if tag in ("script", "style") and self.skip:
            self.skip -= 1

    def handle_data(self, data):
        if not self.skip:
            self.out.append(data)


def to_text(html: str) -> str:
    parser = ToText()
    parser.feed(html or "")
    text = "".join(parser.out).replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n\s*\n+", "\n\n", text).strip()


def chunks_for(post: dict) -> list[dict]:
    """Pack paragraphs up to TARGET_CHARS, never past MAX_CHARS, never mid-paragraph."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", post["text"]) if p.strip()]
    out, buffer = [], ""

    def flush():
        nonlocal buffer
        if buffer.strip():
            out.append(
                {
                    "id": f"{post['slug']}-{len(out):03d}",
                    "doc": post["slug"],
                    "title": post["title"],
                    "date": post["date"],
                    "url": post["url"],
                    "text": buffer.strip(),
                }
            )
        buffer = ""

    for paragraph in paragraphs:
        pieces = [paragraph]
        if len(paragraph) > MAX_CHARS:
            pieces, current = [], ""
            for sentence in re.split(r"(?<=[.!?])\s+", paragraph):
                if len(current) + len(sentence) + 1 > MAX_CHARS and current:
                    pieces.append(current)
                    current = sentence
                else:
                    current = f"{current} {sentence}".strip()
            if current:
                pieces.append(current)
        for piece in pieces:
            if buffer and (len(buffer) >= TARGET_CHARS or len(buffer) + len(piece) + 2 > MAX_CHARS):
                flush()
            buffer = f"{buffer}\n\n{piece}".strip()
    flush()
    return out


def main() -> None:
    request = urllib.request.Request(FEED, headers={"User-Agent": "writing-search/1.0"})
    posts = json.load(urllib.request.urlopen(request, timeout=30))["posts"]
    records = [
        {
            "slug": post["slug"],
            "title": post["title"],
            "date": (post.get("post_date") or "")[:10],
            "url": post.get("canonical_url"),
            "text": to_text(post.get("body_html")),
        }
        for post in posts
    ]
    records.sort(key=lambda record: record["date"])

    (DATA / "docs").mkdir(parents=True, exist_ok=True)
    chunks: list[dict] = []
    for record in records:
        (DATA / "docs" / f"{record['date']}-{record['slug']}.md").write_text(
            f"---\ntitle: {record['title']}\ndate: {record['date']}\nurl: {record['url']}\n---\n\n{record['text']}\n"
        )
        chunks.extend(chunks_for(record))

    (DATA / "chunks.json").write_text(
        json.dumps(
            {
                "chunks": chunks,
                "docs": [
                    {key: record[key] for key in ("slug", "title", "date", "url")} for record in records
                ],
            },
            indent=1,
        )
    )
    print(f"{len(records)} posts, {len(chunks)} passages")


if __name__ == "__main__":
    main()
