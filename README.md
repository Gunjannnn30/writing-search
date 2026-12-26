# writing-search

A hybrid search engine over my own Substack writing. You ask a question, it returns the passages that answer it, and every card shows the score that passage got at each stage: embeddings, keywords, fusion, rerank.

It exists because "search" is the one AI product every developer claims to have built and few can explain. This one is small enough to read in an afternoon and honest enough to fail in public: the numbers below are measured, not asserted, and the failures are listed at the bottom.

[![CI](https://github.com/Gunjannnn30/writing-search/actions/workflows/ci.yml/badge.svg)](https://github.com/Gunjannnn30/writing-search/actions/workflows/ci.yml)

**Live demo:** [gunjannnn30.github.io/writing-search](https://gunjannnn30.github.io/writing-search/) is the real thing, type anything. The page is a static export on GitHub Pages and the API behind it is a Cloudflare Worker (`writing-search-api.gunjan-workbusiness.workers.dev`) that runs the same pipeline on Workers AI and Vectorize. First request after a quiet spell pays a cold start of a few hundred milliseconds while the Worker loads the corpus; after that every query is served warm.

```
query
  │
  ├─ dense retriever ── bge-small-en-v1.5 embedding → Qdrant cosine
  ├─ sparse retriever ─ BM25 term weights → Qdrant sparse dot product
  │
  ├─ Reciprocal Rank Fusion inside Qdrant → 12 candidates
  ├─ cross-encoder rerank (ms-marco MiniLM) → final order
  └─ answer with all four scores, the ranks from each stage, and a one-line "why"
```

## What is in the box

| Piece | What it does | Version |
|---|---|---|
| FastAPI backend | `GET /search`, `/health`, `/documents`, `/examples`, `/scorecard` | fastapi 0.162.5 |
| Qdrant | Vector store, one collection, two named vectors per passage | qdrant-client 1.20.1 |
| bge-small-en-v1.5 | Turns text into 384-number vectors, runs on CPU through ONNX | fastembed 0.9.1 |
| BM25 | Keyword weights, computed in `sparse.py`, stored as Qdrant sparse vectors | our own, 90 lines |
| ms-marco MiniLM-L-6 | Cross-encoder that re-reads the top candidates and re-orders them | fastembed 0.9.1 |
| Next.js frontend | Search page with per-stage score bars | next 16.5.3, react 19.3.1 |
| pytest / vitest | 29 backend tests, 5 frontend tests | pytest 9.2.0, vitest 5.1.2 |

Nothing here needs a GPU. The whole backend fits in a small container, which is the point: a two-stage retriever plus a small reranker is the boring, cheap, correct way to build search.

## Run it

```bash
docker compose up --build          # qdrant + indexer + api + web
open http://localhost:3000
```

Or without Docker:

```bash
make install                       # pip install -e "backend[dev]" && npm ci
make index                         # builds the Qdrant index (~30 s, mostly model loading)
make api                           # http://localhost:8000
make web                           # http://localhost:3000
make scorecard                     # rewrites results/scorecard.json
make test                          # both suites
```

`make index` writes `backend/data/index/bm25_stats.json` and `manifest.json`, and creates the Qdrant collection. With no `SEARCH_QDRANT_URL` set, Qdrant runs embedded on disk at `backend/data/index/qdrant`, which is why the whole thing works with one process and no services.

## The numbers

27 questions, each labelled by hand with the one to five passages that actually answer it. 270 passages, 6 posts. Run `make scorecard` to reproduce; it rewrites `results/scorecard.json`.

| system | R@1 | R@5 | R@10 | MRR | p95 latency |
|---|---|---|---|---|---|
| embeddings only | 0.81 | 0.96 | 1.00 | 0.873 | 24 ms |
| keywords only (BM25) | 0.74 | 1.00 | 1.00 | 0.844 | 21 ms |
| hybrid (RRF, no rerank) | 0.81 | 1.00 | 1.00 | 0.892 | 21 ms |
| **hybrid + rerank** | **0.93** | **1.00** | **1.00** | **0.954** | **378 ms** |

What the numbers actually say:

- **Recall@10 is useless here.** With 270 passages, every system puts the right passage in the top ten. Only R@1 and MRR separate them, which is why they are in the table.
- **Each stage earns its place.** Keywords beat embeddings on exact names and rare words; embeddings beat keywords on paraphrases; fusion beats both; the reranker adds the last 12 points of R@1 at 18× the latency.
- **The reranker is the expensive part and it is not free.** 378 ms p95 on CPU, against 21 ms for fusion alone. That is the whole latency budget of the app in one line.

### The same measurement on Cloudflare

The deployed stack is not the same model set as the local one, so it gets its own row rather than borrowing the numbers above. Same 27 questions, same labels, same rule: a hit is a labelled passage in the top ten. Reproduce with `python scripts/eval_worker.py`, which writes `results/scorecard-worker.json`.

| system (Cloudflare) | R@1 | R@5 | R@10 | MRR | p95 latency |
|---|---|---|---|---|---|
| embeddings only, `@cf/baai/bge-small-en-v1.5` | 0.81 | 1.00 | 1.00 | 0.878 | 369 ms |
| keywords only, BM25 in the Worker | 0.67 | 1.00 | 1.00 | 0.788 | 54 ms |
| hybrid (RRF, no rerank) | 0.85 | 1.00 | 1.00 | 0.910 | 267 ms |
| hybrid + rerank, `@cf/baai/bge-reranker-base` | 0.85 | 1.00 | 1.00 | 0.910 | 637 ms |

Two of those numbers got worse when the stack moved, and the README should say so:

- **Keyword search lost 7 points of R@1** (0.74 to 0.67). The BM25 here is the same 90 lines of code, so the difference is the corpus it is scored against: on Cloudflare the passages come from `chunks.json` fetched at the edge, and the term statistics are rebuilt per isolate rather than read from the committed `bm25_stats.json`. Same ranking function, slightly different collection statistics, different answer at rank one.
- **The reranker bought nothing at all** (0.85 with it, 0.85 without), where the local cross-encoder bought 12 points. `bge-reranker-base` is a different checkpoint from `ms-marco-MiniLM-L-6-v2` and it disagrees with the fusion order on this corpus instead of improving it. It is still wired in because the point of the deployment is to run the real pipeline end to end, but the honest reading is that on this corpus, with this reranker, the extra 370 ms is not earning its keep. Swapping the checkpoint is the obvious next experiment, not a claim I can make today.

Tuning log, all measured on the same 27 questions:

| change | R@1 | MRR | median latency |
|---|---|---|---|
| 20 candidates, 900 chars into the reranker | 0.89 | 0.938 | 864 ms |
| 12 candidates, 900 chars | 0.89 | 0.938 | 505 ms |
| **12 candidates, 600 chars** | **0.93** | **0.954** | **356 ms** |
| 20 candidates, 600 chars | 0.93 | 0.954 | 613 ms |
| jina-reranker-v1-tiny instead of ms-marco | 0.81 | 0.876 | 780 ms |

Two surprises worth remembering. Cutting passages to 600 characters before reranking *improved* accuracy, because a cross-encoder's score gets diluted by a long passage where only the first paragraph answers the question. And the "tiny, faster" reranker was neither faster nor better on this corpus, which is why the model choice is measured instead of assumed.

## How the code is laid out

Every file is short on purpose. Read them in this order.

### `backend/app/text.py`
Tokenising, stopwords, snippets, matched terms. One function decides what "the same word" means everywhere else: lowercase, split on anything that is not a letter or digit, drop about 100 stopwords.

**Why this way:** one tokeniser shared by the index and the query is what makes BM25 and the highlighting agree. Two tokenisers is the classic bug where search finds nothing but the highlights work.
**Cost:** no stemming. "recommend" and "recommendations" are different tokens, so keyword search misses morphological matches and leans on embeddings to cover it.
**Fails when:** the query uses a synonym with a different root ("kids" vs "children"). Nothing in this file can fix that.

### `backend/app/corpus.py`
Loads `data/chunks.json` into `Chunk` objects. A passage keeps the post it came from, so a result can link back to the original.

### `backend/app/sparse.py`
BM25 as Qdrant sparse vectors. Qdrant scores a sparse query as a dot product, so the whole formula lives in the document vector: `idf × saturated term frequency`, with `k1 = 1.5` and `b = 0.75`. The query vector is just the query's unique terms, each weighted 1.0.

**Why this way:** a learned sparse model like SPLADE would add another ~100 MB model for a couple of points of recall on 270 passages. BM25 is the baseline you can defend in an interview, and every number it uses is visible.
**Cost:** term ids are CRC32 hashes, so two different words can collide and add noise to a score. On a 30k-word vocabulary that is rare and cheap; on a large corpus you would keep a real term dictionary.
**Fails when:** the passage repeats a rare word many times and outranks a passage that is actually about the topic. Saturation (`k1`) limits this but does not remove it.

### `backend/app/embed.py`
The two neural models, both ONNX on CPU. `embed_documents` for indexing, `embed_query` for queries, `rerank` for the cross-encoder.

**Why this way:** `query_embed` is not the same call as `embed`. BGE models expect an instruction prefix on the query side, and fastembed adds it for models that declare one. Using `embed` for queries silently costs recall.
**Cost:** model loading is ~2 s at process start, so the API loads them once in a lifespan hook rather than per request.
**Fails when:** the text is not English, or is mostly code, or is longer than the model's 512-token window (the tail is truncated).

### `backend/app/store.py`
All Qdrant access: create the collection with one dense and one sparse vector field, upsert in batches, and the three query shapes (dense, sparse, hybrid with RRF).

**Why this way:** RRF is done inside Qdrant, in one request, with no score normalisation to tune. RRF adds `1 / (60 + rank)` for each list a passage appears in, so it cannot be fooled by the two retrievers' incompatible score scales.
**Cost:** RRF throws away the score gaps. A passage at rank 1 by a mile and one that barely made rank 1 get the same credit. Weighted fusion would keep that information and needs tuning to do it.
**Fails when:** one retriever is much better than the other on your corpus. RRF gives them equal votes.

### `backend/app/search.py`
The pipeline itself, and the only file that knows the order of stages. Returns `Hit` objects carrying the score and rank from every stage plus a sentence explaining why the passage won.

**Why this way:** both retrievers always run, even when you ask for one mode. Three extra milliseconds buy the per-stage scores the UI needs to explain itself, and it makes the mode switch a presentation choice rather than a second code path.
**Cost:** a latency-tuned service would query only the mode it serves and skip the explainability queries.
**Fails when:** the reranker's preference disagrees with the reader's. Two of the 27 questions still rank the right passage second, and both are cases where a neighbouring passage repeats the query's words more often.

### `backend/app/index.py`
Builds everything: tokenise, BM25 statistics, dense vectors, upsert, write the manifest.

**Why this way:** one command, idempotent, and the manifest records the model names, the dimension, the corpus hash and the build time, so a stale index is visible instead of silent.
**Cost:** a full rebuild for a one-post change. At 270 passages that is 30 seconds; at a million you would want incremental upserts and a real ingestion queue.

### `backend/app/api.py`
Five read endpoints and CORS. The API is deliberately thin: all the logic is in `search.py`, so the HTTP layer can be tested with a stub service and the pipeline can be tested without HTTP.

**Fails when:** someone sends 50 queries a second. There is no rate limit, no cache and no auth. It is a demo, and the README should not pretend otherwise.

### `backend/app/scorecard.py`
Measures instead of trusting: runs all four systems over the labelled questions, records the rank of the first correct passage, and writes recall@1/5/10, MRR, misses and latency to `results/scorecard.json`.

**Why this way:** one warm-up query before timing, because otherwise the first measured query pays for model loading and the p95 is a lie.
**Cost:** 27 questions is a small benchmark. A single mislabelled question moves MRR by 0.02.
**Fails when:** the labels are wrong. They are mine, checked by reading each passage, and there is no second labeller to disagree with me.

### `backend/app/snapshot.py`
Calls the real pipeline for the eight example questions in all four modes and writes `frontend/public/snapshot.json`. The static demo build replays those responses, so the published page shows real numbers with no server behind it.

### `frontend/`
Next.js App Router, TypeScript, Tailwind v4. `app/page.tsx` holds the page state; `components/ResultCard.tsx` renders one result with its score bars; `components/ScoreBars.tsx` draws each stage relative to the best result for that stage, because a cosine of 0.6 is strong and an RRF of 0.6 is impossible. `lib/api.ts` is the only file that knows the backend exists, and it also implements the snapshot replay.

**Fails when:** the backend is down. The page shows the error, and in snapshot mode the search box is disabled rather than pretending to search.

### `backend/tests/` and `frontend/__tests__/`
29 backend tests and 5 frontend tests. The backend tests never download a model: `FakeEmbedder` produces deterministic bag-of-words vectors and a term-overlap reranker, so the suite runs in under a second and asserts on our code rather than on a model's weights. The frontend tests render a real result card and check the scores, the stage badges, the highlight and the link.

## The corpus

Six published posts from [gunjanjain30.substack.com](https://gunjanjain30.substack.com), fetched from the public Substack API (no login), converted to text, and cut into 270 passages of roughly 600–900 characters at paragraph boundaries. One post is a 25,000-word guide, which is why one source dominates the corpus (230 of the 270 passages).

`scripts/chunk_posts.py` re-fetches and re-chunks. The committed `backend/data/chunks.json` is the canonical snapshot: passage ids are positional, so re-chunking shifts them and invalidates the labels in `questions.json`. That is a real lesson about evaluation data — the corpus and the labels are one artifact, and you version them together.

## Where this fails

Read this part before you trust anything above.

1. **The corpus is small and one post dominates.** 27 questions over 270 passages is a smoke test, not a benchmark. Recall@10 is saturated and tells you nothing.
2. **The labels are mine.** I wrote the questions and chose the passages that answer them. No second labeller, no inter-annotator agreement.
3. **Chunk boundaries cut answers in half.** A paragraph-boundary chunker is simple and it splits some explanations across two passages.
4. **No stemming, no synonyms, no query expansion.** A query using different words than the post relies entirely on the embedding stage.
5. **The reranker costs 18× the fusion stage** locally and it is the difference between 0.81 and 0.93 R@1. On the Cloudflare deployment the same stage costs about 2.4× the fusion latency and adds nothing measurable, which is why the deployed numbers are published separately above instead of being folded into the local table.
6. **BM25 term ids are CRC32 hashes.** Collisions add a little noise; a real dictionary would remove it.
7. **No incremental indexing.** One new post means a full rebuild.
8. **No auth, rate limiting or caching.** Fine for a demo, not for a public service.
9. **Qdrant embedded mode is a development convenience.** It holds a lock on the directory, so one process at a time. The compose file runs a real Qdrant server.
10. **The published demo is a snapshot.** It replays recorded responses for eight questions; free-text search needs the backend running.
11. **English only, 512-token model window.** Long passages are truncated for embedding and for reranking.

## What this would cost in production

Two small CPU services and a managed vector database. The expensive parts are not compute, they are the things a real product needs and this does not have: ingestion for new posts, a way to evaluate changes without shipping them, and someone to look at the queries that return nothing.

## FAQ

**Why hybrid instead of just embeddings?** Because half of a personal corpus is names, numbers and exact phrases. Embeddings blur those; BM25 does not. The scorecard shows the gap: keywords win outright on some questions, embeddings win on others.

**Why RRF instead of weighted score fusion?** It has no weights to tune, and it cannot be dominated by whichever retriever happens to produce larger numbers. The cost is that it ignores score gaps.

**Why a cross-encoder reranker and not a bigger embedding model?** A reranker reads the query and the passage together, which is a different and much more accurate question than comparing two vectors. It is also the only stage you can add without re-embedding the corpus.

**Why Qdrant?** It stores dense and sparse vectors in one collection and fuses them server-side, so hybrid search is one request instead of three plus your own merge code.

**Why does the same query give slightly different scores on different machines?** ONNX runtime and CPU instruction sets differ. Rankings have been stable in my runs; the raw numbers are not bit-identical.

**Why is `query_embed` used for queries and `embed` for documents?** BGE models are trained with an instruction prefix on the query side. fastembed adds it for models that declare one, so the two calls are not interchangeable.

## Skills this repo demonstrates

Python, FastAPI, TypeScript, Next.js, React, Docker, GitHub Actions, information retrieval, BM25, embeddings, vector search, Qdrant, reciprocal rank fusion, cross-encoder reranking, evaluation (recall@k, MRR), latency measurement, pytest, vitest, writing documentation.

## Credits

Corpus and code: Gunjan Jain. Models: `BAAI/bge-small-en-v1.5` and `Xenova/ms-marco-MiniLM-L-6-v2`, run locally through fastembed and onnxruntime.
