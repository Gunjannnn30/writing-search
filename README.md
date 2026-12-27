# writing-search

A hybrid search engine over my own Substack writing. You ask a question, it returns the passages that answer it, and every card shows the score that passage got at each stage: embeddings, keywords, fusion, rerank.

[![CI](https://github.com/Gunjannnn30/writing-search/actions/workflows/ci.yml/badge.svg)](https://github.com/Gunjannnn30/writing-search/actions/workflows/ci.yml)

**Live demo:** [gunjannnn30.github.io/writing-search](https://gunjannnn30.github.io/writing-search/) is the real thing, type anything. The page is a static export on GitHub Pages and the API behind it is a Cloudflare Worker that runs the whole pipeline on Workers AI and Vectorize. The first request after a quiet spell pays a cold start of a few hundred milliseconds while the Worker loads the corpus; after that every query is served warm.

Everything below is measured on this corpus, not copied from a blog post. Where the deployed stack is worse than the local one, both numbers are printed.

## What the demo is

I write on Substack about AI. Six posts, about 270 paragraphs in total. This is a search box over those paragraphs.

You type a question in your own words. It searches twice, once for meaning and once for the exact words, merges the two lists, and lets a slower model put the best passage first. What you get back is the passage itself, never a written answer, so you can read the source and judge it.

Three screens:

- **Ask.** The search box, four ways to search (best match, balanced, meaning only, exact words only), and the list of the six posts with their dates and how many paragraphs each one contributes. Nothing is hidden behind a query.
- **The answer.** One card per passage: the post title as a link, the date, the passage with the words it matched highlighted, one plain sentence about why it came first, and a button to read the full post on Substack. The raw scores at every stage sit behind a "See the scores" toggle.
- **When it has nothing.** If no passage is close enough, the page says it has not written about that rather than handing over its least bad guess, and offers three real questions to try instead. I would rather show you an honest blank than a confident wrong passage.

![The home screen: one search box, four ways to search, and the six posts being searched with their dates and paragraph counts](assets/screenshots/home.webp)

![An answer card: the post title, the date, the passage with the matched words highlighted, why it came first, and a link to read the full post](assets/screenshots/answer-card.webp)

![The empty state: it says it has not written about that, explains what the posts do cover, and offers three questions to try](assets/screenshots/empty-state.webp)

## Why I made this


Every second résumé says "built a RAG pipeline". Almost none of them can answer the next question: why did that passage win, and what would you change if it lost?

I wanted a project where search is not a black box. Six essays of mine, about 270 passages, one small embedding model, one keyword scorer I wrote myself, one fusion step I can explain on a whiteboard, and one reranker. Small enough that I can hold the whole thing in my head, honest enough that I publish the evaluation that makes it look bad.

It also exists because I write. The posts are about things like why 90 percent of AI models fail in production, how Spotify and Netflix decide what you see next, and whether AI can find twenty year old security bugs. If someone reads one and wants to know what else I have said about data leakage, the answer should be one query away instead of a scroll through an archive.

What I wanted to prove to myself, in order:

1. I can build retrieval that cites its source, not a chatbot that sounds confident.
2. I can measure it, including the parts where a fancy stage adds nothing.
3. I can run the same pipeline in two places, a laptop and the edge, and say exactly what each one costs.

## What it does, in one query

You type "why does my model look great in development and fail in production". Here is everything that happens between the keystroke and the first card.

1. **Two retrievers run at once.** One turns the question into 384 numbers (an embedding) and asks the vector index for the closest passages by meaning. The other scores every passage by the exact words in the question, using BM25, which is the standard keyword scoring formula.
2. **Their two ranked lists are merged** by reciprocal rank fusion, which rewards a passage for being near the top of either list rather than adding up two scores that are not on the same scale.
3. **The best twelve candidates go to a reranker**, a cross-encoder that reads the question and each passage together and gives a single relevance score.
4. **The top eight are returned**, each with the score it got at every stage, the rank it held in each list, the words it matched, and one sentence saying why it won.

The point of showing all four numbers is that you can watch the retrievers disagree. A passage can be 40th by keywords and 3rd by meaning, and the fusion decides which of those opinions to trust.

## The words I use, defined

I have had to explain these in interviews, so they live here rather than in my head.

- **Passage (or chunk).** A piece of a post, roughly a paragraph or two, cut so it can be scored and shown on its own. The whole corpus is 270 of them. Cutting matters: too long and a single paragraph of answer gets diluted, too short and the answer is split in half.
- **Token.** A word or word-piece after splitting text up. `text.py` lowercases, splits on anything that is not a letter or digit, and drops about 100 common words ("the", "and") that carry no signal.
- **Embedding.** A list of numbers that stands for the meaning of a piece of text. The model outputs 384 numbers for each passage, so each passage is a point in 384 dimensional space. Texts that mean similar things land near each other even when they share no words.
- **Dense vector.** Another name for that embedding. Dense because every one of the 384 slots has a number in it.
- **Sparse vector.** A list where almost every slot is zero, and only the words that actually appear in the passage are non-zero. Here the slots are words and the values are BM25 weights. Sparse because 270 passages use maybe a few thousand distinct words out of all the words in English.
- **Cosine similarity.** How close two vectors point in the same direction, from 1 (identical direction) to 0 (unrelated). It ignores length, so a long passage is not automatically "closer" than a short one.
- **BM25.** Best Matching 25, the keyword scoring formula that search engines used before neural anything. It scores a passage for a query using three ideas: a word that appears often in a passage matters (term frequency), a word that appears in many passages matters less (inverse document frequency), and a long passage should not win just for being long (length normalisation).
- **Hybrid search.** Using a keyword retriever and a meaning retriever together, because each one fails where the other works. Keywords nail exact names and rare terms. Embeddings handle paraphrase.
- **Fusion.** Combining two ranked lists into one. This project uses reciprocal rank fusion.
- **Reciprocal rank fusion (RRF).** Score each item as 1 / (60 + its rank in that list), add the scores from both lists, sort. Only ranks are used, never the raw scores, because a cosine of 0.64 and a BM25 score of 7.5 are not comparable numbers. Averaging them would let whichever scale is bigger decide the answer.
- **Cross-encoder (reranker).** A model that reads the question and one passage together, in the same pass, and outputs a relevance score. It sees the interaction between the words, which is why it is more accurate than either retriever. It is also why it is slow: it has to run once per candidate, not once per query.
- **Bi-encoder.** The embedding model. It reads the question and the passage separately and compares the resulting vectors. Fast, because passages can be embedded once ahead of time.
- **Top-k.** How many results you keep. The retriever proposes 40 candidates, fusion keeps 12, the reranker orders them, the page shows 8.
- **R@1 (recall at one).** The share of questions where the first result is a passage a human labelled as answering it. Strict, and the honest headline number.
- **MRR (mean reciprocal rank).** Average of 1 / rank of the first correct result. Rewards being second instead of tenth, not just being somewhere in the list.
- **p95 latency.** The time under which 95 percent of queries finish. More useful than an average, because an average hides the slow tail.
- **Vector search.** Finding the nearest embeddings to a query's embedding instead of matching words. It answers "what else means this" and fails on exact names, error codes and rare terms, which is why it runs next to BM25 rather than instead of it.
- **Retrieval.** The whole first half of the job: given a question, fetch the handful of passages worth reading. It is separate from ranking, which orders those passages, and from generation, which this project does not do. The page shows you the passage, never a written answer.
- **Cold start.** The wait when code has to be loaded before it can serve the first request. A serverless function that has been idle pays it once; a container that has been up does not. The Worker here has no cold container to boot, so the cost is a one-time model load on the first query after a quiet spell.
- **Cloudflare Worker.** A piece of code Cloudflare runs at its edge on every request, with no machine of mine behind it. `worker/src/index.js` is the whole API: it holds the BM25 index in memory, calls the embedding model, queries Vectorize, fuses, reranks and returns JSON.
- **Cloudflare Pages.** Static file hosting. The exported front end in `docs/` is plain files, so Pages serves them as they are, with no server rendering and nothing to keep running.
- **Vector index (Vectorize).** A database that stores embeddings and answers "which vectors are closest to this one" quickly. Brute force would compare against every passage; the index avoids most of that work.
- **Upsert.** Insert if new, update if the same id already exists.
- **Edge Worker.** Code that runs in a data centre near the person asking, not in one region. No server to keep alive, no cold container, but a strict CPU budget per request.
- **ONNX.** A portable format for neural network weights, so the same model runs outside PyTorch. The local backend runs the models through ONNX on the CPU.

## The stack, piece by piece, and what each choice costs

There are two working backends for the same pipeline. That is deliberate: the local one is the reference implementation I can debug, the deployed one is what a stranger actually touches.

### 1. The corpus

Six posts, exported as markdown into `backend/data/docs/`, then cut into passages by `scripts/chunk_posts.py` and committed as `backend/data/chunks.json`. Passage ids are positional (`post-slug-007`), which is convenient and has one real cost: re-chunking shifts ids and invalidates the hand-written labels in `questions.json`. That is why the corpus and the labels are versioned together and why re-chunking is a deliberate act, not a side effect.

### 2. Text handling, `backend/app/text.py`

Lowercasing, tokenising, stopword removal, snippets, matched terms. About 90 lines, no dependencies. Every other file agrees with this one about what "the same word" means. Cost: none, and it is the file that decides what counts as a match everywhere else.

### 3. BM25, `backend/app/sparse.py`

The keyword scorer, written out rather than imported so the formula is visible. Two constants: `k1` controls how quickly repeated words stop helping, `b` controls how hard long passages are penalised. Standard values, 1.5 and 0.75, and the tuning log below shows I did not just trust them.

The weights are stored as a **sparse vector** next to each passage inside Qdrant or Vectorize, so the keyword score is computed by the same database that holds the dense vectors. Cost: BM25 is essentially free (tens of milliseconds for the whole corpus) and it is the strongest single signal for exact names and rare words. It also cannot handle a paraphrase, which is the whole reason the embedding exists.

### 4. Embeddings, `backend/app/embed.py` and Workers AI

Local: `BAAI/bge-small-en-v1.5`, run through ONNX on the CPU, 384 dimensions, about 130 MB of weights downloaded once. Deployed: the same model family through Workers AI as `@cf/baai/bge-small-en-v1.5`, no download and no weights in the repo.

Cost of this choice, honestly: 384 dimensions is small. A 1024 or 1536 dimension model would separate subtle paraphrases better and would triple the storage and the query cost. On 270 passages, small is right. On 270 thousand it would not be.

### 5. The vector store

Local: Qdrant, one collection, two named vectors per passage (dense and sparse), running either embedded on disk or in Docker. Deployed: Cloudflare Vectorize, one index, 384 dimensions, cosine metric, 270 vectors.

Cost: Vectorize does not give me the sparse vector slot, so the deployed keyword pass runs in the Worker over the committed chunks instead of inside the database. Same formula, slightly different term statistics, and the evaluation below shows that difference is worth 7 points of R@1. That is the most interesting thing in this repo and it is not a rounding error.

### 6. Fusion, `backend/app/search.py`

Reciprocal rank fusion with `k = 60`, the constant from the original paper. Cost: one pass over two lists of 40, effectively free. It is also the stage people skip, and skipping it is why so many "hybrid" systems are just embeddings with a keyword fallback.

### 7. The reranker

Local: `Xenova/ms-marco-MiniLM-L-6-v2`, a small cross-encoder through ONNX. Deployed: `@cf/baai/bge-reranker-base` through Workers AI.

Cost, measured: the local reranker adds 12 points of R@1 and costs about 356 ms at the 95th percentile against 21 ms for fusion alone. That is 18 times the latency for the last 12 points, which is a good trade on a résumé and a questionable one in a product. The deployed reranker adds nothing at all on this corpus, and the numbers section says so instead of hiding it.

Passages are cut to 600 characters before the reranker sees them. That started as a latency trick and turned out to improve accuracy, because a cross-encoder's score gets diluted by a long passage where only the first paragraph answers the question.

### 8. The API

Local: FastAPI, four read endpoints (`/health`, `/search`, `/documents`, `/examples`, `/scorecard`), thin by design so every decision lives in `search.py` and can be tested without HTTP.

Deployed: a Cloudflare Worker, `worker/src/index.js`, about 250 lines of plain JavaScript. It serves the API and, because the front end is a static export, the same Worker could serve the page too. Cost: a Worker has a strict CPU budget per request and no local disk, so anything that needs state has to live in Vectorize or be recomputed. The corpus is fetched once per isolate and cached, which is what the cold start is.

### 9. The front end

Next.js App Router, TypeScript, Tailwind. Two build modes: a normal server build for local development, and a static export that talks to a real API (`NEXT_PUBLIC_EXPORT=1`). There is a third mode used earlier, `NEXT_PUBLIC_SNAPSHOT=1`, which replays recorded responses so the page works with no server at all.

Cost: a static export means no server side rendering per request, so the page shows the model names and the post count from `/health` after it loads rather than in the HTML. That is a fair trade for a demo that never goes down.

### 10. Deployment

GitHub Pages serves the static export from `docs/`. Cloudflare serves the API from a Worker at `writing-search-api.gunjan-workbusiness.workers.dev`, with Workers AI for both models and Vectorize for the index. Everything sits inside free tiers: no card on file anywhere, which is also why there is no managed vector cluster.

## The numbers

27 questions, each labelled by hand with the one to five passages that actually answer it. 270 passages, 6 posts. Run `make scorecard` to reproduce locally; it rewrites `results/scorecard.json`.

| system | R@1 | R@5 | R@10 | MRR | p95 latency |
|---|---|---|---|---|---|
| embeddings only | 0.81 | 0.96 | 1.00 | 0.873 | 24 ms |
| keywords only (BM25) | 0.74 | 1.00 | 1.00 | 0.844 | 21 ms |
| hybrid (RRF, no rerank) | 0.81 | 1.00 | 1.00 | 0.892 | 21 ms |
| **hybrid + rerank** | **0.93** | **1.00** | **1.00** | **0.954** | **378 ms** |

What the numbers actually say:

- **Recall@10 is useless here.** With 270 passages, every system puts the right passage in the top ten. Only R@1 and MRR separate them, which is why they are in the table.
- **Each stage earns its place locally.** Keywords beat embeddings on exact names and rare words, embeddings beat keywords on paraphrases, fusion beats both, and the reranker adds the last 12 points of R@1.
- **The reranker is the expensive part.** 378 ms p95 on CPU against 21 ms for fusion alone. That is the whole latency budget of the app in one line.

### The same measurement on Cloudflare

The deployed stack is not the same model set as the local one, so it gets its own table rather than borrowing the numbers above. Same 27 questions, same labels, same rule: a hit is a labelled passage in the top ten. Reproduce with `python scripts/eval_worker.py`, which writes `results/scorecard-worker.json`.

| system (Cloudflare) | R@1 | R@5 | R@10 | MRR | p95 latency |
|---|---|---|---|---|---|
| embeddings only, `@cf/baai/bge-small-en-v1.5` | 0.81 | 1.00 | 1.00 | 0.878 | 369 ms |
| keywords only, BM25 in the Worker | 0.67 | 1.00 | 1.00 | 0.788 | 54 ms |
| hybrid (RRF, no rerank) | 0.85 | 1.00 | 1.00 | 0.910 | 267 ms |
| hybrid + rerank, `@cf/baai/bge-reranker-base` | 0.85 | 1.00 | 1.00 | 0.910 | 637 ms |

Two of those numbers got worse when the stack moved, and the README should say so:

- **Keyword search lost 7 points of R@1** (0.74 to 0.67). The BM25 code is the same 90 lines. What changed is where the statistics come from: on Cloudflare the passages arrive from `chunks.json` fetched at the edge and the term statistics are rebuilt per isolate, instead of being read from the committed `bm25_stats.json`. Same ranking function, slightly different collection statistics, a different answer at rank one.
- **The reranker bought nothing** (0.85 with it, 0.85 without), where the local cross-encoder bought 12 points. `bge-reranker-base` is a different checkpoint from `ms-marco-MiniLM-L-6-v2` and on this corpus it disagrees with the fusion order instead of improving it. It stays wired in because the point of the deployment is to run the real pipeline end to end, but the extra 370 ms is not earning its keep here. Swapping the checkpoint is the obvious next experiment, not a claim I can make today.

Tuning log, all measured on the same 27 questions:

| change | R@1 | MRR | median latency |
|---|---|---|---|
| 20 candidates, 900 chars into the reranker | 0.89 | 0.938 | 864 ms |
| 12 candidates, 900 chars | 0.89 | 0.938 | 505 ms |
| **12 candidates, 600 chars** | **0.93** | **0.954** | **356 ms** |
| 20 candidates, 600 chars | 0.93 | 0.954 | 613 ms |
| jina-reranker-v1-tiny instead of ms-marco | 0.81 | 0.876 | 780 ms |

Two surprises worth remembering. Cutting passages to 600 characters before reranking improved accuracy, because a cross-encoder's score gets diluted by a long passage where only the first paragraph answers the question. And the "tiny, faster" reranker was neither faster nor better on this corpus, which is why model choice here is measured instead of assumed.

## Where it fails, and why

These are the failures I know about. A search engine that does not list its failure modes is hiding them.

1. **Out of domain questions return confident nonsense.** Ask about a topic I have never written about and you still get eight passages, because a vector index always returns the nearest neighbours. There is no "no answer" threshold, which is a real gap. A distance cutoff would help and would also silently drop legitimate answers, so it needs measuring, not guessing.
2. **BM25 statistics are rebuilt per isolate on Cloudflare.** Fast, but it means two isolates could disagree at the margin, and it costs the 7 points described above.
3. **Passage ids are positional.** Re-chunking invalidates the labels. The honest fix is content hashes as ids, which would also make the labels stable across re-chunking.
4. **The corpus is fetched from a public URL at the edge.** Fine for a demo, wrong for a private corpus, where it would need to be bundled or fetched from a private store with a token.
5. **No auth, rate limit or cache.** Anyone can hammer the Worker until the free daily allowance runs out, which is 10,000 Neurons and about 100,000 requests a day. Fine for a portfolio, not for a product.
6. **One language, one author, 270 passages.** Every number here is measured on my own writing. It says nothing about a corpus a thousand times bigger, where chunking and index tuning would matter far more than the reranker.
7. **The reranker can be worse than no reranker**, as the Cloudflare table shows. Cross-encoders are not a free upgrade, they are a bet on a checkpoint matching your corpus.
8. **Cold start.** The first query after a quiet spell waits for the Worker to load and tokenise the corpus. It is a few hundred milliseconds, and it is real.

## Frequently asked questions

**Why not just use embeddings and skip the keywords?**
Because embeddings are bad at exact things. If you search for a name, an error code or a rare term, the embedding may prefer a passage that is topically close but does not contain it. BM25 catches that. The two disagree in useful ways, which is the point of the fusion.

**Why is the keyword score a vector at all?**
So the keyword signal lives next to the passage in the same database and travels with it. In Qdrant it is a sparse vector with word ids as dimensions. On Cloudflare Vectorize there is no sparse slot, so the same weights are computed in the Worker instead. Same maths, different address.

**Why reciprocal rank fusion and not just average the two scores?**
A cosine similarity and a BM25 score live on different scales and mean different things. Averaging them lets whichever happens to have bigger numbers decide the result. RRF throws the raw scores away and keeps only the order, which is the part both retrievers actually agree on.

**What does the reranker see that the retrievers do not?**
Both texts at once. A bi-encoder turns the question and the passage into two vectors independently, so it can never notice that a specific phrase in the question is answered by a specific phrase in the passage. A cross-encoder reads them together and scores that interaction, which is why it is more accurate and why it must run once per candidate.

**Why only 12 candidates into the reranker?**
Because the cost is linear in candidates and the gain is not. The tuning log shows 20 candidates costing 613 ms for the same accuracy as 12 candidates at 356 ms. Twelve is where the curve flattens on this corpus.

**How do you know the numbers are real?**
Every question is labelled by hand with the passage ids that answer it, and the labels are committed. `make scorecard` reruns the whole thing and rewrites the JSON. The deployed stack has its own script, `scripts/eval_worker.py`, and its own committed result file. If I changed a model or a parameter, the diff shows in both.

**Why is the Cloudflare keyword score worse?**
Different term statistics. The local backend reads committed BM25 statistics built over the exact corpus file. The Worker rebuilds them from the chunks it fetched, per isolate. The formula is identical, the collection statistics are not, and rank one is where that shows.

**Why does the deployed reranker add nothing?**
Different checkpoint. `bge-reranker-base` is trained differently from `ms-marco-MiniLM-L-6-v2` and on 270 passages of technical writing it is not better. Rather than quietly drop the stage, the deployed numbers are published as measured, and the next experiment is written down.

**Why two backends instead of one?**
Because they answer different questions. The FastAPI plus Qdrant version is the reference I can step through with a debugger, and it is where the tuning happened. The Worker version is what someone can actually use without me running anything. Keeping both also makes the cost of each platform visible, which is the most interesting result in the repo.

**What does it cost to run?**
Nothing, and that shaped the design. Workers AI gives 10,000 Neurons a day free, Vectorize gives 30 million queried vector dimensions a month free on the Workers plan, GitHub Pages is free for a public repo. The trade is no managed vector cluster, which is why the sparse vector lives in the Worker instead of the database.

**Why no answer, only passages?**
Because an answer is a claim and a passage is evidence. The interesting part of search is knowing why a passage won, and a generated answer hides exactly that. If I add generation later it will sit on top of these scores, not replace them.

**Can I run it myself?**
Yes. `docker compose up` starts Qdrant and the backend, `make index` builds the index, `make scorecard` reproduces the numbers, and the front end runs with `npm run dev` pointed at `NEXT_PUBLIC_API_URL=http://localhost:8000`. Nothing needs an API key.

**Why does the page show the model names and post count after load?**
Because it is a static export. There is no server rendering per request, so `/health` fills those in on mount. It keeps the page working even if the API is asleep.

**What would you change with ten times the corpus?**
Chunking first, then the embedding model, then the index tuning. The reranker would move to the bottom of the list, because the numbers here already show it is the least reliable stage per millisecond spent.

## How the code is laid out

Every file is short on purpose. Read them in this order.

### `backend/app/text.py`
Tokenising, stopwords, snippets, matched terms. One function decides what "the same word" means everywhere else.

### `backend/app/corpus.py`
Loads `chunks.json`, validates ids, gives every passage its doc, title, date and url.

### `backend/app/sparse.py`
BM25. Builds term statistics once, then scores a query against every passage. Also produces the sparse vector stored with each passage.

### `backend/app/embed.py`
Wraps the embedding model and the reranker so the rest of the code never touches ONNX directly. Tests swap in a `FakeEmbedder` that returns deterministic bag-of-words vectors, so the suite runs in under a second without downloading a model.

### `backend/app/store.py`
The Qdrant surface: create the collection with two named vectors, upsert, count, query dense and sparse.

### `backend/app/index.py`
The only slow step. Chunks, tokenises, embeds, builds the collection from scratch. Idempotent by design.

### `backend/app/search.py`
The pipeline: two retrievers, fusion, rerank, and the `why` sentence for each hit. This is the file to read if you read one.

### `backend/app/api.py`
FastAPI surface. Thin, so every decision stays in `search.py` and can be tested without HTTP.

### `backend/app/scorecard.py`
Runs all 27 questions through all four systems, writes `results/scorecard.json`, prints the table.

### `backend/app/snapshot.py`
Calls the real pipeline for the eight example questions in all four modes and writes `frontend/public/snapshot.json`, which is what the offline snapshot build replays.

### `worker/src/index.js`
The Cloudflare port. Same pipeline in plain JavaScript: Workers AI for embeddings and rerank, Vectorize for the dense index, BM25 in the Worker, RRF between them. Serves `/health`, `/search`, `/examples`, `/scorecard` and a one-time `/seed` that embeds the corpus into Vectorize.

### `frontend/`
Next.js App Router, TypeScript, Tailwind. `app/page.tsx` holds the page state, `components/ResultCard.tsx` renders one result with its score bars, `components/ScoreBars.tsx` draws each stage relative to the best result for that stage, because a cosine of 0.6 is strong and an RRF of 0.06 is normal. `lib/api.ts` is the only file that knows a backend exists, and it also implements the snapshot replay.

## Tests

29 backend tests and 5 frontend tests. The backend tests never download a model: `FakeEmbedder` produces deterministic bag-of-words vectors and a term-overlap reranker, so the suite asserts on our code rather than on a model's weights. The frontend tests render a real result card and check the scores, the stage badges, the highlight and the link.

## Reproducing

```bash
# local pipeline
cd backend && pip install -e ".[dev]"
python -m app.index        # about 30 s, downloads ~130 MB of ONNX models once
python -m app.scorecard    # rewrites results/scorecard.json and prints the table
python -m pytest           # 29 tests, no model download
uvicorn app.api:app --port 8000

# front end against the local API
cd frontend && npm ci
NEXT_PUBLIC_API_URL=http://localhost:8000 npm run dev

# the deployed stack's numbers
python scripts/eval_worker.py dense,sparse
python scripts/eval_worker.py hybrid,hybrid+rerank
```

## Skills this repo demonstrates

Retrieval and RAG, hybrid search, BM25 written from scratch, embeddings, vector databases (Qdrant and Vectorize), cross-encoder reranking, reciprocal rank fusion, evaluation design with hand-labelled relevance, latency budgeting, FastAPI, Cloudflare Workers, Workers AI, Next.js and TypeScript, GitHub Actions, and the habit of publishing the numbers that do not flatter the work.
