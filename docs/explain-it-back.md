# Explain it back: 15 questions an interviewer would ask

Answer each one out loud, without the code open. If you get stuck, the file named in the answer is where to look.

**1. Walk me through what happens between someone typing a query and seeing a result.**
The query is tokenised (`text.py`) and embedded (`embed.py`). Then three things happen against Qdrant (`store.py`): a cosine search over the dense vectors, a sparse dot-product search over the BM25 weights, and a fused search that runs both and merges their ranked lists with RRF. The fused top 12 go to the cross-encoder (`search.py`), which scores each passage against the raw query text and re-orders them. The API returns each result with all four scores, the rank it had in each stage, and a sentence saying why it won.

**2. Why two retrievers instead of one?**
Because they fail differently. BM25 matches exact words, so it is unbeatable on names, numbers and rare terms, and useless when the query paraphrases. Embeddings match meaning, so they find paraphrases and miss exact strings. The scorecard shows both: keywords win some questions outright, embeddings win others, and fusion beats either alone (MRR 0.892 against 0.873 and 0.844).

**3. What does BM25 compute, and what are `k1` and `b` doing?**
For each query term it multiplies an inverse document frequency (how rare the term is in the corpus) by a saturated term frequency (how often it appears in this passage, with diminishing returns). `k1 = 1.5` controls how quickly repeats stop helping; `b = 0.75` controls how much long passages are penalised, because a long passage contains more words by accident. All of it is in `sparse.py`.

**4. Why store BM25 as sparse vectors instead of a separate keyword index?**
So one store answers both retrievers and can fuse them server-side. A sparse vector is a list of (term id, weight) pairs, which is exactly what an inverted index holds. The cost is that term ids are CRC32 hashes, so collisions add noise; a real dictionary would remove that.

**5. What is Reciprocal Rank Fusion, and why 60?**
Each retriever returns a ranked list; RRF adds `1 / (60 + rank)` for every list a passage appears in. It uses ranks, not scores, so the two retrievers' incompatible scales never have to be normalised. 60 is the constant from the original paper: it flattens the curve enough that being first in one list does not dominate, and it has held up well enough that nobody retunes it.

**6. What does a cross-encoder do that a bi-encoder cannot?**
A bi-encoder embeds the query and the passage separately and compares two vectors, so the passage never sees the query. A cross-encoder reads them together in one forward pass and can weigh individual words against each other. That is why it is more accurate and why it cannot be precomputed: you pay a forward pass per candidate, which is why only 12 candidates get reranked.

**7. Why 12 candidates into the reranker and not 100?**
Because latency is linear in candidates and the extra ones almost never contain the answer. Measured: 20 candidates gave the same R@1 as 12 and cost 864 ms against 505 ms. If recall at the fusion stage were worse, more candidates would be worth it; the scorecard is how you check.

**8. Why cut passages to 600 characters before reranking?**
A cross-encoder scores a whole passage against the query, and a long passage where only the first paragraph answers the question gets a diluted score. Cutting to 600 characters raised R@1 from 0.89 to 0.93 and cut median latency from 505 ms to 356 ms. Same change, better on both axes, which is rare enough to be worth remembering.

**9. How do you know the system is good?**
`scorecard.py` runs four systems over 27 hand-labelled questions and records the rank of the first correct passage, then reports recall@1/5/10, MRR, misses and latency into `results/scorecard.json`. It is a smoke test, not a benchmark: 27 questions, one labeller (me), and one post supplying 230 of the 270 passages.

**10. What is the difference between recall@10 and MRR, and when does recall@10 lie?**
Recall@10 asks whether the right passage is anywhere in the top ten. MRR asks how high it was, averaging `1/rank`. On a 270-passage corpus every system scores 1.00 recall@10, so it cannot separate them at all; MRR and R@1 are the only informative numbers. Recall@10 lies whenever the corpus is small or the candidate pool is a large fraction of it.

**11. Where does the latency go, and how would you halve it?**
Almost all of it is the reranker: 378 ms p95 for hybrid+rerank against 21 ms for fusion. To halve it: rerank fewer candidates, cut passages shorter, batch across queries, use a smaller cross-encoder, or move the reranker to a GPU or an ONNX-optimised queue. The first two are already applied; the rest trade accuracy or money for speed.

**12. How would this scale to a million documents?**
Separately for each stage. Vectors: Qdrant with HNSW tuned for recall, then scalar or binary quantisation to keep memory sane, and sharding. Keywords: a real inverted index rather than hashed sparse vectors, with incremental updates. Ingestion: a queue plus incremental upserts, not a full rebuild. And a cache in front of repeated queries, because a public search box sees the same twenty questions all day.

**13. How would you make the labels trustworthy?**
Have a second person label an overlapping sample and report agreement (Cohen's kappa). Pool candidates from all four systems before labelling so the labels are not biased toward one retriever's results. Hold out a set of questions never used while tuning. Right now none of that is true, and the README says so.

**14. What breaks first in production?**
The things this repo does not have: no auth or rate limit, no cache, no incremental indexing, no monitoring of queries that return nothing. After that, quality breaks on chunk boundaries and on anything not written in English.

**15. Why is the embedding call different for queries and documents?**
BGE models are trained with an instruction prefix on the query side ("Represent this sentence for searching relevant passages: ..."). fastembed's `query_embed` adds it for models that declare one; `embed` does not. Using `embed` for queries works, which is what makes it a silent bug: recall drops a few points and nothing errors.
