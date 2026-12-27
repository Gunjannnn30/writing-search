/**
 * writing-search on Cloudflare: the same pipeline as the FastAPI service, split
 * across Workers AI (embeddings + reranker), Vectorize (dense index) and a BM25
 * pass computed in the Worker over the committed chunks.
 *
 *   dense   Workers AI bge-small-en-v1.5 -> Vectorize cosine
 *   sparse  BM25 term weights, computed here
 *   fusion  reciprocal rank fusion
 *   rerank  Workers AI bge-reranker-base
 */

const CHUNKS_URL = "https://raw.githubusercontent.com/Gunjannnn30/writing-search/main/backend/data/chunks.json";
const DENSE_MODEL = "@cf/baai/bge-small-en-v1.5";
const RERANK_MODEL = "@cf/baai/bge-reranker-base";
const MODES = ["hybrid+rerank", "hybrid", "dense", "sparse"];
const K1 = 1.5, B = 0.75, RRF_K = 60;

let cache = null;

function tokenize(text) {
  return (text || "").toLowerCase().match(/[a-z0-9][a-z0-9'-]*/g) || [];
}

async function corpus() {
  if (cache) return cache;
  const res = await fetch(CHUNKS_URL, { cf: { cacheTtl: 86400 } });
  if (!res.ok) throw new Error("corpus fetch failed: " + res.status);
  const data = await res.json();
  const chunks = data.chunks || [];
  const docs = chunks.map((c) => tokenize(c.text + " " + c.title));
  const df = new Map();
  const tf = docs.map((tokens) => {
    const m = new Map();
    for (const t of tokens) m.set(t, (m.get(t) || 0) + 1);
    for (const t of m.keys()) df.set(t, (df.get(t) || 0) + 1);
    return m;
  });
  const lengths = docs.map((d) => d.length);
  const avgdl = lengths.reduce((a, b) => a + b, 0) / Math.max(1, lengths.length);
  const N = docs.length;
  cache = { chunks, tf, df, lengths, avgdl, N };
  return cache;
}

function bm25Scores(index, query) {
  const terms = [...new Set(tokenize(query))];
  const { tf, df, lengths, avgdl, N } = index;
  const scores = new Array(N).fill(0);
  for (const term of terms) {
    const n = df.get(term) || 0;
    if (!n) continue;
    const idf = Math.log(1 + (N - n + 0.5) / (n + 0.5));
    for (let i = 0; i < N; i += 1) {
      const f = tf[i].get(term) || 0;
      if (!f) continue;
      scores[i] += idf * ((f * (K1 + 1)) / (f + K1 * (1 - B + B * (lengths[i] / avgdl))));
    }
  }
  return { scores, terms };
}

function topIndexes(scores, limit) {
  return scores
    .map((score, i) => ({ i, score }))
    .filter((row) => row.score > 0)
    .sort((a, b) => b.score - a.score)
    .slice(0, limit);
}

function snippet(text, terms) {
  const lower = text.toLowerCase();
  let at = -1;
  for (const term of terms) {
    const found = lower.indexOf(term);
    if (found >= 0 && (at < 0 || found < at)) at = found;
  }
  const start = at > 120 ? at - 120 : 0;
  const slice = text.slice(start, start + 320).replace(/\s+/g, " ").trim();
  return (start > 0 ? "… " : "") + slice + (start + 320 < text.length ? " …" : "");
}

function round(n) {
  return Math.round(n * 10000) / 10000;
}

function payload(row) {
  return {
    rank: row.rank,
    chunk_id: row.chunk.id,
    title: row.chunk.title,
    date: row.chunk.date,
    url: row.chunk.url,
    snippet: row.snippet,
    text: row.chunk.text,
    matched_terms: row.matched,
    scores: Object.fromEntries(Object.entries(row.scores).map(([k, v]) => [k, round(v)])),
    ranks: row.ranks,
    why: row.why,
  };
}

async function search(env, q, mode, topK) {
  const started = Date.now();
  const index = await corpus();
  const chunks = index.chunks;

  let denseRanked = [];
  if (mode !== "sparse") {
    const embedded = await env.AI.run(DENSE_MODEL, { text: [q] });
    const vector = embedded.data[0];
    const found = await env.VECTORIZE.query(vector, { topK: 40, returnMetadata: "none" });
    denseRanked = (found.matches || []).map((m, i) => ({ i: Number(m.id), score: m.score, rank: i + 1 }));
  }

  const { scores, terms } = bm25Scores(index, q);
  const sparseRanked = mode === "dense" ? [] : topIndexes(scores, 40).map((row, i) => ({ ...row, rank: i + 1 }));

  const denseByIndex = new Map(denseRanked.map((r) => [r.i, r]));
  const sparseByIndex = new Map(sparseRanked.map((r) => [r.i, r]));
  const fused = new Map();
  for (const r of denseRanked) fused.set(r.i, (fused.get(r.i) || 0) + 1 / (RRF_K + r.rank));
  for (const r of sparseRanked) fused.set(r.i, (fused.get(r.i) || 0) + 1 / (RRF_K + r.rank));
  let candidates = [...fused.entries()]
    .map(([i, score]) => ({ i, score }))
    .sort((a, b) => b.score - a.score)
    .slice(0, 12);

  if (mode === "dense") candidates = denseRanked.slice(0, 12).map((r) => ({ i: r.i, score: r.score }));
  if (mode === "sparse") candidates = sparseRanked.slice(0, 12).map((r) => ({ i: r.i, score: r.score }));

  let reranked = null;
  if (mode === "hybrid+rerank" && candidates.length) {
    const contexts = candidates.map((c) => ({ text: chunks[c.i].text.slice(0, 600) }));
    const scored = await env.AI.run(RERANK_MODEL, { query: q, contexts });
    const byCandidate = (scored.response || []).map((row) => row.score);
    reranked = candidates
      .map((c, i) => ({ ...c, rerank: byCandidate[i] ?? 0 }))
      .sort((a, b) => b.rerank - a.rerank)
      .slice(0, topK);
  }

  const ordered = (reranked || candidates).slice(0, topK);
  const fusionRank = new Map(candidates.map((c, i) => [c.i, i + 1]));
  const results = ordered.map((row, i) => {
    const chunk = chunks[row.i];
    const dense = denseByIndex.get(row.i);
    const sparse = sparseByIndex.get(row.i);
    const scoresOut = {};
    if (dense) scoresOut.dense = dense.score;
    if (sparse) scoresOut.sparse = sparse.score;
    scoresOut.fusion = row.score;
    if (row.rerank !== undefined) scoresOut.rerank = row.rerank;
    const ranks = {
      dense: dense ? dense.rank : null,
      sparse: sparse ? sparse.rank : null,
      fusion: fusionRank.get(row.i) ?? null,
    };
    const matched = terms.filter((t) => tokenize(chunk.text).includes(t));
    const why = [];
    if (row.rerank !== undefined) why.push(`Reranker put it at position ${i + 1} with a score of ${row.rerank.toFixed(2)}`);
    const found = [];
    if (ranks.dense) found.push(`embeddings #${ranks.dense}`);
    if (ranks.sparse) found.push(`keyword #${ranks.sparse}`);
    if (found.length) why.push("Found by " + found.join(" and "));
    if (matched.length) why.push("Matches the words " + matched.join(", "));
    return payload({
      rank: i + 1,
      chunk,
      snippet: snippet(chunk.text, matched.length ? matched : terms),
      matched,
      scores: scoresOut,
      ranks,
      why: why.join(". ") + ".",
    });
  });

  return { query: q, mode, took_ms: Math.round((Date.now() - started) * 10) / 10, count: results.length, results };
}

async function seed(env) {
  const index = await corpus();
  const chunks = index.chunks;
  let inserted = 0;
  for (let start = 0; start < chunks.length; start += 40) {
    const batch = chunks.slice(start, start + 40);
    const embedded = await env.AI.run(DENSE_MODEL, { text: batch.map((c) => c.text) });
    const vectors = batch.map((c, i) => ({
      id: String(start + i),
      values: embedded.data[i],
      metadata: { chunk_id: c.id, title: c.title, date: c.date },
    }));
    await env.VECTORIZE.upsert(vectors);
    inserted += vectors.length;
  }
  return { inserted, passages: chunks.length };
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    const cors = {
      "Access-Control-Allow-Origin": "*",
      "Access-Control-Allow-Methods": "GET,OPTIONS",
      "Access-Control-Allow-Headers": "*",
    };
    if (request.method === "OPTIONS") return new Response(null, { headers: cors });
    const json = (body, status = 200) => new Response(JSON.stringify(body), { status, headers: { ...cors, "content-type": "application/json" } });

    try {
      if (url.pathname === "/health") {
        const index = await corpus();
        return json({
          status: "ok",
          passages: index.N,
          posts: new Set(index.chunks.map((c) => c.doc)).size,
          dense_model: DENSE_MODEL,
          rerank_model: RERANK_MODEL,
          index_built_at: new Date().toISOString(),
        });
      }
      if (url.pathname === "/examples") {
        const res = await fetch("https://raw.githubusercontent.com/Gunjannnn30/writing-search/main/backend/data/examples.json", { cf: { cacheTtl: 86400 } });
        const data = await res.json();
        // The FastAPI service answers {"examples": [...]}; keep that shape so the
        // front end reads .examples in both deployments.
        const list = Array.isArray(data) ? data : data.examples || [];
        return json({ examples: list });
      }
      if (url.pathname === "/posts") {
        const index = await corpus();
        const byDoc = new Map();
        for (const chunk of index.chunks) {
          const row = byDoc.get(chunk.doc) || { doc: chunk.doc, title: chunk.title, date: chunk.date, url: chunk.url, passages: 0 };
          row.passages += 1;
          byDoc.set(chunk.doc, row);
        }
        const posts = [...byDoc.values()].sort((a, b) => (a.date < b.date ? 1 : -1));
        return json({ posts, count: posts.length });
      }
      if (url.pathname === "/search") {
        const q = (url.searchParams.get("q") || "").trim();
        if (!q) return json({ detail: "q is required" }, 422);
        const mode = MODES.includes(url.searchParams.get("mode")) ? url.searchParams.get("mode") : "hybrid+rerank";
        const topK = Math.min(20, Math.max(1, Number(url.searchParams.get("top_k") || 8)));
        return json(await search(env, q, mode, topK));
      }
      if (url.pathname === "/seed") {
        if (url.searchParams.get("key") !== env.SEED_KEY) return json({ detail: "forbidden" }, 403);
        return json(await seed(env));
      }
      if (url.pathname === "/scorecard") {
        const res = await fetch("https://raw.githubusercontent.com/Gunjannnn30/writing-search/main/results/scorecard.json", { cf: { cacheTtl: 3600 } });
        return json(await res.json());
      }
      return json({ detail: "not found" }, 404);
    } catch (error) {
      return json({ detail: String(error && error.message ? error.message : error) }, 500);
    }
  },
};
