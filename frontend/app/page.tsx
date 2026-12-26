"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import ModeSwitch from "@/components/ModeSwitch";
import ResultCard from "@/components/ResultCard";
import SearchBar from "@/components/SearchBar";
import type { Maxima } from "@/components/ScoreBars";
import { IS_SNAPSHOT, examples, health, search } from "@/lib/api";
import type { Health, Mode, SearchResponse } from "@/lib/types";

export default function Home() {
  const [query, setQuery] = useState("");
  const [mode, setMode] = useState<Mode>("hybrid+rerank");
  const [response, setResponse] = useState<SearchResponse | null>(null);
  const [info, setInfo] = useState<Health | null>(null);
  const [suggestions, setSuggestions] = useState<string[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const inFlight = useRef<AbortController | null>(null);

  useEffect(() => {
    health()
      .then(setInfo)
      .catch(() => setInfo(null));
    examples()
      .then(setSuggestions)
      .catch(() => setSuggestions([]));
  }, []);

  const run = useCallback(async (text: string, nextMode: Mode) => {
    const trimmed = text.trim();
    if (!trimmed) return;
    inFlight.current?.abort();
    const controller = new AbortController();
    inFlight.current = controller;
    setLoading(true);
    setError("");
    try {
      const result = await search(trimmed, nextMode, controller.signal);
      setResponse(result);
    } catch (cause) {
      if ((cause as Error).name === "AbortError") return;
      setError((cause as Error).message);
      setResponse(null);
    } finally {
      setLoading(false);
    }
  }, []);

  const changeMode = (nextMode: Mode) => {
    setMode(nextMode);
    if (response) void run(query, nextMode);
  };

  const maxima: Maxima = useMemo(() => {
    const results = response?.results ?? [];
    const pick = (key: "dense" | "sparse" | "fusion" | "rerank") =>
      Math.max(1e-9, ...results.map((result) => Math.abs(result.scores[key] ?? 0)));
    return { dense: pick("dense"), sparse: pick("sparse"), fusion: pick("fusion"), rerank: pick("rerank") };
  }, [response]);

  return (
    <main className="mx-auto max-w-3xl px-5 py-12">
      <header className="mb-8">
        <p className="font-mono text-xs uppercase tracking-[0.2em] text-sky-400">hybrid search</p>
        <h1 className="mt-2 text-3xl font-semibold tracking-tight text-slate-50">Search my writing</h1>
        <p className="mt-3 max-w-2xl text-sm leading-relaxed text-slate-400">
          Every passage below was found twice, once by meaning and once by exact words, merged, and then
          re-read by a reranker. Each card shows the score it got at every stage, so you can see why it won.
        </p>
        {info && (
          <p className="mt-2 font-mono text-xs text-slate-500">
            {info.passages} passages · {info.posts} posts · {info.dense_model} · rerank {info.rerank_model}
          </p>
        )}
        {IS_SNAPSHOT && (
          <p className="mt-4 rounded-lg border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-xs text-amber-200">
            Snapshot build. These are real responses recorded from the running API, replayed so the page
            works without a server. Free-text search needs the backend: <code>docker compose up</code>.
          </p>
        )}
      </header>

      <section className="space-y-4">
        <SearchBar
          value={query}
          onChange={setQuery}
          onSubmit={() => void run(query, mode)}
          disabled={IS_SNAPSHOT}
          loading={loading}
        />
        <ModeSwitch value={mode} onChange={changeMode} />

        {suggestions.length > 0 && (
          <div className="flex flex-wrap gap-1.5">
            {suggestions.map((suggestion) => (
              <button
                key={suggestion}
                type="button"
                onClick={() => {
                  setQuery(suggestion);
                  void run(suggestion, mode);
                }}
                className="rounded-md border border-slate-800 px-2 py-1 text-left text-[11px] text-slate-400 hover:border-slate-600 hover:text-slate-200"
              >
                {suggestion}
              </button>
            ))}
          </div>
        )}
      </section>

      <section className="mt-8 space-y-3" aria-live="polite">
        {error && (
          <p className="rounded-lg border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-sm text-rose-200">
            {error}
          </p>
        )}

        {response && (
          <p className="font-mono text-xs text-slate-500">
            {response.count} results for “{response.query}” · {response.mode} · {response.took_ms} ms
          </p>
        )}

        {response?.results.map((result) => (
          <ResultCard key={result.chunk_id} result={result} maxima={maxima} />
        ))}

        {!response && !error && (
          <p className="rounded-xl border border-dashed border-slate-800 px-4 py-10 text-center text-sm text-slate-500">
            Ask something the posts answer. Try one of the questions above.
          </p>
        )}
      </section>

      <footer className="mt-12 border-t border-slate-800 pt-4 text-xs text-slate-500">
        <p>
          Corpus: my own Substack posts. Retrieval: bge-small-en-v1.5 embeddings, BM25 sparse weights, RRF
          fusion and a ms-marco MiniLM cross-encoder, all inside Qdrant.
        </p>
      </footer>
    </main>
  );
}
