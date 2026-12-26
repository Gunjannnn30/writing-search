"use client";

import Highlight from "./Highlight";
import ScoreBars, { type Maxima } from "./ScoreBars";
import type { SearchResult } from "@/lib/types";

export default function ResultCard({ result, maxima }: { result: SearchResult; maxima: Maxima }) {
  const badges = [
    result.ranks.dense ? `embeddings #${result.ranks.dense}` : null,
    result.ranks.sparse ? `keywords #${result.ranks.sparse}` : null,
    result.ranks.fusion ? `fused #${result.ranks.fusion}` : null,
  ].filter((badge): badge is string => badge !== null);

  return (
    <article className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
      <header className="flex items-start gap-3">
        <span className="mt-0.5 rounded-md bg-slate-800 px-2 py-0.5 font-mono text-xs text-slate-400">
          {result.rank}
        </span>
        <div className="min-w-0">
          <h3 className="truncate text-sm font-medium text-slate-100">
            <a href={result.url} target="_blank" rel="noreferrer" className="hover:text-sky-300">
              {result.title}
            </a>
          </h3>
          <p className="text-xs text-slate-500">
            {result.date} · {result.chunk_id}
          </p>
        </div>
      </header>

      <p className="mt-3 text-sm leading-relaxed text-slate-300">
        <Highlight text={result.snippet} terms={result.matched_terms} />
      </p>

      <div className="mt-3 flex flex-wrap gap-1.5">
        {badges.map((badge) => (
          <span
            key={badge}
            className="rounded-full bg-slate-800/80 px-2 py-0.5 font-mono text-[10px] text-slate-400"
          >
            {badge}
          </span>
        ))}
      </div>

      <ScoreBars result={result} maxima={maxima} />

      <p className="mt-3 border-t border-slate-800 pt-2 text-xs text-slate-400">
        <span className="text-slate-500">why: </span>
        {result.why}
      </p>

      <details className="mt-2 text-xs text-slate-500">
        <summary className="cursor-pointer select-none hover:text-slate-300">full passage</summary>
        <p className="mt-2 whitespace-pre-wrap leading-relaxed text-slate-400">{result.text}</p>
      </details>
    </article>
  );
}
