"use client";

import type { SearchResult } from "@/lib/types";

export interface Maxima {
  dense: number;
  sparse: number;
  fusion: number;
  rerank: number;
}

interface Row {
  key: "dense" | "sparse" | "fusion" | "rerank";
  label: string;
  hint: string;
}

const ROWS: Row[] = [
  { key: "rerank", label: "rerank", hint: "cross-encoder score, unbounded" },
  { key: "fusion", label: "fusion", hint: "RRF sum, ~0.03 per list" },
  { key: "dense", label: "embeddings", hint: "cosine similarity" },
  { key: "sparse", label: "keywords", hint: "BM25 weight sum" },
];

/** Bars are relative to the best result for that stage, because the four scores
 *  live on incomparable scales: a cosine of 0.6 is strong, an RRF of 0.6 is not. */
export default function ScoreBars({ result, maxima }: { result: SearchResult; maxima: Maxima }) {
  return (
    <dl className="mt-3 space-y-1">
      {ROWS.map(({ key, label, hint }) => {
        const score = result.scores[key];
        const max = maxima[key] || 1;
        const present = typeof score === "number";
        const width = present ? Math.max(2, Math.round((Math.abs(score as number) / max) * 100)) : 0;
        return (
          <div key={key} className="flex items-center gap-2 text-[11px]">
            <dt className="w-20 shrink-0 text-right font-mono text-slate-500" title={hint}>
              {label}
            </dt>
            <div className="h-1.5 w-32 shrink-0 overflow-hidden rounded-full bg-slate-800">
              {present && (
                <div
                  className={`h-full rounded-full ${key === "rerank" ? "bg-emerald-400" : "bg-sky-400/80"}`}
                  style={{ width: `${width}%` }}
                />
              )}
            </div>
            <dd className="font-mono text-slate-400">
              {present ? (score as number).toFixed(key === "rerank" ? 2 : 3) : "—"}
            </dd>
          </div>
        );
      })}
    </dl>
  );
}
