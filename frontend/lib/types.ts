export type Mode = "hybrid+rerank" | "hybrid" | "dense" | "sparse";

export interface SearchResult {
  rank: number;
  chunk_id: string;
  title: string;
  date: string;
  url: string;
  snippet: string;
  text: string;
  matched_terms: string[];
  scores: { dense?: number; sparse?: number; fusion: number; rerank?: number };
  ranks: { dense: number | null; sparse: number | null; fusion: number | null };
  why: string;
}

export interface SearchResponse {
  query: string;
  mode: Mode;
  took_ms: number;
  count: number;
  results: SearchResult[];
}

export interface Health {
  status: string;
  passages: number;
  posts: number | null;
  dense_model: string;
  rerank_model: string;
  index_built_at: string | null;
}

export interface Snapshot {
  generated_at: string;
  note: string;
  health: Health;
  examples: string[];
  responses: Record<string, SearchResponse>;
}

export interface ModeInfo {
  id: Mode;
  label: string;
  hint: string;
}

export const MODES: ModeInfo[] = [
  {
    id: "hybrid+rerank",
    label: "Hybrid + rerank",
    hint: "Both retrievers, merged, then a cross-encoder re-reads the top candidates. Slowest, best.",
  },
  {
    id: "hybrid",
    label: "Hybrid",
    hint: "Embeddings and keywords merged with Reciprocal Rank Fusion. No rerank.",
  },
  {
    id: "dense",
    label: "Embeddings only",
    hint: "Meaning only. Finds paraphrases, misses exact names and rare words.",
  },
  {
    id: "sparse",
    label: "Keywords only",
    hint: "BM25 term weights. Finds exact words, misses paraphrases.",
  },
];
