import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import ResultCard from "@/components/ResultCard";
import type { SearchResult } from "@/lib/types";

const result: SearchResult = {
  rank: 1,
  chunk_id: "why-90-of-ai-models-fail-the-hidden-079",
  title: "Why 90% of AI Models Fail",
  date: "2026-04-25",
  url: "https://gunjanjain30.substack.com/p/why-90-of-ai-models-fail-the-hidden",
  snippet: "Data leakage is the most dangerous data problem of all.",
  text: "Data leakage is the most dangerous data problem of all. It happens when training data contains information the model would not have in production.",
  matched_terms: ["data", "leakage"],
  scores: { dense: 0.82, sparse: 14.1, fusion: 0.032, rerank: 9.39 },
  ranks: { dense: 1, sparse: 2, fusion: 1 },
  why: "Reranker put it at position 1 with a score of 9.39. Found by embeddings #1 and keyword #2. Matches the words data, leakage.",
};

const maxima = { dense: 0.82, sparse: 14.1, fusion: 0.032, rerank: 9.39 };

describe("ResultCard", () => {
  it("shows where the passage was found by each retriever", () => {
    render(<ResultCard result={result} maxima={maxima} />);
    expect(screen.getByText("embeddings #1")).toBeInTheDocument();
    expect(screen.getByText("keywords #2")).toBeInTheDocument();
    expect(screen.getByText("fused #1")).toBeInTheDocument();
  });

  it("shows the score from every stage and the reason it won", () => {
    render(<ResultCard result={result} maxima={maxima} />);
    expect(screen.getByText("0.820")).toBeInTheDocument();
    expect(screen.getByText("14.100")).toBeInTheDocument();
    expect(screen.getByText("9.39")).toBeInTheDocument();
    expect(screen.getByText(/Reranker put it at position 1/)).toBeInTheDocument();
  });

  it("highlights the query words in the snippet and links to the post", () => {
    render(<ResultCard result={result} maxima={maxima} />);
    const marks = screen.getAllByText(/data|leakage/i).filter((node) => node.tagName === "MARK");
    expect(marks.length).toBeGreaterThan(0);
    expect(screen.getByRole("link")).toHaveAttribute("href", result.url);
  });
});
