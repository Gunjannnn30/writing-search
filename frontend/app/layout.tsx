import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Search my writing — Gunjan Jain",
  description:
    "A hybrid search engine over my Substack writing: BM25 keywords, embeddings, Reciprocal Rank Fusion and a cross-encoder reranker, with every stage's score shown.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body className="min-h-screen bg-slate-950 text-slate-200 antialiased">{children}</body>
    </html>
  );
}
