"use client";

import type { ReactNode } from "react";

function escapeRegExp(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

/** Wraps the query's words in <mark> inside a snippet, longest terms first so
 *  "recommendations" is not cut in half by a match on "recommend". */
export default function Highlight({ text, terms }: { text: string; terms: string[] }) {
  const usable = terms.filter((term) => term.length > 1).sort((a, b) => b.length - a.length);
  if (usable.length === 0) {
    return <>{text}</>;
  }
  const pattern = new RegExp(`(${usable.map(escapeRegExp).join("|")})`, "gi");
  const parts = text.split(pattern);
  const nodes: ReactNode[] = parts.map((part, index) =>
    usable.some((term) => term.toLowerCase() === part.toLowerCase()) ? (
      <mark key={index} className="rounded bg-amber-300/25 px-0.5 text-amber-100">
        {part}
      </mark>
    ) : (
      <span key={index}>{part}</span>
    ),
  );
  return <>{nodes}</>;
}
