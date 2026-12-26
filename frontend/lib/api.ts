import type { Health, Mode, SearchResponse, Snapshot } from "./types";

export const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";
export const IS_SNAPSHOT = process.env.NEXT_PUBLIC_SNAPSHOT === "1";

let cached: Snapshot | null = null;

async function snapshot(): Promise<Snapshot> {
  if (!cached) {
    const module = await import("@/public/snapshot.json");
    cached = module.default as unknown as Snapshot;
  }
  return cached;
}

export function snapshotKey(mode: Mode, query: string): string {
  return `${mode}|${query.trim()}`;
}

export async function search(query: string, mode: Mode, signal?: AbortSignal): Promise<SearchResponse> {
  if (IS_SNAPSHOT) {
    const data = await snapshot();
    const recorded = data.responses[snapshotKey(mode, query)];
    if (!recorded) {
      throw new Error("This demo build replays recorded answers. Pick one of the example questions.");
    }
    return recorded;
  }
  const url = new URL("/search", API_BASE);
  url.searchParams.set("q", query);
  url.searchParams.set("mode", mode);
  const response = await fetch(url, { signal });
  if (!response.ok) {
    throw new Error(`Search failed with status ${response.status}`);
  }
  return (await response.json()) as SearchResponse;
}

export async function health(): Promise<Health> {
  if (IS_SNAPSHOT) {
    return (await snapshot()).health;
  }
  const response = await fetch(new URL("/health", API_BASE));
  if (!response.ok) {
    throw new Error(`Health check failed with status ${response.status}`);
  }
  return (await response.json()) as Health;
}

export async function examples(): Promise<string[]> {
  if (IS_SNAPSHOT) {
    return (await snapshot()).examples;
  }
  const response = await fetch(new URL("/examples", API_BASE));
  if (!response.ok) {
    return [];
  }
  return ((await response.json()) as { examples: string[] }).examples;
}
