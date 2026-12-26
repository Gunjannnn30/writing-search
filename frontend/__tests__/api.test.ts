import { afterEach, describe, expect, it, vi } from "vitest";

import { search } from "@/lib/api";

const recorded = {
  query: "data leakage",
  mode: "hybrid+rerank" as const,
  took_ms: 42,
  count: 1,
  results: [],
};

afterEach(() => {
  vi.restoreAllMocks();
});

describe("search", () => {
  it("sends the query and mode as URL parameters", async () => {
    const fetchMock = vi.fn().mockResolvedValue({ ok: true, json: async () => recorded });
    vi.stubGlobal("fetch", fetchMock);

    const result = await search("why is accuracy misleading?", "hybrid");

    expect(result).toEqual(recorded);
    const url = fetchMock.mock.calls[0][0] as URL;
    expect(url.pathname).toBe("/search");
    expect(url.searchParams.get("q")).toBe("why is accuracy misleading?");
    expect(url.searchParams.get("mode")).toBe("hybrid");
  });

  it("throws with the status code when the API rejects the request", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue({ ok: false, status: 503 }));
    await expect(search("anything", "dense")).rejects.toThrow("503");
  });
});
