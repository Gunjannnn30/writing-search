"""Evaluate the Cloudflare Worker against the same labelled questions.

Same metric as the FastAPI scorecard: a hit is any labelled passage in the top k,
R@1 is the share of questions whose first result is labelled, MRR averages 1/rank.
"""
import json, sys, time, urllib.parse, urllib.request

BASE = "https://writing-search-api.gunjan-workbusiness.workers.dev"
questions = json.load(open("backend/data/questions.json"))["questions"]
modes = sys.argv[1].split(",")
out_path = "results/worker-" + "-".join(m.replace("+", "p") for m in modes) + ".json"

rows = []
for q in questions:
    entry = {"id": q["id"], "question": q["question"], "relevant": q["relevant"], "systems": {}}
    for mode in modes:
        url = f"{BASE}/search?" + urllib.parse.urlencode({"q": q["question"], "mode": mode, "top_k": 10})
        started = time.perf_counter()
        req = urllib.request.Request(url, headers={"User-Agent": "curl/8.5.0"})
        with urllib.request.urlopen(req, timeout=60) as response:
            data = json.load(response)
        ms = (time.perf_counter() - started) * 1000
        rank = None
        for hit in data["results"]:
            if hit["chunk_id"] in q["relevant"]:
                rank = hit["rank"]
                break
        entry["systems"][mode] = {"rank": rank, "top": data["results"][0]["chunk_id"] if data["results"] else None, "ms": round(ms, 1)}
    rows.append(entry)

json.dump(rows, open(out_path, "w"), indent=1)
for mode in modes:
    ranks = [r["systems"][mode]["rank"] for r in rows]
    r1 = sum(1 for x in ranks if x == 1) / len(ranks)
    r5 = sum(1 for x in ranks if x and x <= 5) / len(ranks)
    r10 = sum(1 for x in ranks if x) / len(ranks)
    mrr = sum(1 / x for x in ranks if x) / len(ranks)
    times = sorted(r["systems"][mode]["ms"] for r in rows)
    p95 = times[max(0, int(len(times) * 0.95) - 1)]
    print(f"{mode:14} R@1 {r1:.3f} R@5 {r5:.3f} R@10 {r10:.3f} MRR {mrr:.3f} p95 {p95:.0f}ms misses {sum(1 for x in ranks if not x)}")
