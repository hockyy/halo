"""Ranking metrics from scout results, and a position-free 4-way accuracy, with paired comparisons.

    python -I kairos/rank_metrics.py --scout A.json [B.json ...] [--items v3/eval/items.jsonl] [--out summary.json]

A scout result (kairos/scout.py) holds, per held-out stream, every busy moment's score: the model's mean probability
for that moment over shuffled groups of four, so the letter it sat under averages out. From those scores:
- ndcg3: NDCG@3 with chat laughs as the gain (how much of the stream's best laughter the top three picks hold, with
  the first pick weighted most);
- pairs: pairwise accuracy over clear pairs only (one moment drew at least twice the laughs of the other and at least
  5 more), so near-ties among quiet moments don't count;
- yield3, rho, top1: as scout.py reports them;
- pick4: for each 4-way eval item, the candidate with the highest scout score. The same question as the 4-way eval,
  without position bias, because every moment's score was averaged over positions.
Every metric is a mean over streams (pick4: over items) with a 95% bootstrap interval. With two or more files, the
first is the reference, and each other file gets the paired difference (same streams, same items) and its interval.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path


def ndcg(scores: list[float], gains: list[float], k: int = 3) -> float | None:
    order = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
    ideal = sorted(gains, reverse=True)[:k]
    idcg = sum(g / math.log2(r + 2) for r, g in enumerate(ideal))
    if idcg <= 0:
        return None
    return sum(gains[i] / math.log2(r + 2) for r, i in enumerate(order)) / idcg


def clear_pairs(scores: list[float], laughs: list[int]) -> tuple[float, int]:
    right, n = 0.0, 0
    for i, li in enumerate(laughs):
        for j, lj in enumerate(laughs):
            if li >= 2 * lj and li - lj >= 5:
                n += 1
                right += 1.0 if scores[i] > scores[j] else 0.5 if scores[i] == scores[j] else 0.0
    return right, n


def per_stream(run: dict) -> dict[str, dict]:
    out = {}
    for video, s in run["streams"].items():
        right, n = clear_pairs(s["scores"], s["laughs"])
        out[video] = {"ndcg3": ndcg(s["scores"], s["laughs"]), "pairs": right / n if n else None,
                      "pair_n": n, "yield3": s.get("yield3"), "rho": s.get("rho"), "top1": s.get("top1")}
    return out


def pick4(run: dict, items: list[dict]) -> dict[str, float]:
    got = {}
    for it in items:
        s = run["streams"].get(it["video"])
        if not s:
            continue
        by_start = {round(float(t), 1): sc for t, sc in zip(s["starts"], s["scores"])}
        sc = [by_start.get(round(float(c["start"]), 1)) for c in it["candidates"]]
        if any(x is None for x in sc):
            continue
        got[it["id"]] = 1.0 if "ABCD"[max(range(4), key=lambda i: sc[i])] == it["answer"] else 0.0
    return got


def boot(values: dict[str, float], other: dict[str, float] | None = None, n: int = 4000, seed: int = 0):
    keys = sorted(k for k in values if values[k] is not None and (other is None or other.get(k) is not None))
    if not keys:
        return None
    diff = (lambda k: values[k] - other[k]) if other else (lambda k: values[k])
    mean = sum(diff(k) for k in keys) / len(keys)
    rng = random.Random(seed)
    means = sorted(sum(diff(rng.choice(keys)) for _ in keys) / len(keys) for _ in range(n))
    return [round(mean, 4), round(means[int(0.025 * n)], 4), round(means[int(0.975 * n) - 1], 4), len(keys)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scout", nargs="+", required=True)
    ap.add_argument("--items", help="the 4-way eval items, for pick4")
    ap.add_argument("--out")
    a = ap.parse_args()
    items = ([json.loads(x) for x in Path(a.items).read_text(encoding="utf-8").splitlines() if x.strip()]
             if a.items else [])
    runs = [(Path(p).stem, json.loads(Path(p).read_text(encoding="utf-8"))) for p in a.scout]
    tables = [(name, per_stream(run), pick4(run, items) if items else {}) for name, run in runs]
    ref_name, ref, ref_pick = tables[0]
    report = {"note": "each value is [mean, 95% CI low, high, n]; diff_vs_ref is paired on the same streams/items",
              "reference": ref_name, "runs": {}}
    for name, table, picks in tables:
        row = {m: boot({v: table[v][m] for v in table}) for m in ("ndcg3", "pairs", "yield3", "rho", "top1")}
        row["clear_pairs_total"] = sum(table[v]["pair_n"] for v in table)
        if picks:
            row["pick4"] = boot(picks)
        if name != ref_name:
            row["diff_vs_ref"] = {m: boot({v: table[v][m] for v in table}, {v: ref[v][m] for v in ref})
                                  for m in ("ndcg3", "pairs", "yield3", "rho")}
            if picks and ref_pick:
                row["diff_vs_ref"]["pick4"] = boot(picks, ref_pick)
        report["runs"][name] = row
    text = json.dumps(report, indent=1)
    print(text)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
