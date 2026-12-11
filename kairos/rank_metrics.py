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
  For a pairwise scout, each candidate's score is its mean win probability against the other three candidates.
  pick4_by_stream first averages the available items within each stream for equal stream weighting.
Every metric is a mean over streams (pick4: over items) with a 95% bootstrap interval. With two or more files, the
first is the reference, and each other file gets the paired difference (same streams, same items) and its interval.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

METRICS = ("ndcg3", "ndcg5", "pairs", "yield3", "rho", "top1")


def tied_gains(scores, gains):
    groups = defaultdict(list)
    for score, gain in zip(scores, gains, strict=True):
        groups[score].append(gain)
    ordered = []
    for score in sorted(groups, reverse=True):
        group = groups[score]
        ordered.extend([sum(group) / len(group)] * len(group))
    return ordered


def ndcg(scores: list[float], gains: list[float], k: int = 3) -> float | None:
    ordered = tied_gains(scores, gains)[:k]
    ideal = sorted(gains, reverse=True)[:k]
    idcg = sum(g / math.log2(r + 2) for r, g in enumerate(ideal))
    if idcg <= 0:
        return None
    return sum(g / math.log2(r + 2) for r, g in enumerate(ordered)) / idcg


def clear_pairs(scores: list[float], laughs: list[int]) -> tuple[float, int]:
    right, n = 0.0, 0
    for i, li in enumerate(laughs):
        for j, lj in enumerate(laughs):
            if li >= 2 * lj and li - lj >= 5:
                n += 1
                right += 1.0 if scores[i] > scores[j] else 0.5 if scores[i] == scores[j] else 0.0
    return right, n


def stream_ranking(scores, laughs):
    right, n = clear_pairs(scores, laughs)
    ideal3 = sum(sorted(laughs, reverse=True)[:3])
    highest_score = max(scores)
    tied_top = [g for g, score in zip(laughs, scores, strict=True) if score == highest_score]
    return {"ndcg3": ndcg(scores, laughs), "ndcg5": ndcg(scores, laughs, 5),
            "pairs": right / n if n else None, "pair_n": n, "pair_right": right,
            "yield3": sum(tied_gains(scores, laughs)[:3]) / ideal3 if ideal3 else None,
            "top1": tied_top.count(max(laughs)) / len(tied_top)}


def per_stream(run: dict, expected=None) -> dict[str, dict]:
    if not run["streams"] or (expected is not None and run["streams"].keys() != expected.keys()):
        raise ValueError("Stream coverage differs from the expected slate")
    out = {}
    for video, s in run["streams"].items():
        scores, laughs, starts = s["scores"], s["laughs"], s["starts"]
        if (len(scores) != 16 or len(laughs) != 16 or len(starts) != 16 or len(set(starts)) != 16
                or not all(map(math.isfinite, scores))):
            raise ValueError(f"Expected 16 distinct, finite scored moments for {video}")
        if expected is not None and dict(zip(starts, laughs, strict=True)) != expected[video]["labels"]:
            raise ValueError(f"Starts or laugh labels differ for {video}")
        out[video] = {**stream_ranking(scores, laughs), "rho": s.get("rho")}
    return out


def opponent_means(matrix, indices):
    """Mean win probability against the other members of this exact slate."""
    return [math.fsum(matrix[i][j] for j in indices if j != i) / (len(indices) - 1) for i in indices]


def pick4(run: dict, items: list[dict]) -> dict[str, float]:
    got = {}
    for it in items:
        s = run["streams"].get(it["video"])
        if not s or it["id"] in got or len(it["candidates"]) != 4:
            raise ValueError(f"Missing stream, duplicate ID or incomplete quartet for {it['id']}")
        # Older scout files and item exports can serialize the same tenth-of-a-second start differently.
        by_start = {round(float(start), 1): i for i, start in enumerate(s["starts"])}
        if len(s["scores"]) != len(s["starts"]):
            raise ValueError(f"Different numbers of scores and starts in {it['video']}")
        if len(by_start) != len(s["starts"]):
            raise ValueError(f"Ambiguous quartet start times in {it['video']}")
        indices = [by_start[round(float(c["start"]), 1)] for c in it["candidates"]]
        if len(set(indices)) != 4:
            raise ValueError(f"Repeated moment in quartet {it['id']}")
        if run.get("summary", {}).get("scorer") == "pairwise":
            sc = opponent_means(s["pairwise_win_probabilities"], indices)
        else:
            sc = [s["scores"][i] for i in indices]
        winners = [i for i, score in enumerate(sc) if score == max(sc)]
        got[it["id"]] = float("ABCD".index(it["answer"]) in winners) / len(winners)
    return got


def interval(point, draws, count):
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return [round(float(x), 4) for x in (point, lo, hi)] + [count]


def sample_values(values, other=None):
    if other is not None and values.keys() != other.keys():
        raise ValueError("Paired runs have different coverage")
    return {k: values[k] if other is None else values[k] - other[k] for k in sorted(values)
            if values[k] is not None and (other is None or other[k] is not None)}


def boot(values: dict[str, float], other=None, n=20000, seed=0):
    vector = np.array(list(sample_values(values, other).values()))
    if not len(vector):
        return None
    draws = np.random.default_rng(seed).choice(vector, size=(n, len(vector)), replace=True).mean(axis=1)
    return interval(vector.mean(), draws, len(vector))


def clustered(values, channels, other=None, n=20000, seed=0):
    """Resample whole channels, keeping all member streams together in both members of a comparison."""
    groups = defaultdict(list)
    for video, value in sample_values(values, other).items():
        groups[channels[video]].append(value)
    if not groups:
        return {}
    ordered = [groups[channel] for channel in sorted(groups)]
    size = np.array([len(group) for group in ordered])
    means = np.array([np.mean(group) for group in ordered])
    idx = np.random.default_rng(seed).integers(len(size), size=(n, len(size)))
    result = {}
    for name, weights in (("channel_bootstrap", size), ("channel_macro", np.ones_like(size)),
                          ("sqrt_channel", np.sqrt(size))):
        draws = (means * weights)[idx].sum(axis=1) / weights[idx].sum(axis=1)
        result[name] = interval(np.average(means, weights=weights), draws, len(size))
    return result


def summarize(table, picks, channels, item_channels, ref=None, ref_pick=None):
    out = {}
    metrics = list(METRICS)
    if picks:
        metrics.append("pick4")
        if all("pick4_by_stream" in row for row in table.values()):
            metrics.append("pick4_by_stream")
    for metric in metrics:
        if metric == "pick4":
            vals, other, groups = picks, ref_pick, item_channels
        else:
            vals = {v: r[metric] for v, r in table.items()}
            other = {v: r[metric] for v, r in ref.items()} if ref is not None else None
            groups = channels
        out[metric] = boot(vals, other)
        if groups and all(groups.get(k) for k in vals):
            for key, ci in clustered(vals, groups, other).items():
                out.setdefault(key, {})[metric] = ci
    return out


def expected_slates(folder):
    index = json.loads((folder / "streams.json").read_text(encoding="utf-8"))
    for video, meta in index.items():
        if meta.get("channel_id"):
            meta["channel"] = hashlib.sha256(meta["channel_id"].encode()).hexdigest()[:16]
        with (folder / f"{video}.jsonl").open(encoding="utf-8") as source:
            rows = [json.loads(line) for line in source if line.strip()]
        meta["labels"] = {r["start"]: r["laughs"] for r in rows}
        if len(rows) != 16 or len(meta["labels"]) != 16:
            raise ValueError(f"Expected exactly 16 source moments in {video}")
    return index


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scout", nargs="+", required=True)
    ap.add_argument("--items", help="the 4-way eval items, for pick4")
    ap.add_argument("--moments", type=Path, help="verify every expected stream, start and laugh label")
    ap.add_argument("--out")
    a = ap.parse_args()
    items = ([json.loads(x) for x in Path(a.items).read_text(encoding="utf-8").splitlines() if x.strip()]
             if a.items else [])
    paths = [Path(p) for p in a.scout]
    counts = Counter(p.stem for p in paths)
    names = [p.stem if counts[p.stem] == 1 else f"{p.parent.name}/{p.stem}" for p in paths]
    if len(set(names)) != len(names):
        raise ValueError("Score file names cannot be distinguished")
    runs = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    expected = expected_slates(a.moments) if a.moments else None
    if expected is None:
        expected = {v: {"labels": dict(zip(s["starts"], s["laughs"], strict=True))}
                    for v, s in runs[0]["streams"].items()}
    item_groups = {it["video"]: it.get("channel_id") or it.get("channel") for it in items}
    channels = {}
    for v, meta in expected.items():
        reported = {s["channel"] for run in runs if (s := run["streams"].get(v)) and s.get("channel")}
        if meta.get("channel"):
            reported.add(meta["channel"])
        if len(reported) > 1:
            raise ValueError(f"Paired runs or source slates disagree on the channel for {v}")
        channels[v] = next(iter(reported), item_groups.get(v))
    report = {"note": "Intervals are [mean, 95% percentile CI low, high, n]. Clustered intervals count channels.",
              "reference": names[0], "runs": {}}
    ref = ref_pick = None
    for name, run in zip(names, runs, strict=True):
        table = per_stream(run, expected)
        picks = pick4(run, items)
        if items:
            by_stream = defaultdict(list)
            for item in items:
                by_stream[item["video"]].append(picks[item["id"]])
            for video, row in table.items():
                values = by_stream[video]
                row["pick4_by_stream"] = math.fsum(values) / len(values) if values else None
        item_channels = {it["id"]: channels[it["video"]] for it in items}
        row = summarize(table, picks, channels, item_channels)
        row["clear_pairs_total"] = sum(table[v]["pair_n"] for v in table)
        if ref is not None:
            row["diff_vs_ref"] = summarize(table, picks, channels, item_channels, ref, ref_pick)
        else:
            ref, ref_pick = table, picks
        report["runs"][name] = row
    text = json.dumps(report, indent=1)
    print(text)  # noqa: T201
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
