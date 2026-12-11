"""Post hoc analysis of the four fixed orderings in the frozen Kairos scout."""

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

from kairos.rank_input import balanced_groups
from kairos.rank_metrics import clustered, pick4, stream_ranking

ROTATIONS = tuple(range(4))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8")


def rotation_scores(groups, logits):
    raw = np.asarray(logits, dtype=np.float32)
    if raw.shape != (80, 4) or not np.isfinite(raw).all():
        raise ValueError("Expected 80 finite rows of A–D logits")
    centered = raw - raw.mean(axis=1, keepdims=True)
    cells = [[[] for _ in range(16)] for _ in ROTATIONS]
    for i, (group, row) in enumerate(zip(groups, centered, strict=True)):
        for moment, value in zip(group, row, strict=True):
            cells[i % 4][moment].append(float(value))
    if any(len(values) != 5 for rot in cells for values in rot):
        raise ValueError("Each moment must have five scores per fixed rotation")
    one = [[math.fsum(x) / 5 for x in rot] for rot in cells]
    four = [math.fsum(v for rot in cells for v in rot[moment]) / 20 for moment in range(16)]
    return one, four


def profile(slates, items):
    result = {m: {} for m in ("pairs", "ndcg3", "pick4", "items")}
    for video, slate in slates.items():
        stats = stream_ranking(slate["scores"], slate["laughs"])
        for m in ("pairs", "ndcg3"):
            if stats[m] is None:
                raise ValueError(f"Undefined {m} on {video}")
            result[m][video] = stats[m]
    result["items"] = pick4({"streams": slates}, items)
    per_video = defaultdict(list)
    for item in items:
        per_video[item["video"]].append(result["items"][item["id"]])
    if per_video.keys() != slates.keys():
        raise ValueError("Quartets do not cover all frozen streams")
    result["pick4"] = {v: statistics.mean(vals) for v, vals in per_video.items()}
    return result


def difference(a, b):
    return {m: {i: v - b[m][i] for i, v in values.items()} for m, values in a.items()}


def rotation_summary(profiles, channels, item_channels):
    """Bootstrap each fixed rotation and their average. The experimental clusters are channels."""
    avg = {m: {i: statistics.mean(p[m][i] for p in profiles) for i in values}
           for m, values in profiles[0].items()}
    estimates = []
    points = defaultdict(list)
    for r, p in enumerate([*profiles, avg]):
        row = {}
        for m, vals in p.items():
            groups = item_channels if m == "items" else channels
            stats = clustered(vals, groups)
            names = ("item_pooled_pick4", "item_channel_macro_pick4") if m == "items" else (f"stream_{m}", f"macro_{m}")
            grouped = defaultdict(list)
            for i, value in vals.items():
                grouped[groups[i]].append(value)
            for key, interval, point in zip(names, (stats["channel_bootstrap"], stats["channel_macro"]),
                                            (statistics.mean(vals.values()),
                                             statistics.mean(statistics.mean(x) for x in grouped.values())), strict=True):
                row[key] = interval
                if r < 4:
                    points[key].append(point)
        estimates.append(row)
    spread = {k: {"min": min(xs), "max": max(xs), "sample_sd": statistics.stdev(xs)} for k, xs in points.items()}
    return {"by_rotation": estimates[:4], "mean": estimates[4], "spread": spread}


def analyze(root):
    frozen = root / "results-rank/frozen-scout"
    folder = root / "results-rank/efficiency"
    inputs = read(frozen / "inputs.json")
    original_report = read(frozen / "comparison.json")
    provenance = read(folder / "capture-provenance.json")
    index = read(root / "rank/eval/streams.json")
    channels = {v: s["channel"] for v, s in index.items()}
    items = [json.loads(x) for x in (root / "export-v3/eval/items.jsonl").read_text(encoding="utf-8").splitlines() if x]
    item_channels = {it["id"]: channels[it["video"]] for it in items}
    if (len(index), len(set(channels.values())), len(item_channels)) != (46, 18, 161):
        raise ValueError("Incomplete frozen evaluation")
    analysis = {"post_hoc": True, "method": read(folder / "analysis-plan.json"), "n_channels": 18, "n_streams": 46,
                "n_items": 161, "interval_order": ["estimate", "95% low", "95% high", "channels"],
                "runs": {}, "comparisons": {}}
    ones, fours = {}, {}
    for name, (model, adapter, revision) in inputs["runs"].items():
        raw = read(folder / "raw" / f"{name}.json")
        original = read(frozen / name / "scores.json")
        if (raw["model"], raw["adapter"], raw["adapter_revision"], raw["seed"]) != (model, adapter, revision, 0):
            raise ValueError("Replay metadata mismatch")
        if raw["streams"].keys() != index.keys() or original["streams"].keys() != index.keys():
            raise ValueError(f"Missing streams at {name}")
        single, replay = [{} for _ in ROTATIONS], {}
        scored, errors, exact_streams = {}, [], 0
        for video, v in raw["streams"].items():
            slate = original["streams"][video]
            groups = [tuple(g) for g in v["groups"]]
            if groups != balanced_groups(video, 0) or v["starts"] != slate["starts"]:
                raise ValueError(f"Ordering or starts differ for {name} {video}")
            one, four = rotation_scores(groups, v["letter_logits"])
            for r in ROTATIONS:
                single[r][video] = dict(slate, scores=one[r])
            replay[video] = dict(slate, scores=four)
            scored[video] = {"starts": slate["starts"], "scores_by_rotation": one, "four_rotation_replay": four}
            errs = [abs(a - b) for a, b in zip(slate["scores"], four, strict=True)]
            errors.extend(errs)
            exact_streams += int(max(errs) == 0)
        ones[name] = [profile(s, items) for s in single]
        fours[name] = profile(original["streams"], items)
        replay_delta = difference(profile(replay, items), fours[name])
        audit = {"exact_moments": errors.count(0.0), "exact_streams": exact_streams,
                 "max_absolute_score_error": max(errors), "mean_absolute_score_error": statistics.mean(errors),
                 "changed_items": sum(x != 0 for x in replay_delta["items"].values()),
                 "changed_streams_by_metric": {m: sum(x != 0 for x in vals.values())
                                               for m, vals in replay_delta.items() if m != "items"}}
        absolute = rotation_summary(ones[name], channels, item_channels)
        analysis["runs"][name] = {"display_name": original_report["runs"][name]["display_name"],
                                  "base": original_report["runs"][name]["base"], "absolute": absolute,
                                  "reconstruction": audit, "capture_hardware": provenance[name]}
        dest = folder / name
        dest.mkdir(exist_ok=True)
        write(dest / "logits.json", {**raw, "post_hoc": True, "model_revision": original["summary"]["model_revision"],
                                     "letter_order": "ABCD", "row_order": "4 cyclic rotations per affine quad, r=0,1,2,3",
                                     "capture_hardware": provenance[name],
                                     "group_indices": "Zero-based indices into the stream's sorted starts."})
        write(dest / "rotations.json", {"post_hoc": True, "run": name, "streams": scored, "absolute": absolute,
                                        "four_rotation_reconstruction": audit})
    for name, single in ones.items():
        base = analysis["runs"][name]["base"]
        comparisons = {"base_one_vs_base_four" if name == base else "adapter_one_vs_base_four": [fours[base]] * 4}
        if name != base:
            comparisons["adapter_one_vs_base_one"] = ones[base]
        for kind, ref in comparisons.items():
            paired = [difference(a, b) for a, b in zip(single, ref, strict=True)]
            analysis["comparisons"].setdefault(kind, {})[name] = rotation_summary(paired, channels, item_channels)
    write(folder / "comparison.json", analysis)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    analyze(parser.parse_args().data)
