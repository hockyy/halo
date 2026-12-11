"""Lock each zero-shot comparator, then evaluate P5 once against the frozen baseline choice."""

import argparse
import hashlib
import json
import math
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

from kairos.rank_metrics import clustered, expected_slates, opponent_means, per_stream, pick4
from kairos.rank_selection import compare, grouped, means, registered_gate

BASES = ("pairwise", "scout-balanced")


def load_score(path, expected, scorer, items):
    raw = json.loads(path.read_bytes())
    if raw["summary"]["scorer"] != scorer or raw["summary"]["seed"] != 0:
        raise ValueError(f"Wrong method or seed at {path}")
    table = per_stream(raw, expected)
    if sum(r["pair_n"] for r in table.values()) != 1536:
        raise ValueError("The validation split contains 1,536 clear pairs")
    for video, stream in raw["streams"].items():
        if stream["channel"] != expected[video]["channel"]:
            raise ValueError(f"Mismatched channel for {video}")
        if scorer == "pairwise":
            matrix = stream["pairwise_win_probabilities"]
            if (stream["prompts"] != 240 or len(matrix) != 16 or any(len(row) != 16 for row in matrix)
                    or any(matrix[i][i] != 0.5 for i in range(16))
                    or any(not (0 <= x <= 1 and abs(x + matrix[j][i] - 1) < 1e-14)
                           for i, row in enumerate(matrix) for j, x in enumerate(row))
                    or opponent_means(matrix, range(16)) != stream["scores"]):
                raise ValueError(f"Invalid round-robin matrix for {video}")
    picks = pick4(raw, items)
    if len(picks) != 128:
        raise ValueError("The validation split contains 128 four-way items")
    by_stream = defaultdict(list)
    for item in items:
        by_stream[item["video"]].append(picks[item["id"]])
    for video, row in table.items():
        row["pick4"] = math.fsum(by_stream[video]) / len(by_stream[video])
    return table, picks


def write_once(path, record):
    with path.open("x", encoding="utf-8") as out:
        json.dump(record, out, indent=2, allow_nan=False)
        out.write("\n")


def evaluate(data, key, stage):
    out = data / "results-rank/pairwise" / key
    expected = expected_slates(data / "rank/val")
    channels = {v: row["channel"] for v, row in expected.items()}
    if len(expected) != 32 or len(set(channels.values())) != 7:
        raise ValueError("Expected 32 validation streams and seven channels")
    items = [json.loads(line) for line in (data / "export-v4val/val/items.jsonl").read_text(encoding="utf-8").splitlines()
             if line.strip()]
    ichannels = {it["id"]: channels[it["video"]] for it in items}
    paths = {s: out / "base" / s / "scores.json" for s in BASES}
    b = {s: load_score(p, expected, s, items) for s, p in paths.items()}
    hashes = {s: hashlib.sha256(p.read_bytes()).hexdigest() for s, p in paths.items()}
    lock_path = out / "baseline-lock.json"
    if stage == "lock":
        primary = {s: means(grouped(table, expected, "pairs"))["sqrt"] for s, (table, _) in b.items()}
        chosen = [s for s in BASES if primary[s] == max(primary.values())]
        write_once(lock_path, {"locked_utc": datetime.now(UTC).isoformat(), "primary": primary,
                               "chosen": chosen, "base_score_sha256": hashes})
        return
    lock = json.loads(lock_path.read_bytes())
    if hashes != lock["base_score_sha256"]:
        raise ValueError("A baseline changed after its lock")
    trained = out / "fit/pairwise/scores.json"
    rows, picks = load_score(trained, expected, "pairwise", items)
    metrics = ("pairs", "ndcg3", "ndcg5", "yield3", "pick4")

    def intervals(table, pick, ref=None, refpick=None):
        cis = {}
        for met in metrics:
            vs = {v: row[met] for v, row in table.items()}
            base = {v: row[met] for v, row in ref.items()} if ref is not None else None
            cis[met] = clustered(vs, channels, base)
        cis["item_pick4"] = clustered(pick, ichannels, refpick)
        return cis

    results = {"model": key, "registered_rule_sha256": json.loads((out.parent / "plan.json").read_bytes())["registered_rule"],
               "applied_utc": datetime.now(UTC).isoformat(), "baseline_lock": lock,
               "trained_scores_sha256": hashlib.sha256(trained.read_bytes()).hexdigest(),
               "validation": {"streams": 32, "channels": 7, "moments": 512, "clear_pairs": 1536, "items": 128},
               "interval_order": ["estimate", "95% low", "95% high", "channels"],
               "bootstrap": "20,000 draws of whole channels, seed 0",
               "adapter": intervals(rows, picks), "references": {}}
    for ref, (table, bpicks) in b.items():
        d = compare(rows, table, expected)
        checks, ndcg, passed, _ = registered_gate({ref: d}, ref)
        leave_out = {ch: compare({v: r for v, r in rows.items() if channels[v] != ch}, table, expected)
                     for ch in sorted(set(channels.values()))}
        results["references"][ref] = {"base": intervals(table, bpicks), "diff": intervals(rows, picks, table, bpicks),
                                      "component_values": d, "checks": {**checks[ref], "ndcg_floor": ndcg},
                                      "all_components": passed, "leave_one_channel_out": leave_out}
    results["promoted"] = all(results["references"][s]["all_components"] for s in lock["chosen"])
    write_once(out / "gate.json", results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("lock", "gate"))
    cli.add_argument("key", choices=("qwen3-4b", "ministral3-8b"))
    cli.add_argument("--data", type=Path, required=True)
    args = cli.parse_args()
    evaluate(args.data, args.key, args.stage)
