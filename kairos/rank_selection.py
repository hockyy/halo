"""Lock the development choices and report the registered, one-shot Kairos validation gate."""

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

from kairos.rank_input import ARMS
from kairos.rank_metrics import clustered, expected_slates, per_stream

BASELINES = ("scout-balanced", "rate")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def scored(path, expected, kind):
    run = read(path)
    if run["summary"]["scorer"] != kind or run["summary"]["seed"] != 0:
        raise ValueError(f"Unexpected scorer or seed at {path}")
    if any(stream["channel"] != expected[v]["channel"] for v, stream in run["streams"].items()):
        raise ValueError("Channel group does not match the source")
    return per_stream(run, expected)


def grouped(table, expected, metric):
    groups = defaultdict(list)
    for video in sorted(table):
        groups[expected[video]["channel"]].append(table[video][metric])
    if any(value is None for group in groups.values() for value in group):
        raise ValueError(f"Missing {metric} on a registered slate")
    return groups


def means(group_values):
    n = sum(len(group) for group in group_values.values())
    values = [math.fsum(group) / len(group) for group in group_values.values()]
    weights = [math.sqrt(len(group)) for group in group_values.values()]
    return {"stream": math.fsum(math.fsum(group) for group in group_values.values()) / n,
            "macro": math.fsum(values) / len(values),
            "sqrt": math.fsum(v * w for v, w in zip(values, weights, strict=True)) / math.fsum(weights)}


def lock_selection(root, rule):
    rank, results = root / "rank", root / "results-rank"
    expected = expected_slates(rank / "dev/moments")
    folds = read(rank / "dev/folds.json")
    if "RULE FINAL" not in rule.read_text(encoding="utf-8") or len({r["channel"] for r in expected.values()}) != 20:
        raise ValueError("The finalized rule and all 20 training channels are required")
    sources, arms, baselines = {}, {}, {}
    for arm in ARMS:
        held_out = {}
        for i, fold in enumerate(folds):
            directory = results / f"fold-{i}-{arm}"
            if read(directory / "row-count.json") != dict.fromkeys(("input", "trainer"), 1507 - len(fold["held_out_rows"])):
                raise ValueError("Incorrect post-preprocessing CV count")
            path = directory / "scores.json"
            table = scored(path, {v: expected[v] for v in fold["videos"]}, "rm")
            if table.keys() & held_out.keys():
                raise ValueError("A development stream was scored by more than one fold")
            held_out.update(table)
            sources[directory.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        if set(held_out) != set(expected):
            raise ValueError("Incomplete out-of-fold predictions")
        arms[arm] = means(grouped(held_out, expected, "pairs"))
    for name in BASELINES:
        path = results / f"dev-{name}" / "scores.json"
        baselines[name] = means(grouped(scored(path, expected, name), expected, "pairs"))
        sources[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    highest = max(x["macro"] for x in arms.values())
    tied = [a for a, x in arms.items() if x["macro"] == highest]
    lowest = min(ARMS[a] for a in tied)
    tied = [a for a in tied if ARMS[a] == lowest]
    if tied == ["c", "d"]:
        tied = ["d"]
    base = max(baselines, key=lambda name: baselines[name]["macro"])
    if len(tied) != 1 or baselines[BASELINES[0]]["macro"] == baselines[BASELINES[1]]["macro"]:
        raise ValueError("A development tie remains after the registered tie breakers")
    result = {"locked_at_utc": datetime.now(UTC).isoformat(), "arm": tied[0], "baseline": base, "arms": arms,
              "baselines": baselines, "n_channels": 20, "n_streams": len(expected), "source_sha256": sources,
              "rule_sha256": hashlib.sha256(rule.read_bytes()).hexdigest(),
              "rule_file_mtime_utc": datetime.fromtimestamp(rule.stat().st_mtime, tz=UTC).isoformat()}
    with (results / "selection.json").open("x", encoding="utf-8") as dest:
        json.dump(result, dest, indent=2)
        dest.write("\n")
    return result


def compare(ours, ref, expected):
    deltas = {v: {k: ours[v][k] - ref[v][k] for k in ("pairs", "ndcg3", "pair_right")} for v in ours}
    pairs = grouped(deltas, expected, "pairs")
    right = grouped(deltas, expected, "pair_right")
    ndcg = grouped(deltas, expected, "ndcg3")
    by_channel = {ch: {"n": len(vals), "pairs_delta": math.fsum(vals) / len(vals),
                       "right_delta": math.fsum(right[ch]), "ndcg3_delta": math.fsum(ndcg[ch]) / len(vals)}
                  for ch, vals in pairs.items()}
    return {"pairs": means(pairs), "ndcg3": means(ndcg), "wins": sum(r["right_delta"] > 0 for r in by_channel.values()),
            "by_channel": by_channel}


def ci_text(interval):
    return f"{interval[0]:.4f} [{interval[1]:.4f}, {interval[2]:.4f}]"


def registered_gate(diff, baseline):
    checks = {ref: {"weighted_pairs": d["pairs"]["sqrt"] >= 0.030, "positive_stream": d["pairs"]["stream"] > 0,
                    "positive_macro": d["pairs"]["macro"] > 0, "wins": d["wins"] >= 4} for ref, d in diff.items()}
    ndcg_ok = diff[baseline]["ndcg3"]["sqrt"] >= -0.025
    common = sum(all(d["by_channel"][ch]["right_delta"] > 0 for d in diff.values())
                 for ch in diff[baseline]["by_channel"])
    return checks, ndcg_ok, ndcg_ok and all(all(check.values()) for check in checks.values()), common


def gate_report(root):
    results = root / "results-rank"
    lock = read(results / "selection.json")
    expected = expected_slates(root / "rank/val")
    channels = {v: x["channel"] for v, x in expected.items()}
    if len(expected) != 32 or len(set(channels.values())) != 7:
        raise ValueError("The registered gate requires 32 streams and seven channels")
    names = {"ranker": "rm", "r1": "scout-balanced", "scout-balanced": "scout-balanced", "rate": "rate"}
    tables = {name: scored(results / f"val-{name}" / "scores.json", expected, scorer) for name, scorer in names.items()}
    ours, base = tables["ranker"], lock["baseline"]
    refs = (base, "r1")
    if sum(row["pair_n"] for row in ours.values()) != 1536:
        raise ValueError("Validation pair coverage differs")
    diff = {ref: compare(ours, tables[ref], expected) for ref in refs}
    checks, ndcg_ok, promoted, common = registered_gate(diff, base)
    groups = sorted(set(channels.values()))
    loco = {}
    for ch in groups:
        subset = {v: r for v, r in ours.items() if channels[v] != ch}
        loco[ch] = {r: compare(subset, tables[r], expected) for r in refs}
    cis, paired_cis = {}, {}
    for name, table in tables.items():
        cis[name] = {k: clustered({v: t[k] for v, t in table.items()}, channels)
                     for k in ("pairs", "ndcg3", "ndcg5", "yield3")}
    for name in refs:
        paired_cis[name] = {k: clustered({v: t[k] for v, t in ours.items()}, channels,
                                         {v: t[k] for v, t in tables[name].items()}) for k in cis["ranker"]}
    letter = read(results / "val-r1/letter.json")
    if len(letter["results"]) != 128:
        raise ValueError("R1 direct letter coverage differs")
    histogram = Counter(dict.fromkeys((*"ABCD", "unparsed"), 0))
    histogram.update(row["got"] or "unparsed" for row in letter["results"])
    correct = sum(row["got"] == row["answer"] for row in letter["results"])
    ledger = read(results / "costs.json")
    payload = {"selection": lock, "promoted": promoted, "checks": checks, "ndcg_veto_passed": ndcg_ok,
               "comparisons": diff, "both_wins": common, "leave_one_channel_out": loco, "intervals": cis,
               "paired_intervals": paired_cis, "r1_direct": {"summary": letter["summary"], "correct": correct,
                                                             "histogram": histogram},
               "costs": ledger}
    (results / "gate.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    outcome = "Promote to the three-seed refit under R4–R6." if promoted else "Keep the letter-SFT submission under R5."
    lines = ["# Kairos ranker validation", "", f"**{outcome}**", "",
             f"Arm **{lock['arm']}** and the **{base}** baseline were locked at {lock['locked_at_utc']} "
             "from 53 development streams across 20 channels. Validation used 32 streams, 512 moments, "
             "seven separate channels and 1,536 clear pairs.", "",
             "## Development selection", "",
             "| Arm or scorer | Learning rate | Margin | Channel-macro clear pairs | Stream-mean clear pairs |",
             "|---|---:|---|---:|---:|"]
    for name, vals in {**lock["arms"], **lock["baselines"]}.items():
        lr = f"{ARMS[name]:g}" if name in ARMS else "—"
        margin = ("0" if name == "d" else "(h − l) / stream max") if name in ARMS else "—"
        lines.append(f"| {name} | {lr} | {margin} | {vals['macro']:.5f} | {vals['stream']:.5f} |")
    lines.extend(["", "| Held-out fold | Streams | Training pairs retained | a | b | c | d |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    for i, fold in enumerate(read(root / "rank/dev/folds.json")):
        scores = [read(results / f"fold-{i}-{arm}/metrics.json")["runs"]["scores"]["channel_macro"]["pairs"][0]
                  for arm in ARMS]
        n_fit = read(results / f"fold-{i}-a/row-count.json")["trainer"]
        lines.append(f"| {i} | {len(fold['videos'])} | {n_fit} | " + " | ".join(f"{x:.4f}" for x in scores) + " |")
    lines.extend(["", "Each arm used four channel-disjoint folds. Each zero-shot scorer saw the same 53 streams. "
                  "Seven of 1,507 distinct development moment pairs have identical text on both sides. "
                  "A transcript-only scorer cannot distinguish those pairs. No exact language-and-transcript "
                  "input occurs in two of the development, validation and frozen splits.",
                  "", "## Validation", "", "Values are channel-macro means with 95% percentile intervals from "
                  "20,000 whole-channel bootstrap samples, seed 0.", "",
                  "| Run | Clear pairs | NDCG@3 | Yield@3 | NDCG@5 |",
                  "|---|---:|---:|---:|---:|"])
    for name in names:
        label = f"Ranker {lock['arm']}" if name == "ranker" else ("R1 reproduction, balanced" if name == "r1" else name)
        lines.append("| " + label + " | " + " | ".join(ci_text(cis[name][m]["channel_macro"])
                                                      for m in ("pairs", "ndcg3", "yield3", "ndcg5")) + " |")
    hist = ", ".join(f"{k} {histogram[k]}" for k in (*"ABCD", "unparsed"))
    lines.extend(["", f"On the direct four-way items, the reproduced H100 R1 scored {correct}/128 "
                  f"({letter['summary']['accuracy']:.3f}). Its letter picks were {hist}. The archived sweep R1 "
                  "scored 0.305 on these items. The reproduction is one draw from the recipe. In a separate "
                  "first-round letter recipe, identical seed-0 retrains spanned 0.211–0.429 on 161 frozen items, "
                  "including a run that picked B 120 times. [Direct R1 results](val-r1/letter.json)", "",
                  "## A5 promotion gate", "", "Differences are ranker minus comparator. Brackets give paired "
                  "channel-clustered 95% intervals.", "",
                  "| Comparator | Δ sqrt-weighted pairs ≥.030 | Δ stream pairs >0 | Δ macro pairs >0 | Wins ≥4/7 | "
                  "Δ sqrt-weighted NDCG@3 |", "|---|---:|---:|---:|---:|---:|"])
    for ref in refs:
        p = paired_cis[ref]
        lines.append(f"| {ref} | {ci_text(p['pairs']['sqrt_channel'])} | {ci_text(p['pairs']['channel_bootstrap'])} | "
                     f"{ci_text(p['pairs']['channel_macro'])} | {diff[ref]['wins']}/7 | "
                     f"{ci_text(p['ndcg3']['sqrt_channel'])} |")
    for ref in refs:
        lines.append("")
        lines.append(f"Against {ref}, " + ", ".join(f"{key.replace('_', ' ')} {'passed' if ok else 'failed'}"
                                                    for key, ok in checks[ref].items()) + ".")
    lines.extend(["", f"The NDCG@3 floor of −0.025 against {base} {'passed' if ndcg_ok else 'failed'}. "
                  f"The ranker beat both comparators on {common}/7 common channels. The registered gate checks "
                  "four wins independently for each comparator.", "", "## Seven paired channel deltas", "",
                  f"| Channel | Streams | Clear pairs | Δ accuracy vs {base} | Δ correct pairs vs {base} | "
                  "Δ accuracy vs R1 | Δ correct pairs vs R1 |", "|---|---:|---:|---:|---:|---:|---:|"])
    for ch in groups:
        b, r = (diff[ref]["by_channel"][ch] for ref in refs)
        n = sum(row["pair_n"] for v, row in ours.items() if channels[v] == ch)
        lines.append(f"| {ch} | {b['n']} | {n} | {b['pairs_delta']:+.4f} | {b['right_delta']:+g} | "
                     f"{r['pairs_delta']:+.4f} | {r['right_delta']:+g} |")
    lines.extend(["", "## Leave one channel out", "", "Each row recomputes the differences on six channels.", "",
                  "| Omitted | Comparator | Δ sqrt-weighted pairs | Δ stream pairs | Δ macro pairs | Wins / 6 | "
                  "Δ sqrt-weighted NDCG@3 |", "|---|---|---:|---:|---:|---:|---:|"])
    for ch in groups:
        for ref in refs:
            d = loco[ch][ref]
            lines.append(f"| {ch} | {ref} | {d['pairs']['sqrt']:+.4f} | {d['pairs']['stream']:+.4f} | "
                         f"{d['pairs']['macro']:+.4f} | {d['wins']} | {d['ndcg3']['sqrt']:+.4f} |")
    cv_cost = sum(j["usd"] for j in ledger["jobs"] if j["name"].startswith("kairos-rank-cv-"))
    billing = "Posted" if all(j.get("billing_source") for j in ledger["jobs"]) else "Estimated"
    total = ledger["gpu_usd"] + ledger["cpu_usd"]
    lines.extend(["", "## Cost and checks", "",
                  f"{billing} compute cost through Phase 2 was ${total:.4f} of the $25 budget, including "
                  f"${ledger['gpu_usd']:.4f} for GPUs and ${ledger['cpu_usd']:.4f} for CPU and host charges. "
                  f"The 16 cross-validation fits with held-out scoring cost ${cv_cost:.4f}. "
                  "Totals include failed starts. [Cost ledger](costs.json)", "",
                  "The smoke run exposed two Halo launcher constraints, recorded with its checks. The first Modal "
                  "R1 worker lacked the job module at import time. The replacement included it and trained the "
                  "registered recipe. One validation worker stopped before model loading because the Hub client "
                  "required a missing download header. Its replacement verified the same private runner by SHA-256 "
                  "and used the original development scorer. [Phase 1 checks](PHASE1.md)", "",
                  "The selection file records the rule hash and the hash of each of the 18 development score files. "
                  "[Selection lock](selection.json) · [Gate statistics](gate.json)"])
    (results / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"promoted": promoted, "checks": checks, "wins_against_both": common, "baseline_ndcg_ok": ndcg_ok}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("lock", "report"))
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--rule", type=Path)
    args = parser.parse_args()
    result = lock_selection(args.data, args.rule) if args.stage == "lock" else gate_report(args.data)
    print(json.dumps(result, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
