"""Export Halo preference rows and the two 16-moment ranking splits.

    python -m kairos.pairs --data <kairos-data> --out <kairos-data>/rank
"""

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from transformers import AutoTokenizer

from kairos.rank_input import MODELS, reward_turns


def read_rows(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")


def group_metadata(row):
    # The group key is public so judges can reproduce channel-macro means without creator names.
    group = hashlib.sha256(row["channel_id"].encode()).hexdigest()[:16]
    return {"channel": group, "language": row.get("language")}


def item_index(path):
    streams = {}
    for row in read_rows(path / "items.jsonl"):
        video, meta = row["video"], group_metadata(row)
        if streams.setdefault(video, meta) != meta:
            raise ValueError(f"Inconsistent stream metadata for {video}")
    return streams


EMAIL = re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}")
HANDLE = re.compile(r"(?<!\w)@[\w.-]+")


def public_transcript(text):
    return HANDLE.sub("[handle]", EMAIL.sub("[email]", text)).strip()


def load_moments(root, index):
    streams = {}
    for video, meta in sorted(index.items()):
        rows = read_rows(root / f"{video}.jsonl")
        language = (meta["language"] or "").split("-")[0].lower()
        if not language:
            majority = Counter(row["scribe_language"] for row in rows).most_common(1)[0][0]
            language = {"eng": "en", "ind": "id", "msa": "ms"}[majority]
        if language not in {"en", "id", "ms"}:
            raise ValueError(f"Unexpected language {language} for {video}")
        meta["language"] = language
        moments = [
            {"start": row["start"], "laughs": row["laughs"], "channel": meta["channel"],
             "language": language,
             "nuance_text": public_transcript(row["nuance_text"])}
            for row in rows
        ]
        if len(moments) != 16 or len({r["start"] for r in moments}) != 16:
            raise ValueError(f"{video} must contain 16 distinct starts")
        if any(not r["nuance_text"] or not isinstance(r["laughs"], int) or r["laughs"] < 0 for r in moments):
            raise ValueError(f"Invalid transcript or laugh count for {video}")
        streams[video] = sorted(moments, key=lambda m: m["start"])
    return streams


def eligible_pairs(moments):
    """Unique within-stream clear pairs and additional top-three rivals, winner first."""
    third = sorted((m["laughs"] for m in moments), reverse=True)[2]
    for a, b in combinations(moments, 2):
        high, low = (a, b) if a["laughs"] >= b["laughs"] else (b, a)
        high_count, low_count = high["laughs"], low["laughs"]
        if high_count - low_count >= 5:
            if high_count >= 2 * low_count:
                yield high, low, "clear"
            elif high_count >= third and 4 * high_count >= 5 * low_count:
                yield high, low, "rival"


def training_pairs(streams):
    groups = defaultdict(dict)
    clear = rivals = 0
    for video, moments in streams.items():
        peak = max(m["laughs"] for m in moments)
        rival_rows, clear_rows = [], []
        groups[moments[0]["channel"]][video] = (rival_rows, clear_rows)
        for high, low, kind in eligible_pairs(moments):
            high_count, low_count = high["laughs"], low["laughs"]
            if kind == "clear":
                clear += 1
                pool = clear_rows
            else:
                rivals += 1
                pool = rival_rows
            pool.append({"chosen": reward_turns(high), "rejected": reward_turns(low),
                         "chat_template_kwargs": {"enable_thinking": False}, "margin": (high_count - low_count) / peak})
    return groups, clear, rivals


def cap_channel(channel, by_stream, limit=150):
    """Keep rival-only pairs first. Within each tier, fill the least represented available stream."""
    rng = random.Random(f"kairos-cap:0:{channel}")
    videos = sorted(by_stream)
    rng.shuffle(videos)
    selected, counts = [], Counter()
    for tier in (0, 1):
        pools = {v: list(by_stream[v][tier]) for v in videos}
        for pool in pools.values():
            rng.shuffle(pool)
        while len(selected) < limit and any(pools.values()):
            video = min((v for v in videos if pools[v]), key=lambda v: counts[v])
            selected.append(pools[video].pop())
            counts[video] += 1
    return selected


def write_moments(folder, index, streams):
    for video, moments in streams.items():
        write_rows(folder / f"{video}.jsonl", moments)
    (folder / "streams.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")


def check_lengths(all_rows):
    # TRL tokenizes the complete conversation on each side, then filters on the longer side.
    sides = {row[key][0]["content"] for row in all_rows for key in ("chosen", "rejected")}
    for model, revision in MODELS.items():
        tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
        ordered = sorted(sides)
        chats = [[{"role": "user", "content": text}, {"role": "assistant", "content": "Scored."}] for text in ordered]
        ids = tokenizer.apply_chat_template(chats, tokenize=True, return_dict=True, enable_thinking=False)["input_ids"]
        lengths = dict(zip(ordered, map(len, ids), strict=True))
        longest = max(lengths.values())
        combined = max(sum(lengths[row[k][0]["content"]] for k in ("chosen", "rejected")) for row in all_rows)
        print(f"{model}: longest training side {longest} tokens; longest pair total {combined} tokens")  # noqa: T201
        if longest > 4096:
            raise ValueError(f"{model} exceeds max_length=4096")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    indexes = {
        "dev": item_index(args.data / "export-v4val/train"),
        "full": item_index(args.data / "export-v4/train"),
        "val": item_index(args.data / "export-v4val/val"),
        "eval": {video: group_metadata(row) for video, row in
                 json.loads((args.data / "export-v3/scout/streams.json").read_text(encoding="utf-8")).items()},
    }
    if indexes["dev"] | indexes["val"] != indexes["full"]:
        raise ValueError("Development and validation must partition the full training set")
    for left, right in (("dev", "val"), ("full", "eval")):
        left_groups = {m["channel"] for m in indexes[left].values()}
        right_groups = {m["channel"] for m in indexes[right].values()}
        if indexes[left].keys() & indexes[right].keys() or left_groups & right_groups:
            raise ValueError(f"Stream or channel overlap between {left} and {right}")
    for split, index in indexes.items():
        streams = load_moments(args.data / "build/moments", index)
        summary = f"{split}: {len(index)} streams, {len({m['channel'] for m in index.values()})} channels"
        if split in ("dev", "full"):
            groups, clear, rivals = training_pairs(streams)
            all_rows, capped, owner = [], [], []
            for channel in sorted(groups):
                by_stream = groups[channel]
                for pair_types in by_stream.values():
                    for rows in pair_types:
                        all_rows.extend(rows)
                sample = cap_channel(channel, by_stream)
                capped.extend(sample)
                owner.extend([channel] * len(sample))
            if split == "full":
                check_lengths(all_rows)
            write_rows(args.out / split / "capped.jsonl", capped)
            write_rows(args.out / split / "uncapped.jsonl", all_rows)
            if split == "dev":
                write_moments(args.out / split / "moments", index, streams)
                # Sort on a seeded channel hash, then deal round-robin: exactly five channels in each fold.
                ordered = sorted(groups, key=lambda c: hashlib.sha256(f"0:{c}".encode()).digest())
                folds = []
                for i in range(4):
                    channels = ordered[i::4]
                    folds.append({"channels": channels,
                                  "videos": sorted(v for v, meta in index.items() if meta["channel"] in channels),
                                  "held_out_rows": [j for j, ch in enumerate(owner) if ch in channels]})
                (args.out / split / "folds.json").write_text(json.dumps(folds, indent=1) + "\n", encoding="utf-8")
            print(f"{summary}, {clear} clear + {rivals} rivals, {len(capped)} capped, {len(all_rows)} uncapped")  # noqa: T201
        else:
            write_moments(args.out / split, index, streams)
            print(f"{summary}, {sum(map(len, streams.values()))} moments")  # noqa: T201


if __name__ == "__main__":
    main()
