"""Both-order Kairos pair prompts and uncapped SFT exports from the registered development and full splits."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from kairos.pairs import eligible_pairs, item_index, load_moments, read_rows, write_rows
from kairos.prompt import text_prompt
from kairos.rank_input import moment_text, reward_turns


def pair_prompt(a, b):
    candidates = [{"nuance_text": moment_text(m)} for m in (a, b)]
    return text_prompt({"candidates": candidates}, pairwise=True)


def export(data):
    summary, indexes = {}, {}
    for name, source in (("dev", "export-v4val"), ("full", "export-v4")):
        index = item_index(data / source / "train")
        indexes[name] = {video: meta["channel"] for video, meta in index.items()}
        streams = load_moments(data / "build/moments", index)
        rows, counts, letters, identities, texts = [], Counter(), Counter(), set(), Counter()
        for video, moments in streams.items():
            for high, low, kind in eligible_pairs(moments):
                identities.add((video, high["start"], low["start"]))
                counts[kind] += 1
                texts[(reward_turns(high)[0]["content"], reward_turns(low)[0]["content"])] += 1
                for a, b, answer in ((high, low, "A"), (low, high, "B")):
                    rows.append({"prompt": [{"role": "user", "content": pair_prompt(a, b)},
                                            {"role": "assistant", "content": answer}]})
                    letters[answer] += 1
        reference = data / "rank" / name / "uncapped.jsonl"
        if reference.is_file():
            original = Counter((r["chosen"][0]["content"], r["rejected"][0]["content"]) for r in read_rows(reference))
            if texts != original:
                raise ValueError(f"Pair membership differs from the original A2 uncapped export in {name}")
        if letters != {"A": len(identities), "B": len(identities)} or len(identities) != sum(counts.values()):
            raise ValueError(f"Duplicate pairs or incorrect letter balance in {name}")
        output = data / "pairwise" / name / "sft.jsonl"
        write_rows(output, rows)
        summary[name] = {"streams": len(index), "channels": len({v["channel"] for v in index.values()}),
                         "pairs": len(identities), "pair_types": dict(counts), "rows": len(rows),
                         "letters": dict(letters), "sha256": hashlib.sha256(output.read_bytes()).hexdigest()}
    val = {v: meta["channel"] for v, meta in item_index(data / "export-v4val/val").items()}
    if (indexes["dev"] | val != indexes["full"] or indexes["dev"].keys() & val.keys()
            or set(indexes["dev"].values()) & set(val.values())):
        raise ValueError("Development and validation must partition full training by channel")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(export(args.data), indent=2))  # noqa: T201
