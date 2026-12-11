"""Score a hosted model on the Kairos ranking benchmark through OpenRouter, as a reference point.

    python kairos/api_rank.py --model qwen/qwen4-max --moments data/kairos/v3/scout [--effort off] [--out rank.json]

For each held-out stream, one prompt holds its 16 busy moments under opaque IDs (m01-m16), in a seeded random order,
with no times, counts or channel name. The model scores each 0-100 for how hard the stream's chat laughed. The answer
is mapped back to the moments and written in the scout format, so kairos/rank_metrics.py scores it. The key is read
as in kairos/api_eval.py and never printed. Decoding is temperature 0.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kairos.api_eval import ask  # noqa: E402

HEAD = ("Here are 16 moments from the same past live stream. Each moment is 90 seconds: what was said and heard, with "
        "sounds in brackets, (loud) for a line said much louder, [pause] for silences, and S1/S2/... for different "
        "speakers. The stream's live chat reacted to every one of them, some with far more laughter than others.\n\n"
        "Score each moment from 0 to 100 for how hard the stream's chat laughed during it, relative to the other "
        "moments of this stream: near 100 for the moment chat laughed at hardest, near 0 for the least. Use the whole "
        "range. Answer with one JSON object that maps every moment ID to its score, e.g. {\"m01\": 35, \"m02\": 80, "
        "...}, covering all 16 IDs.\n")


def prompt(moments: list[dict], language: str, seed: str) -> tuple[str, list[int]]:
    perm = random.Random(seed).sample(range(len(moments)), len(moments))
    parts = [HEAD, f"Language of the stream: {language.split('-')[0]}\n"]
    for slot, i in enumerate(perm, 1):
        parts.append(f"\nMoment m{slot:02d}:\n{moments[i]['nuance_text'].strip()}\n")
    return "".join(parts), perm


def parse(text: str, n: int) -> list[float] | None:
    m = re.findall(r"\{[^{}]*\}", text or "")
    for block in reversed(m):
        try:
            d = json.loads(block)
        except json.JSONDecodeError:
            continue
        ids = [f"m{k:02d}" for k in range(1, n + 1)]
        if all(i in d for i in ids):
            try:
                return [float(d[i]) for i in ids]
            except (TypeError, ValueError):
                return None
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--moments", required=True, help="a scout folder: streams.json and one {video}.jsonl per stream")
    ap.add_argument("--effort", default="off")
    ap.add_argument("--max-tokens", type=int, default=12000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    folder = Path(a.moments)
    streams = json.loads((folder / "streams.json").read_text(encoding="utf-8"))
    effort = None if a.effort == "none" else a.effort

    def one(video: str) -> tuple[str, dict]:
        moments = sorted((json.loads(x) for x in (folder / f"{video}.jsonl").read_text(encoding="utf-8").splitlines()
                          if x.strip()), key=lambda m: m["start"])
        text, perm = prompt(moments, streams[video].get("language", "en"), f"kairos-api-rank:{a.seed}:{video}")
        r = ask(a.model, text, effort, a.max_tokens)
        slot_scores = parse(r["text"], len(moments))
        row = {"starts": [m["start"] for m in moments], "laughs": [m["laughs"] for m in moments],
               "cost": r["cost"], **({"error": r["error"]} if "error" in r else {})}
        if slot_scores is None:
            row["scores"] = None
            row["raw"] = (r["text"] or "")[-300:]
        else:
            scores = [0.0] * len(moments)
            for slot, i in enumerate(perm):
                scores[i] = slot_scores[slot]
            row["scores"] = scores
        return video, row

    with ThreadPoolExecutor(a.workers) as pool:
        rows = dict(pool.map(one, sorted(streams)))
    failed = [v for v, r in rows.items() if r["scores"] is None]
    out = {"summary": {"model": a.model, "via": "openrouter", "effort": effort, "max_tokens": a.max_tokens,
                       "streams": len(rows), "unparsed": len(failed),
                       "cost_usd": round(sum(r["cost"] for r in rows.values()), 4)},
           "streams": {v: r for v, r in rows.items() if r["scores"] is not None},
           "unparsed_streams": failed}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out["summary"]))


if __name__ == "__main__":
    main()
