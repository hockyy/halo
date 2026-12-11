"""Kairos as a clip scout: rank every moment of a held-out stream by how sure the model is that chat laughed at it, and
check that ranking against chat's own laugh counts.

    python kairos/scout.py --model M [--adapter A] --moments DIR [--field nuance_text] [--no-sheets]
        [--rounds 12] [--seed 0] [--batch 8] [--out scout.json]

DIR holds one ``{video}.jsonl`` per stream: its moments (the stream's busiest chat windows, each with its texts, its
contact sheet path relative to DIR, and chat's laugh count), plus ``streams.json`` with each stream's channel.

Each round shuffles a stream's moments into groups of four and asks the model the eval's question about each group
(kairos/prompt.py). The model's probabilities for A-D are read from the first answer token, and a moment's score is its
mean probability over the rounds, so where a moment sits in a group averages out. Per stream it reports:

- ``rho``: Spearman's correlation between the scores and the laugh counts;
- ``top1``: whether the top-scored moment is the one chat laughed at most (ties count);
- ``yield3``: the laughs of the model's top three moments over the laughs of chat's top three: the share of the best
  possible three clips' laughs a clip channel would get by cutting the model's three.

Random scores give rho 0, top1 1/n and yield3 about (mean laughs of a moment) / (mean of the top three). Decoding has no
sampling: every seed gives the same probabilities for the same groups; ``--seed`` only changes the grouping.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kairos.prompt import LETTERS, messages, text_prompt  # noqa: E402


def ranks(xs: list[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2
        i = j + 1
    return r


def spearman(a: list[float], b: list[float]) -> float:
    ra, rb = ranks(a), ranks(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    va = math.sqrt(sum((x - ma) ** 2 for x in ra))
    vb = math.sqrt(sum((y - mb) ** 2 for y in rb))
    return cov / (va * vb) if va and vb else 0.0


def stream_metrics(scores: list[float], laughs: list[int]) -> dict:
    by_score = sorted(range(len(scores)), key=lambda i: -scores[i])
    best3 = sorted(laughs, reverse=True)[:3]
    return {
        "rho": round(spearman(scores, [float(x) for x in laughs]), 4),
        "top1": int(laughs[by_score[0]] == max(laughs)),
        "yield3": round(sum(laughs[i] for i in by_score[:3]) / max(1, sum(best3)), 4),
        "random_top1": round(sum(1 for x in laughs if x == max(laughs)) / len(laughs), 4),
        "random_yield3": round(3 * (sum(laughs) / len(laughs)) / max(1, sum(best3)), 4),
    }


def mean_ci(xs: list[float]) -> list[float]:
    m = sum(xs) / len(xs)
    if len(xs) < 2:
        return [round(m, 4), round(m, 4), round(m, 4)]
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))
    h = 1.96 * sd / math.sqrt(len(xs))
    return [round(m, 4), round(m - h, 4), round(m + h, 4)]


def groups(n: int, rounds: int, rng: random.Random) -> list[list[int]]:
    out = []
    for _ in range(rounds):
        idx = list(range(n))
        rng.shuffle(idx)
        for g in range(0, n, 4):
            grp = idx[g: g + 4]
            if len(grp) < 4:  # top the last group up with other moments, which then count once more
                grp += rng.sample([i for i in range(n) if i not in grp], 4 - len(grp))
            out.append(grp)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--moments", required=True)
    ap.add_argument("--field", default="nuance_text")
    ap.add_argument("--no-sheets", action="store_true")
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="first N streams only (a smoke test)")
    ap.add_argument("--out")
    a = ap.parse_args()

    import torch
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

    folder = Path(a.moments)
    info = json.loads((folder / "streams.json").read_text(encoding="utf-8"))
    videos = sorted(info)[: a.limit or None]
    text_model = "CausalLM" in " ".join(AutoConfig.from_pretrained(a.model).architectures or [])
    if text_model:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="auto")
        proc = tok = AutoTokenizer.from_pretrained(a.model)
    else:
        model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, device_map="auto")
        proc = AutoProcessor.from_pretrained(a.model)
        tok = proc.tokenizer
    if a.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, a.adapter)
    model.eval()
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    sheets = not a.no_sheets and not text_model
    letter_ids = [tok.encode(x, add_special_tokens=False)[0] for x in LETTERS]

    per_stream = {}
    for v_i, video in enumerate(videos):
        moments = [json.loads(x) for x in (folder / f"{video}.jsonl").read_text(encoding="utf-8").splitlines()
                   if x.strip()]
        if len(moments) < 4:
            continue
        head = {"channel": info[video].get("channel")}
        rng = random.Random(f"kairos-scout:{a.seed}:{video}")  # a stream's groups don't depend on the others
        asks = [(grp, head | {"candidates": [moments[i] for i in grp]}) for grp in groups(len(moments), a.rounds, rng)]
        total = [0.0] * len(moments)
        seen = [0] * len(moments)
        for b in range(0, len(asks), a.batch):
            chunk = asks[b: b + a.batch]
            convs = ([[{"role": "user", "content": text_prompt(it, a.field)}] for _, it in chunk] if text_model
                     else [messages(it, folder, a.field, sheets) for _, it in chunk])
            inp = proc.apply_chat_template(convs, tokenize=True, add_generation_prompt=True, return_dict=True,
                                           return_tensors="pt", padding=True, enable_thinking=False).to(model.device)
            with torch.no_grad():
                logits = model(**inp).logits[:, -1, :]
            probs = torch.softmax(logits[:, letter_ids].float(), dim=-1).cpu().tolist()
            for (grp, _), p in zip(chunk, probs):
                for slot, i in enumerate(grp):
                    total[i] += p[slot]
                    seen[i] += 1
        scores = [t / max(1, s) for t, s in zip(total, seen)]
        laughs = [int(m["laughs"]) for m in moments]
        per_stream[video] = stream_metrics(scores, laughs) | {
            "language": info[video].get("language"), "moments": len(moments),
            "scores": [round(x, 4) for x in scores], "laughs": laughs, "starts": [m["start"] for m in moments]}
        print(f"  {v_i + 1}/{len(videos)} {video}: rho {per_stream[video]['rho']:+.2f} "
              f"top1 {per_stream[video]['top1']} yield3 {per_stream[video]['yield3']:.2f}", file=sys.stderr)

    rows = list(per_stream.values())
    summary = {
        "model": a.model, "adapter": a.adapter, "field": a.field, "sheets": sheets, "rounds": a.rounds, "seed": a.seed,
        "streams": len(rows), "moments": sum(r["moments"] for r in rows),
        "rho": mean_ci([r["rho"] for r in rows]),
        "top1": mean_ci([r["top1"] for r in rows]),
        "yield3": mean_ci([r["yield3"] for r in rows]),
        "random_top1": round(sum(r["random_top1"] for r in rows) / len(rows), 4),
        "random_yield3": round(sum(r["random_yield3"] for r in rows) / len(rows), 4),
        "note": "each metric is [mean over streams, 95% CI low, high]",
    }
    print(json.dumps(summary, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps({"summary": summary, "streams": per_stream}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
