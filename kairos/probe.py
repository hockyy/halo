"""Score a local vision-language model on Kairos items (a quick probe; the submission's eval is kairos/eval.py).

    python -I kairos/probe.py --data DIR --model Qwen/Qwen3-VL-4B-Instruct --field nuance_text|asr_text [--no-sheets]

Prints accuracy with a 95% interval (chance 25%), and writes ``DIR/probe/{tag}.jsonl`` with every answer.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kairos.prompt import messages, parse_letter  # noqa: E402


def load_items(data: Path, need_sheets: bool, field: str) -> list[dict]:
    items = []
    for f in sorted((data / "items").glob("*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            it = json.loads(line)
            cs = it["candidates"]
            if need_sheets and not all(c.get("sheet") for c in cs):
                continue
            if field == "nuance_text" and not all("nuance_text" in c for c in cs):
                continue
            items.append(it)
    return items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    ap.add_argument("--field", default="nuance_text")
    ap.add_argument("--no-sheets", action="store_true")
    ap.add_argument("--mode", default="direct")
    ap.add_argument("--max-new", type=int, default=8)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    data = Path(a.data)
    sheets = not a.no_sheets
    items = load_items(data, sheets, a.field)
    if not items:
        print("no items", file=sys.stderr)
        return

    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda")
    proc = AutoProcessor.from_pretrained(a.model)
    tag = a.tag or f"{a.model.split('/')[-1]}-{a.field}-{'sheets' if sheets else 'text'}-{a.mode}"
    out_dir = data / "probe"
    out_dir.mkdir(exist_ok=True)
    right = 0
    with open(out_dir / f"{tag}.jsonl", "w", encoding="utf-8") as out:
        for it in items:
            msgs = messages(it, data, a.field, sheets, a.mode)
            inp = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True,
                                           return_tensors="pt", enable_thinking=False).to(model.device)
            with torch.no_grad():
                gen = model.generate(**inp, max_new_tokens=a.max_new, do_sample=False)
            text = proc.batch_decode(gen[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
            got = parse_letter(text)
            right += got == it["answer"]
            out.write(json.dumps({"id": it["id"], "answer": it["answer"], "got": got, "text": text,
                                  "tokens_in": int(inp["input_ids"].shape[1])}) + "\n")
    n = len(items)
    p = right / n
    half = 1.96 * math.sqrt(p * (1 - p) / n) if n else 0
    print(f"{tag}: {right}/{n} = {p:.3f} (95% CI {max(0, p - half):.3f}-{min(1, p + half):.3f}; chance 0.25)")


if __name__ == "__main__":
    main()
