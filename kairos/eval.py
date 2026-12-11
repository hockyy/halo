"""The one command that scores a model on Kairos: which of four moments of a live stream made chat laugh the most?

    python kairos/eval.py --model Qwen/Qwen3.5-9B [--adapter DIR] --items OUT/eval/items.jsonl \
        [--field nuance_text|asr_text] [--no-sheets] [--seed 0] [--temperature 0] [--out results.json]

Runs on the public Halo image with nothing installed and no API key: transformers loads the model (and a LoRA adapter
through peft), the prompt is kairos/prompt.py's, and the score is exact: the letter of the moment with the most chat
laughs, counted from the chat replay. Chance is 25%. Prints accuracy with a 95% Wilson interval, by language too, and
how often the model picks the decoy chat was busiest at (busy but not laughing). ``--temperature`` above 0 samples
with ``--seed``; at 0 decoding is greedy and every seed gives the same answers.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kairos.prompt import LETTERS, messages, parse_letter, text_prompt  # noqa: E402


def inkling_direct_tokenizer(model, revision=None):
    from transformers import AutoTokenizer  # noqa: PLC0415

    tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
    # The release template ignores enable_thinking and add_generation_prompt. A completed text
    # answer has this exact two-token header, including when reasoning_effort is "none".
    tokenizer.chat_template = (
        "{%- set reasoning_effort = 'none' -%}" + tokenizer.get_chat_template()
        + "{%- if add_generation_prompt -%}<|message_model|><|content_text|>{%- endif -%}"
    )
    return tokenizer


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def busiest_decoy(item: dict) -> str:
    """The letter of the decoy chat was busiest at: the moment that looks most like a laugh without being one."""
    decoys = [(c["messages"], LETTERS[i]) for i, c in enumerate(item["candidates"]) if LETTERS[i] != item["answer"]]
    return max(decoys)[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--items", required=True)
    ap.add_argument("--field", default="nuance_text")
    ap.add_argument("--no-sheets", action="store_true")
    ap.add_argument("--mode", default="direct")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-new", type=int, default=8)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out")
    a = ap.parse_args()

    import torch
    from transformers import (
        AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor, AutoTokenizer, set_seed,
    )

    set_seed(a.seed)
    items_path = Path(a.items)
    folder = items_path.parent
    items = [json.loads(x) for x in items_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    if a.limit:
        items = items[: a.limit]
    config = AutoConfig.from_pretrained(a.model)
    text_model = "CausalLM" in " ".join(config.architectures or [])
    model_cls = AutoModelForCausalLM if text_model else AutoModelForImageTextToText
    model = model_cls.from_pretrained(a.model, dtype=torch.bfloat16, device_map="auto")
    # Halo trains these composite models on a single text string. Gemma trims each separate content part.
    text_input = text_model or (a.no_sheets and config.model_type in {"gemma4", "mistral3"})
    if a.no_sheets and config.model_type == "inkling2_loop":
        proc = tok = inkling_direct_tokenizer(a.model)
        text_input = True
    elif text_input:
        proc = AutoTokenizer.from_pretrained(a.model)
        tok = proc
    else:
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
    gen_kw = {"max_new_tokens": a.max_new, "do_sample": a.temperature > 0}
    if a.temperature > 0:
        gen_kw["temperature"] = a.temperature

    results = []
    for i in range(0, len(items), a.batch):
        chunk = items[i: i + a.batch]
        convs = ([[{"role": "user", "content": text_prompt(it, a.field, a.mode)}] for it in chunk] if text_input
                 else [messages(it, folder, a.field, sheets, a.mode) for it in chunk])
        inp = proc.apply_chat_template(convs, tokenize=True, add_generation_prompt=True, return_dict=True,
                                       return_tensors="pt", padding=True, enable_thinking=False).to(model.device)
        with torch.no_grad():
            gen = model.generate(**inp, **gen_kw)
        for it, text in zip(chunk, proc.batch_decode(gen[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)):
            got = parse_letter(text)
            results.append({"id": it["id"], "language": it.get("language") or "?", "answer": it["answer"],
                            "got": got, "busiest_decoy": busiest_decoy(it), "text": text})
        print(f"  {min(i + a.batch, len(items))}/{len(items)}", file=sys.stderr)

    n = len(results)
    k = sum(r["got"] == r["answer"] for r in results)
    lo, hi = wilson(k, n)
    by_lang: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for r in results:
        by_lang[r["language"]][0] += r["got"] == r["answer"]
        by_lang[r["language"]][1] += 1
    summary = {
        "model": a.model, "adapter": a.adapter, "field": a.field, "sheets": sheets, "seed": a.seed,
        "temperature": a.temperature, "items": n, "accuracy": round(k / n, 4) if n else None,
        "ci95": [round(lo, 4), round(hi, 4)], "chance": 0.25,
        "by_language": {lang: round(c / t, 4) for lang, (c, t) in sorted(by_lang.items())},
        "picked_busiest_decoy": round(sum(r["got"] == r["busiest_decoy"] for r in results) / n, 4) if n else None,
        "unparsed": sum(r["got"] is None for r in results),
    }
    print(json.dumps(summary, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps({"summary": summary, "results": results}, ensure_ascii=False, indent=1),
                               encoding="utf-8")


if __name__ == "__main__":
    main()
