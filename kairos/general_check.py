"""A quick check that the Kairos adapter leaves the model's general skills alone, the kind of drop Halo's judges look
for: grade-school math (GSM8K), general knowledge (MMLU) and following format instructions. Run it on the base model
and on the adapter, and compare.

    python kairos/general_check.py --model M [--adapter A] [--n 100] [--batch 16] [--out general.json]

GSM8K and MMLU items are a fixed random sample of their test splits (seed 0), downloaded from the Hub. The instruction
part is 30 prompts (10 verifiable instructions x 3 topics), each checked by a rule. Greedy decoding throughout.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

TOPICS = ["Explain why the sky is blue.", "Give advice for a first job interview.", "Describe how a bicycle works."]
INSTRUCTIONS = [
    ("bullets3", "Answer in exactly 3 bullet points, each line starting with '- ', and nothing else.",
     lambda t: sum(1 for x in t.splitlines() if x.strip().startswith(("- ", "* "))) == 3),
    ("lowercase", "Respond only in lowercase letters; no capital letters at all.",
     lambda t: t == t.lower() and any(c.isalpha() for c in t)),
    ("json", "Respond with only a JSON object with the keys \"name\" and \"reason\", and nothing else.",
     lambda t: _json_keys(t, {"name", "reason"})),
    ("min120", "Your answer must be at least 120 words long.", lambda t: len(t.split()) >= 120),
    ("endphrase", "End your response with the exact phrase \"That is all.\"", lambda t: t.rstrip().endswith("That is all.")),
    ("nocomma", "Do not use any commas in your response.", lambda t: "," not in t and len(t.split()) > 3),
    ("twoparas", "Write exactly two paragraphs separated by a blank line.",
     lambda t: len([p for p in re.split(r"\n\s*\n", t.strip()) if p.strip()]) == 2),
    ("banana", "Include the word 'banana' at least twice.", lambda t: t.lower().count("banana") >= 2),
    ("under20", "Answer in fewer than 20 words.", lambda t: 0 < len(t.split()) < 20),
    ("quoted", "Wrap your entire response in double quotation marks.",
     lambda t: len(t.strip()) > 2 and t.strip()[0] in "\"“" and t.strip()[-1] in "\"”"),
]


def _json_keys(t: str, keys: set) -> bool:
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t.strip())
    try:
        d = json.loads(t)
    except Exception:
        return False
    return isinstance(d, dict) and keys <= set(d)


def last_number(t: str) -> str | None:
    m = re.search(r"Answer:\s*\$?(-?[\d,]*\.?\d+)", t)
    nums = [m.group(1)] if m else re.findall(r"-?\d[\d,]*\.?\d*", t)
    if not nums:
        return None
    x = nums[-1].replace(",", "").rstrip(".")
    try:
        return str(float(x)).rstrip("0").rstrip(".")
    except ValueError:
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--out")
    a = ap.parse_args()

    import torch
    from datasets import load_dataset
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

    text_model = "CausalLM" in " ".join(AutoConfig.from_pretrained(a.model).architectures or [])
    if text_model:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="auto")
        proc = tok = AutoTokenizer.from_pretrained(a.model)
    else:
        model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, device_map="auto")
        if model.config.model_type == "inkling2_loop":
            sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
            from kairos.eval import inkling_direct_tokenizer  # noqa: PLC0415

            proc = tok = inkling_direct_tokenizer(a.model)
            text_model = True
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

    def generate(prompts: list[str], max_new: int) -> list[str]:
        outs = []
        for i in range(0, len(prompts), a.batch):
            chunk = prompts[i: i + a.batch]
            convs = [[{"role": "user", "content": p if text_model else [{"type": "text", "text": p}]}] for p in chunk]
            inp = proc.apply_chat_template(convs, tokenize=True, add_generation_prompt=True, return_dict=True,
                                           return_tensors="pt", padding=True, enable_thinking=False).to(model.device)
            with torch.no_grad():
                gen = model.generate(**inp, max_new_tokens=max_new, do_sample=False)
            outs += proc.batch_decode(gen[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)
            print(f"  {min(i + a.batch, len(prompts))}/{len(prompts)}", file=sys.stderr)
        return [o.strip() for o in outs]

    rng = random.Random(0)
    gsm = load_dataset("openai/gsm8k", "main", split="test")
    gsm = [gsm[i] for i in rng.sample(range(len(gsm)), a.n)]
    gsm_out = generate([f"{q['question']}\nSolve it step by step, then give the final answer on the last line as "
                        f"'Answer: <number>'." for q in gsm], 512)
    gsm_ok = [last_number(o) == last_number("Answer: " + q["answer"].split("####")[-1].strip())
              for q, o in zip(gsm, gsm_out)]

    mmlu = load_dataset("cais/mmlu", "all", split="test")
    mmlu = [mmlu[i] for i in rng.sample(range(len(mmlu)), a.n)]
    mmlu_out = generate([q["question"] + "\n" + "\n".join(f"{'ABCD'[k]}. {c}" for k, c in enumerate(q["choices"]))
                         + "\nAnswer with the letter only." for q in mmlu], 8)
    mmlu_ok = [bool(re.match(r"\W*([ABCD])\b", o)) and re.match(r"\W*([ABCD])\b", o).group(1) == "ABCD"[q["answer"]]
               for q, o in zip(mmlu, mmlu_out)]

    instr = [(name, topic + " " + rule, check) for name, rule, check in INSTRUCTIONS for topic in TOPICS]
    instr_out = generate([p for _, p, _ in instr], 512)
    instr_ok = [bool(check(o)) for (_, _, check), o in zip(instr, instr_out)]

    summary = {
        "model": a.model, "adapter": a.adapter,
        "gsm8k": round(sum(gsm_ok) / len(gsm_ok), 4), "mmlu": round(sum(mmlu_ok) / len(mmlu_ok), 4),
        "instructions": round(sum(instr_ok) / len(instr_ok), 4),
        "instructions_by_rule": {name: sum(ok for (n, _, _), ok in zip(instr, instr_ok) if n == name)
                                 for name, _, _ in INSTRUCTIONS},
        "mean_words_gsm8k": round(sum(len(o.split()) for o in gsm_out) / len(gsm_out), 1),
        "n": {"gsm8k": len(gsm_ok), "mmlu": len(mmlu_ok), "instructions": len(instr_ok)},
    }
    print(json.dumps(summary, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps({"summary": summary, "gsm8k": gsm_out[:20], "instructions": instr_out},
                                          ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
