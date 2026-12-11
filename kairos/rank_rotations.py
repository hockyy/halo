"""Capture the four raw answer logits for each of the 80 frozen scout prompts per stream."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoTokenizer, set_seed

from kairos.rank_eval import EVAL_MODELS, Scorer, balanced_prompts, tokenize_chats

BATCH = 8


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8")
    tmp.replace(path)


def prepare(model, moments_dir, output):
    revision = EVAL_MODELS[model]
    tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    symbols = [tokenizer.encode(c, add_special_tokens=False) for c in "ABCD"]
    if any(len(x) != 1 for x in symbols) or len({x[0] for x in symbols}) != 4:
        raise ValueError("The four answer letters need distinct first tokens")
    metadata = {"model": model, "revision": revision, "seed": 0, "batch": BATCH,
                "letter_ids": [x[0] for x in symbols], "streams": {}}
    output.mkdir(parents=True, exist_ok=True)
    for video in sorted(read(moments_dir / "streams.json")):
        rows = [json.loads(s) for s in (moments_dir / f"{video}.jsonl").read_text(encoding="utf-8").splitlines() if s]
        moments = sorted(rows, key=lambda x: x["start"])
        if len(moments) != 16 or len({m["start"] for m in moments}) != 16:
            raise ValueError(f"Incomplete source slate at {video}")
        groups, prompts = balanced_prompts(moments, video, 0)
        arrays = {}
        for i in range(0, len(prompts), BATCH):
            chats = [[{"role": "user", "content": prompt}] for prompt in prompts[i:i + BATCH]]
            inputs = tokenize_chats(tokenizer, chats, True)
            for field, tensor in inputs.items():
                arrays[f"{i}_{field}"] = tensor.numpy().astype(np.int32)
        np.savez(output / f"{video}.npz", **arrays)
        metadata["streams"][video] = {"starts": [m["start"] for m in moments], "groups": groups}
    write(output / "manifest.json", metadata)


@torch.inference_mode()
def capture_stream(scorer, arrays, letter_ids):
    rows = []
    for i in range(0, 80, BATCH):
        prefix = f"{i}_"
        inputs = {k[len(prefix):]: torch.as_tensor(arrays[k], dtype=torch.long, device=scorer.device)
                  for k in arrays if k.startswith(prefix)}
        logits = scorer.first_token_logits(inputs).index_select(1, letter_ids)
        rows.append(logits.cpu())
    values = torch.cat(rows)
    if values.shape != (80, 4) or not torch.isfinite(values).all():
        raise ValueError("Expected 80 finite rows of four letter logits")
    return values.tolist()


def replay(cache, runs, output):
    meta = read(cache / "manifest.json")
    model = meta["model"]
    if meta["revision"] != EVAL_MODELS[model] or meta["seed"] != 0 or meta["batch"] != BATCH:
        raise ValueError("Token cache revision, seed or batch differs from the frozen scorer")
    set_seed(0)
    scorer = Scorer(model, None, "scout-balanced", BATCH)
    letter_ids = torch.tensor(meta["letter_ids"], device=scorer.device)
    for name, (base, adapter, revision) in runs.items():
        if base != model:
            raise ValueError(f"Token cache mismatch for {name}")
        dest = output / name
        dest.mkdir(parents=True, exist_ok=True)
        remaining = [v for v in sorted(meta["streams"]) if not (dest / f"{v}.json").exists()]
        if not remaining:
            continue
        if adapter:
            if isinstance(scorer.model, PeftModel):
                scorer.model.load_adapter(adapter, adapter_name=name, revision=revision)
                scorer.model.set_adapter(name)
            else:
                scorer.model = PeftModel.from_pretrained(scorer.model, adapter, adapter_name=name, revision=revision)
            scorer.model.eval()
        elif isinstance(scorer.model, PeftModel):
            raise ValueError("List the unadapted base first")
        for video in remaining:
            with np.load(cache / f"{video}.npz", allow_pickle=False) as arrays:
                logits = capture_stream(scorer, arrays, letter_ids)
            write(dest / f"{video}.json", {**meta["streams"][video], "letter_logits": logits})
            print(f"{name} {video}", flush=True)  # noqa: T201


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="stage", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--model", required=True, choices=EVAL_MODELS)
    prep.add_argument("--moments", required=True, type=Path)
    prep.add_argument("--out", required=True, type=Path)
    run = sub.add_parser("replay")
    run.add_argument("--cache", required=True, type=Path)
    run.add_argument("--runs", required=True, type=Path, help="Ordered mapping of run names to base, adapter, revision")
    run.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    if args.stage == "prepare":
        prepare(args.model, args.moments, args.out)
    else:
        replay(args.cache, read(args.runs), args.out)


if __name__ == "__main__":
    main()
