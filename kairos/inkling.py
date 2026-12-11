"""Inkling's direct-answer chat format and the corresponding Kairos SFT rows."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

DATA_REVISION = "976c20e10c1b9358959804663ade5e6bfb4f0eda"
TRAIN = {
    "v4val": (1420, "b5cc4045c3245bf51722dcd32623a818e083d7ff18335f7218a2246e9d1ce4cd"),
    "v4": (2493, "d2fe8c7ccb815f6ca61114af38337b0ab8adc1f849b035da8be76b3c7711c2cc"),
}


def direct_tokenizer(model):
    from transformers import AutoTokenizer  # noqa: PLC0415

    tokenizer = AutoTokenizer.from_pretrained(model)
    # The release template ignores enable_thinking and add_generation_prompt. A completed text
    # answer has this exact two-token header, including when reasoning_effort is "none".
    tokenizer.chat_template = (
        "{%- set reasoning_effort = 'none' -%}" + tokenizer.get_chat_template()
        + "{%- if add_generation_prompt -%}<|message_model|><|content_text|>{%- endif -%}"
    )
    return tokenizer


def prepare_train(split, root):
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    source = Path(hf_hub_download("hocky/kairos-laugh", f"{split}/train/sft.jsonl",
                                   repo_type="dataset", revision=DATA_REVISION, token=False))
    expected_rows, expected_hash = TRAIN[split]
    with source.open("rb") as src:
        if hashlib.file_digest(src, "sha256").hexdigest() != expected_hash:
            raise ValueError(f"Kairos {split} training data failed SHA-256 verification")
    dest = root / split / "train" / "sft-inkling.jsonl"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=dest.parent, delete=False) as out:
        tmp = Path(out.name)
    try:
        with source.open(encoding="utf-8") as src, tmp.open("w", encoding="utf-8", newline="\n") as out:
            count = 0
            for line in src:
                row = json.loads(line)
                row["reasoning_effort"] = "none"
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                count += 1
        if count != expected_rows:
            raise ValueError(f"Expected {expected_rows} Kairos rows, found {count}")
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Add the native Inkling reasoning-effort field to the pinned SFT rows.")
    parser.add_argument("split", choices=TRAIN)
    args = parser.parse_args()
    sys.stdout.write(str(prepare_train(args.split, Path("/data/kairos"))) + "\n")
