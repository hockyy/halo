"""Run the registered development-only pairwise baselines or a single Halo fit on a private HF Job."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import requests
import yaml
from huggingface_hub import HfApi, hf_hub_url

HERE = Path(__file__).resolve().parent
PRIVATE = "hocky/kairos-work"
PUBLIC = "hocky/kairos-laugh"


def fingerprint(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def logged(command, log):
    with log.open("w", encoding="utf-8") as out:
        proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:
            out.write(line)
            if ("streams" in line or "Error" in line or "Num examples" in line or "optimization steps" in line
                    or "'epoch':" in line):
                print(line.rstrip()[-400:], flush=True)  # noqa: T201
        if proc.wait():
            raise subprocess.CalledProcessError(proc.returncode, command)


def train(key, model, pin, manifest, out):
    data_file = HERE.parent / "dev-sft.jsonl"
    url = hf_hub_url(PUBLIC, "pairwise/dev/sft.jsonl", repo_type="dataset", revision=manifest["data_revision"])
    with requests.get(url, stream=True, timeout=120) as response, data_file.open("wb") as target:
        response.raise_for_status()
        for chunk in response.iter_content(2**20):
            target.write(chunk)
    if fingerprint(data_file) != manifest["dev_sha256"]:
        raise ValueError("Development training data hash differs")
    with data_file.open(encoding="utf-8") as src:
        rows = sum(bool(line.strip()) for line in src)
    config = yaml.safe_load((HERE / "configs" / f"sft-{key}-v4val-lora.yaml").read_text())
    weights = out / "weights"
    config.update(dataset=[str(data_file)], model_revision=pin, output_dir=str(weights),
                  learning_rate=5e-5, num_train_epochs=1.0, train_on_completions_only=True)
    if (config["model_name_or_path"], config["seed"], config["lora_r"], config["lora_alpha"],
            config["per_device_train_batch_size"], config["gradient_accumulation_steps"],
            config["max_length"], rows) != (model, 0, 32, 64, 4, 4, 8192, manifest["dev_rows"]):
        raise ValueError("Unexpected P3 training settings")
    recipe = out / "recipe.yaml"
    recipe.write_text(yaml.safe_dump(config, sort_keys=False))
    log = out / "train.log"
    logged(["halo", "launch", "sft", str(recipe), "--nproc", "1", "--",
            "--log_level=info", "--push_to_hub=false", "--report_to=none"], log)
    count = re.search(r"Num examples\s*=\s*([\d,]+)", log.read_text())
    last = max(weights.glob("checkpoint-*"), key=lambda f: int(f.name.split("-")[-1]))
    state = json.loads((last / "trainer_state.json").read_text())
    if (not count or int(count[1].replace(",", "")) != rows
            or state["global_step"] != state["max_steps"] or int(last.name.split("-")[-1]) != state["global_step"]
            or state["global_step"] != (rows + 15) // 16):
        raise ValueError("Training row count or final optimizer step differs")
    adapter = out / "adapter"
    adapter.mkdir()
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        shutil.copyfile(last / name, adapter / name)
    record = {"input_rows": rows, "trainer_rows": rows, "global_step": state["global_step"],
              "max_steps": state["max_steps"], "epoch": state["epoch"],
              "adapter_sha256": {p.name: fingerprint(p) for p in adapter.iterdir()}}
    (out / "training.json").write_text(json.dumps(record, indent=2) + "\n")
    return adapter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("base", "fit"))
    parser.add_argument("key", choices=("qwen3-4b", "ministral3-8b"))
    args = parser.parse_args()
    root = HERE.parent
    manifest = json.loads((root / "experiment.json").read_text())
    model, revision = manifest["models"][args.key]
    for path, expected in manifest["validation_files"].items():
        if fingerprint(root / path) != expected:
            raise ValueError(f"Unexpected validation source at {path}")
    api = HfApi()
    if not api.dataset_info(PRIVATE).private:
        raise ValueError("The experiment requires private result storage")
    prefix = f"rank/pairwise/jobs/{os.environ['HF_JOB_ID']}"
    out = root / "out"
    out.mkdir()

    def save(patterns):
        return api.upload_folder(repo_id=PRIVATE, repo_type="dataset", folder_path=out, path_in_repo=prefix,
                                 allow_patterns=patterns, commit_message=f"Private pairwise {args.key} {args.stage}")

    adapter = None
    if args.stage == "fit":
        try:
            adapter = train(args.key, model, revision, manifest, out)
        finally:
            save(["recipe.yaml", "train.log", "training.json", "adapter/*"])
    methods = ["pairwise"]
    if args.stage == "base" and args.key == "ministral3-8b":
        methods.append("scout-balanced")
    for kind in methods:
        dest = out / kind
        dest.mkdir()
        cmd = [sys.executable, "-m", "kairos.rank_eval", kind, "--model", model, "--seed", "0",
               "--moments", str(root / "val"), "--out", str(dest / "scores.json")]
        if adapter:
            cmd.extend(["--adapter", str(adapter)])
        try:
            logged(cmd, dest / "score.log")
            logged([sys.executable, "-m", "kairos.rank_metrics", "--scout", str(dest / "scores.json"),
                    "--moments", str(root / "val"), "--items", str(root / "items.jsonl"),
                    "--out", str(dest / "metrics.json")], dest / "metrics.log")
        finally:
            save([f"{kind}/*"])


if __name__ == "__main__":
    main()
