"""Run one registered development fold, development baselines, or the locked validation comparison on a Halo job."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml
from huggingface_hub import HfApi, hf_hub_download

from kairos.rank_input import ARMS, MODELS

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
PRIVATE = "hocky/kairos-work"
HERE = Path(__file__).resolve().parent
RECIPE = HERE / "configs/rm-qwen3-4b-ranker.yaml"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run(logfile, args, env=None):
    with logfile.open("w", encoding="utf-8") as log:
        subprocess.run(args, cwd=HERE.parent, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


def score(folder, moments, scorer, adapter=None):
    argv = [sys.executable, "-m", "kairos.rank_eval", "--model", MODEL, "--seed", "0", "--scorer", scorer,
            "--moments", str(moments), "--out", str(folder / "scores.json")]
    if adapter:
        argv.extend(["--adapter", str(adapter)])
    run(folder / "score.log", argv)
    run(folder / "metrics.log", [sys.executable, "-m", "kairos.rank_metrics", "--scout", str(folder / "scores.json"),
                                 "--moments", str(moments), "--out", str(folder / "metrics.json")])


def fit(folder, rows, arm, scratch, moments, retain):
    pairs = scratch / "pairs.jsonl"
    with pairs.open("w", encoding="utf-8") as dest:
        for row in rows:
            if arm == "d":
                row = dict(row, margin=0.0)
            dest.write(json.dumps(row, ensure_ascii=False) + "\n")
    config = yaml.safe_load(RECIPE.read_text())
    config["learning_rate"] = ARMS[arm]
    (folder / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    write(folder / "inputs.json", {"n_train": len(rows), "pairs_sha256": hashlib.sha256(pairs.read_bytes()).hexdigest(),
                                   "scored_videos": sorted(read(moments / "streams.json")), "arm": arm,
                                   "margin": "zero" if arm == "d" else "stream-normalized", "model": MODEL})
    adapter = scratch / "adapter"
    run(folder / "train.log", ["bash", str(HERE / "run_rank_train.sh"), str(adapter), str(folder / "config.yaml")],
        dict(os.environ, KAIROS_RANK_PAIRS=str(pairs)))
    for name in ("row-count.json", "recipe.yaml"):
        shutil.copyfile(adapter / name, folder / name)
    if retain:
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            shutil.copyfile(adapter / name, folder / name)
    score(folder, moments, "rm", adapter)


def selected_moments(source, videos, dest):
    dest.mkdir()
    index = read(source / "streams.json")
    write(dest / "streams.json", {v: index[v] for v in videos})
    for v in videos:
        shutil.copyfile(source / f"{v}.jsonl", dest / f"{v}.jsonl")
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("cv", "baselines", "validation"))
    parser.add_argument("--data", type=Path, default=Path("/data/kairos"))
    parser.add_argument("--work", type=Path, default=Path("/tmp/kairos-rank-experiment"))
    parser.add_argument("--fold", type=int, choices=range(4))
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--lock", type=Path, help="Timestamped development selection for validation")
    parser.add_argument("--validation-part", choices=("all", "main", "r1"), default="all")
    parser.add_argument("--r1-revision", help="Private HF commit containing the reproduced R1")
    parser.add_argument("--r1-prefix")
    args = parser.parse_args()
    api = HfApi()
    if not api.dataset_info(PRIVATE).private:
        raise ValueError("Rank job results require a private destination")
    run_prefix = "rank/runs/" + os.environ["HF_JOB_ID"]
    args.work.mkdir(parents=True)
    rank = args.data / "rank"
    # The private runner archive carries the hashes of the exact public rank/ revision.
    manifest = read(HERE.parent / "rank-data-sha256.json")
    for name, expected in manifest.items():
        used = name.startswith("dev/") or (args.stage == "validation" and name.startswith("val/"))
        if used and hashlib.sha256((rank / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Ranking data revision differs at {name}")
    source = rank / "dev/moments"
    moments = source
    with (rank / "dev/capped.jsonl").open() as data:
        train = [json.loads(line) for line in data]
    if args.stage == "cv":
        if args.fold is None:
            parser.error("cv requires --fold")
        fold = read(rank / "dev/folds.json")[args.fold]
        moments = selected_moments(source, fold["videos"], args.work / "held-out")
        excluded = set(fold["held_out_rows"])
        train = [row for i, row in enumerate(train) if i not in excluded]
        stages = [(f"fold-{args.fold}-{arm}", "fit", arm) for arm in args.arms]
    elif args.stage == "baselines":
        stages = [(f"dev-{kind}", kind, None) for kind in ("rate", "scout-balanced")]
    else:
        if not args.lock:
            parser.error("validation requires the development selection lock")
        if args.validation_part != "main" and not (args.r1_prefix and args.r1_revision):
            parser.error("the R1 comparison requires its private checkpoint and revision")
        lock = read(args.lock)
        if lock["arm"] not in ARMS or lock["baseline"] not in ("rate", "scout-balanced"):
            raise ValueError("Invalid selection lock")
        moments = rank / "val"
        # Both baselines are descriptive. Only the scorer named in the existing lock enters A5.
        stages = []
        if args.validation_part != "r1":
            stages = [("val-ranker", "fit", lock["arm"]), ("val-rate", "rate", None),
                      ("val-scout-balanced", "scout-balanced", None)]
        if args.validation_part != "main":
            stages.append(("val-r1", "r1", None))
    for name, stage, arm in stages:
        print(f"Starting {name}", flush=True)  # noqa: T201
        started = time.monotonic()
        folder, scratch = args.work / name, args.work / ("scratch-" + name)
        folder.mkdir()
        scratch.mkdir()
        success = False
        try:
            if stage == "fit":
                fit(folder, train, arm, scratch, moments, retain=args.stage == "validation")
            elif stage == "r1":
                for f in ("adapter_config.json", "adapter_model.safetensors"):
                    src = hf_hub_download(PRIVATE, f"{args.r1_prefix}/{f}", revision=args.r1_revision,
                                          repo_type="dataset")
                    shutil.copyfile(src, scratch / f)
                score(folder, moments, "scout-balanced", scratch)
                run(folder / "letter.log", [sys.executable, str(HERE / "eval.py"), "--model", MODEL,
                                            "--adapter", str(scratch), "--items", str(args.data / "v4val/val/items.jsonl"),
                                            "--no-sheets", "--batch", "8", "--seed", "0", "--temperature", "0",
                                            "--out", str(folder / "letter.json")])
            else:
                score(folder, moments, stage)
            success = True
        finally:
            write(folder / "run.json", {"name": name, "stage": stage, "success": success,
                                        "seconds": time.monotonic() - started, "model_revision": MODELS[MODEL],
                                        "job": os.environ["HF_JOB_ID"]})
            api.upload_folder(repo_id=PRIVATE, repo_type="dataset", folder_path=folder, path_in_repo=f"{run_prefix}/{name}",
                              commit_message=f"Private rank result {name}")
        print(f"Finished {name} in {time.monotonic() - started:.1f}s", flush=True)  # noqa: T201


if __name__ == "__main__":
    main()
