"""Modal workers for the four-model, validation-selected Kairos v4 experiment."""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import modal

from kairos import modal_app as shared

MODELS = {
    "qwen3-4b": "Qwen/Qwen3-4B-Instruct-2507",
    "qwen3.5-9b": "Qwen/Qwen3.5-9B",
    "gemma4-e4b": "google/gemma-4-E4B-it",
    "ministral3-8b": "mistralai/Ministral-3-8B-Instruct-2512-BF16",
}
MODEL_REVISIONS = {
    "qwen3-4b": "cdbee75f17c01a7cc42f958dc650907174af0554",
    "qwen3.5-9b": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
    "gemma4-e4b": "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c",
    "ministral3-8b": "fb3313d27dd71163eb24636a1845883489b542f2",
}
RECIPES = {"R1": (1e-4, 2), "R2": (1e-4, 1), "R3": (5e-5, 2)}
DATA_REVISION = "976c20e10c1b9358959804663ade5e6bfb4f0eda"
VAL, FROZEN, FRESH = "v4val/val/items.jsonl", "v4/eval/items.jsonl", "v4/fresh/items.jsonl"
SCOUT = "v3/scout"
BLACKWELL = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
RESULTS = shared.HERE.parent.parent / "_scratch" / "kairos-data" / "results-v4"
app = modal.App("kairos-v4")
hopper = shared.image
blackwell = modal.Image.from_registry(BLACKWELL).env({
    "HF_HOME": "/cache/huggingface", "HF_HUB_DISABLE_PROGRESS_BARS": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "TOKENIZERS_PARALLELISM": "false",
})
for filename in ("__init__.py", "eval.py", "prompt.py", "scout.py", "general_check.py"):
    blackwell = blackwell.add_local_file(shared.HERE / filename, f"/workspace/kairos/{filename}")
blackwell = blackwell.add_local_dir(shared.HERE / "configs", "/workspace/kairos/configs",
                                   ignore=lambda p: p.suffix != ".yaml")
for filename in ("modal_app.py", "modal_v4.py"):
    hopper = hopper.add_local_file(shared.HERE / filename, f"/workspace/kairos/{filename}")
    blackwell = blackwell.add_local_file(shared.HERE / filename, f"/workspace/kairos/{filename}")
volumes = {"/cache": shared.cache}
cpu = {"image": hopper, "volumes": volumes, "secrets": shared.secrets, "cpu": 2, "memory": 8192,
       "timeout": 1500, "retries": 0, "single_use_containers": True}

with shared.image.imports():
    from datasets import load_dataset
    from huggingface_hub import HfApi, snapshot_download, try_to_load_from_cache


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


@app.function(**cpu)
def stage_data():
    sizes = {"v4val/train/sft.jsonl": 1420, "v4/train/sft.jsonl": 2493, VAL: 128, FROZEN: 161, FRESH: 3}
    snapshot = Path(snapshot_download(shared.DATASET, repo_type="dataset", revision=DATA_REVISION,
                                     allow_patterns=[*sizes, f"{SCOUT}/streams.json", f"{SCOUT}/*.jsonl"]))
    hashes = {}
    for name, size in sizes.items():
        file = snapshot / name
        with file.open("rb") as src:
            if sum(1 for line in src if line.strip()) != size:
                raise ValueError(f"Unexpected row count for {name}")
        hashes[name] = digest(file)
    streams = json.loads((snapshot / SCOUT / "streams.json").read_text())
    if len(streams) != 46 or not all((snapshot / SCOUT / f"{video}.jsonl").is_file() for video in streams):
        raise ValueError("Incomplete scout inputs")
    general = {}
    for name, subset in (("openai/gsm8k", "main"), ("cais/mmlu", "all")):
        ds = load_dataset(name, subset, split="test")
        general[name] = {"test_rows": len(ds), "fingerprint": ds._fingerprint}
    shared.cache.commit()
    return {"snapshot": str(snapshot), "dataset_revision": snapshot.name, "rows": sizes, "sha256": hashes,
            "scout_streams": len(streams), "general_datasets": general}


@app.function(**cpu)
def stage_model(key):
    model = MODELS[key]
    weights = Path(snapshot_download(model, revision=MODEL_REVISIONS[key], ignore_patterns=["*/*"]))
    shared.cache.commit()
    return weights.name


@app.local_entrypoint()
def warm(results_dir: str = ""):
    folder = Path(results_dir) if results_dir else RESULTS
    folder.mkdir(exist_ok=True, parents=True)
    if (folder / "inputs.json").exists():
        raise FileExistsError("Inputs for this experiment are already recorded")
    record = {"models": {}, "errors": {}}
    with ThreadPoolExecutor(max_workers=5) as executor:
        pending = {executor.submit(stage_model.remote, key): key for key in MODELS}
        pending[executor.submit(stage_data.remote)] = "data"
        for future in as_completed(pending):
            key = pending[future]
            try:
                value = future.result()
                if key == "data":
                    record[key] = value
                else:
                    record["models"][key] = value
                sys.stdout.write(f"Cached {key}\n")
            except Exception as exc:
                record["errors"][key] = clean_error(exc)
                sys.stdout.write(f"Cache failure for {key}: {record['errors'][key]}\n")
            sys.stdout.flush()
    name = "inputs.json" if "data" in record else f"preflight-{time.time_ns()}.json"
    with (folder / name).open("x", encoding="utf-8") as out:
        json.dump(record, out, indent=2)


def clean_error(exc):
    message = str(exc)
    token = os.environ.get("HF_TOKEN")
    if token:
        message = message.replace(token, "[redacted]")
    message = re.sub(r"https?://[^\s]+", "[service URL]", message)
    message = re.sub(r"hf_[A-Za-z0-9]{12,}", "[redacted]", message)
    message = re.sub(r"(?i)[A-Z]:[\\/]Users[\\/][^\s\\/]+", "[home]", message)
    return f"{type(exc).__name__}: {message}"[:700]


def logged(stage, argv):
    # Batch carriage-return progress updates before sending them to the local log.
    chunk, last = [], time.monotonic()
    for kind, name, value in shared.stream_command(stage, argv):
        if kind == "line":
            chunk.append(value)
        if time.monotonic() - last >= 3 or kind != "line" or len(chunk) >= 120:
            if chunk:
                yield "line", stage, "".join(chunk)
                chunk.clear()
            last = time.monotonic()
        if kind != "line":
            yield kind, name, value


def trained_checkpoint(out):
    for folder in sorted(out.glob("checkpoint-[0-9]*"), key=lambda p: int(p.name.split("-")[-1]), reverse=True):
        state = json.loads((folder / "trainer_state.json").read_text())
        if state["global_step"] == state["max_steps"] and all((folder / f).is_file() for f in shared.ADAPTER_FILES):
            return folder
    raise RuntimeError("Halo did not write a complete final PEFT checkpoint")


def run_stages(key, run, recipe, data, revision, attempt):
    model = MODELS[key]
    cached = Path(snapshot_download(model, revision=revision, local_files_only=True))
    # The evaluation CLIs accept a model ID or a directory. A clean or newer cache can lack this main ref.
    main_config = try_to_load_from_cache(model, "config.json")
    eval_model = model if isinstance(main_config, str) and Path(main_config).parent == cached else str(cached)
    work = Path("/tmp/kairos-v4")
    work.mkdir()
    snap = Path(data["snapshot"])
    adapter = None
    if run != "base":
        split = "v4" if run == "final" else "v4val"
        lr, epochs = RECIPES[recipe]
        train = f"{split}/train/sft.jsonl"
        dest = Path("/data/kairos") / train
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(snap / train, dest)
        output = work / "checkpoints"
        argv = ["env", f"HF_DATASETS_CACHE={work / 'datasets'}", "halo", "launch", "sft",
                f"kairos/configs/sft-{key}-{split}-lora.yaml", "--",
                f"--output_dir={output}", f"--model_revision={revision}", f"--learning_rate={lr}",
                f"--num_train_epochs={epochs}", "--seed=0", "--push_to_hub=false", "--report_to=none"]
        yield from logged("train", argv)
        adapter = trained_checkpoint(output)
        if run == "final":
            deposit = Path("/cache/kairos-v4-adapters") / attempt / key
            deposit.mkdir(parents=True)
            for filename in shared.ADAPTER_FILES:
                shutil.copyfile(adapter / filename, deposit / filename)
            shared.cache.commit()
            yield "checkpoint", "adapter", {"path": str(deposit),
                                            "sha256": {f: digest(deposit / f) for f in shared.ADAPTER_FILES}}
    checks = ["val", "frozen"] if run != "final" else ["frozen"]
    if run in {"base", "final"}:
        checks.extend(["fresh", "scout", "general"])
    for stage in checks:
        out = work / f"{stage}.json"
        if stage == "general":
            argv = [sys.executable, "kairos/general_check.py", "--n", "100", "--batch", "16"]
        else:
            if stage == "scout":
                argv = [sys.executable, "kairos/scout.py", "--moments", str(snap / SCOUT), "--rounds", "12"]
            else:
                name = {"val": VAL, "frozen": FROZEN, "fresh": FRESH}[stage]
                argv = [sys.executable, "kairos/eval.py", "--items", str(snap / name), "--temperature", "0"]
            argv += ["--field", "nuance_text", "--no-sheets", "--batch", "8", "--seed", "0"]
        argv += ["--model", eval_model, "--out", str(out)]
        if adapter:
            argv += ["--adapter", str(adapter)]
        yield from logged(stage, argv)
        yield "result", stage, out.read_text()


def gpu_job(key, run, recipe, data, revision, attempt):
    started = time.monotonic()
    yield "start", "gpu", time.time()
    try:
        device = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,memory.free",
                                          "--format=csv,noheader"], text=True).strip()
        yield "info", "device", device
        yield from run_stages(key, run, recipe, data, revision, attempt)
    except Exception as exc:
        yield "error", "job", clean_error(exc)
    yield "seconds", "gpu", time.monotonic() - started


# Weights, task inputs and general-check datasets are available before GPU allocation.
gpu_options = {"volumes": volumes, "cpu": 4, "memory": 49152, "single_use_containers": True,
               "env": {"HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"}}


@app.function(image=hopper, gpu="H100", **gpu_options)
def hopper_job(key, run, recipe, data, revision, attempt):
    yield from gpu_job(key, run, recipe, data, revision, attempt)


@app.function(image=blackwell, gpu="B200", **gpu_options)
def blackwell_job(key, run, recipe, data, revision, attempt):
    yield from gpu_job(key, run, recipe, data, revision, attempt)


@app.function(**cpu)
def publish_adapter(key, checkpoint):
    repo = f"hocky/kairos-{key}-v4-lora"
    shared.check_destination(repo)
    path = Path(checkpoint["path"])
    if not path.is_relative_to("/cache/kairos-v4-adapters") or path.name != key:
        raise ValueError("Unexpected final checkpoint location")
    if {f: digest(path / f) for f in shared.ADAPTER_FILES} != checkpoint["sha256"]:
        raise ValueError("Staged checkpoint hashes changed")
    api = HfApi()
    api.create_repo(repo, repo_type="model", private=True, exist_ok=True)
    info = api.model_info(repo, files_metadata=True)
    if not info.private:
        raise ValueError(f"The destination {repo} is public")
    existing = {f.rfilename for f in info.siblings}.intersection(shared.ADAPTER_FILES)
    if existing:
        if existing != set(shared.ADAPTER_FILES):
            raise FileExistsError(f"The destination {repo} already has a partial adapter")
        revision = info.sha
    else:
        commit = api.upload_folder(repo_id=repo, folder_path=path, allow_patterns=shared.ADAPTER_FILES,
                                   parent_commit=info.sha, commit_message="Add validation-selected Kairos v4 LoRA")
        revision = commit.oid
    remote = Path(snapshot_download(repo, revision=revision, allow_patterns=shared.ADAPTER_FILES))
    verified = {f: digest(remote / f) for f in shared.ADAPTER_FILES}
    if verified != checkpoint["sha256"] or not api.model_info(repo, revision=revision).private:
        raise RuntimeError("Private adapter read-back did not match the evaluated checkpoint")
    return {"repo": repo, "revision": revision, "private": True, "sha256": verified}
