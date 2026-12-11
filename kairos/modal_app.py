"""Run the Kairos text recipe on one Modal GPU from the checkout root.

    modal run kairos/modal_app.py --model Qwen/Qwen3-4B-Instruct-2507 --limit 8
    modal run kairos/modal_app.py --model google/gemma-4-E4B-it --base-first \
        --config sft-gemma4-e4b-text-lora.yaml --adapter hocky/kairos-gemma4-e4b-text-lora

With --adapter alone, score an existing adapter. All evals use --no-sheets.
The --field, --batch, --limit and --seed flags pass through to the evaluator.
Use --train and --items for dataset paths, --data-revision for a Hub revision,
and --epochs and --lr for training overrides. A run with --moments DIR or
--general-check scores those checks on the specified model and optional adapter.
Training reads HF_TOKEN from the environment or the checkout's .env. Each run
saves logs, timings and eval JSON under ../_scratch/kairos-data/results-modal
(override with --results-dir).
"""

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
DATASET = "hocky/kairos-laugh"
ITEMS = "data/eval/items.jsonl"
TRAIN = "data/train/sft.jsonl"
ADAPTER_FILES = ["adapter_config.json", "adapter_model.safetensors"]

app = modal.App("kairos-text")
image = modal.Image.from_registry(IMAGE).env({
    "HF_HOME": "/cache/huggingface",
    "HF_HUB_DISABLE_PROGRESS_BARS": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "TOKENIZERS_PARALLELISM": "false",
})
for filename in ("__init__.py", "eval.py", "prompt.py", "scout.py", "general_check.py"):
    image = image.add_local_file(HERE / filename, f"/workspace/kairos/{filename}")
image = image.add_local_dir(HERE / "configs", "/workspace/kairos/configs", ignore=lambda p: p.suffix != ".yaml")
cache = modal.Volume.from_name("kairos-text-hf-cache", create_if_missing=True)

with image.imports():
    import yaml
    from datasets import load_dataset
    from huggingface_hub import HfApi, snapshot_download


def check_destination(adapter):
    if not re.fullmatch(r"hocky/kairos-[\w.-]+", adapter):
        raise ValueError("Training needs --adapter hocky/kairos-<name>")


def hub_credentials():
    token = os.environ.get("HF_TOKEN")
    dotenv = HERE.parent / ".env"
    if not token and dotenv.is_file():
        for line in dotenv.read_text(encoding="utf-8-sig").splitlines():
            match = re.match(r"\s*(?:export\s+)?HF_TOKEN\s*=\s*(.*)$", line)
            if match:
                values = shlex.split(match[1], comments=True)
                token = values[0] if values else None
                break
    return {"HF_TOKEN": token} if token else {}


# Modal hydrates the same dependency graph when it imports this file inside a worker.
secrets = [modal.Secret.from_dict(hub_credentials() if modal.is_local() else {})]


@app.function(image=image, volumes={"/cache": cache}, secrets=secrets, cpu=2, memory=8192,
              timeout=1800, single_use_containers=True)
def prepare(model: str, config: str, adapter: str, train: str = TRAIN, items: str = ITEMS, moments: str = "",
            general_check: bool = False, data_revision: str = ""):
    """Cache weights and the exact dataset files on CPU before allocating the GPU."""
    for path in (items, train, moments) if moments else (items, train):
        if not re.fullmatch(r"[\w.-]+(?:/[\w.-]+)*", path) or {".", ".."}.intersection(path.split("/")):
            raise ValueError("Use paths relative to the dataset repository")
    paths = [items]
    if config:
        check_destination(adapter)
        recipe = yaml.safe_load((Path("/workspace/kairos/configs") / config).read_text())
        if recipe["model_name_or_path"] != model or recipe["dataset"] != [f"/data/kairos/{train}"]:
            raise ValueError("The training config must match --model and the Kairos text dataset")
        if not os.environ.get("HF_TOKEN"):
            raise ValueError("Training needs HF_TOKEN for the private adapter repository")
        paths.append(train)
    patterns = paths + ([f"{moments}/streams.json", f"{moments}/*.jsonl"] if moments else [])
    sys.stdout.write(f"Caching {', '.join(patterns)} from {DATASET}\n")
    data = snapshot_download(DATASET, repo_type="dataset", revision=data_revision or None, allow_patterns=patterns)
    required = list(paths)
    if moments:
        streams = json.loads((Path(data) / moments / "streams.json").read_text())
        required.extend(f"{moments}/{video}.jsonl" for video in streams)
    for name in required:
        if not (Path(data) / name).is_file():
            raise FileNotFoundError(name)
    if general_check:
        load_dataset("openai/gsm8k", "main", split="test")
        load_dataset("cais/mmlu", "all", split="test")
    sys.stdout.write(f"Caching weights for {model}\n")
    if config:
        # Halo resolves every root file, including Ministral's alternate consolidated weights.
        weights = snapshot_download(model, ignore_patterns=["*/*"])
    else:
        weights = snapshot_download(model, allow_patterns=["*.json", "*.jinja", "*.model", "model*.safetensors"])
    if config:
        api = HfApi()
        api.create_repo(adapter, repo_type="model", private=True, exist_ok=True)
        if not api.model_info(adapter).private:
            raise ValueError(f"Adapter destination must be private: {adapter}")
    adapter_revision = None
    if adapter and not config:
        adapter_revision = Path(snapshot_download(adapter, allow_patterns=ADAPTER_FILES)).name
    cache.commit()
    sys.stdout.write(f"Cached model {Path(weights).name} and dataset {Path(data).name}\n")
    return {"dataset_snapshot": data, "model_revision": Path(weights).name, "adapter_revision": adapter_revision,
            "data_files": paths, "items": items, "moments": moments, "general_check": general_check}


def stream_command(stage, argv):
    yield "line", stage, "$ " + shlex.join(argv) + "\n"
    start = time.monotonic()
    token = os.environ.get("HF_TOKEN")
    env = os.environ.copy()
    if stage != "train":
        env["PYTHONWARNINGS"] = "error:Found missing adapter keys"
        env["HF_HUB_OFFLINE"] = "1"
    with subprocess.Popen(argv, cwd="/workspace", env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, errors="replace") as process:
        for line in process.stdout:
            yield "line", stage, line.replace(token, "[redacted]") if token else line
        code = process.wait()
    yield "seconds", stage, time.monotonic() - start
    if code:
        raise RuntimeError(f"{stage} exited with code {code}")


@app.function(image=image, volumes={"/cache": cache}, secrets=secrets, gpu="H100", cpu=4, memory=49152,
              timeout=7200, single_use_containers=True)
def job(model, config, adapter, base_first, field, batch, limit, seed, prepared, epochs=0.0, lr=0.0):
    started = time.monotonic()
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], text=True)
    yield "info", "device", gpu.strip()
    for name in prepared["data_files"]:
        dest = Path("/data/kairos") / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(prepared["dataset_snapshot"]) / name, dest)

    work = Path("/tmp/kairos-run")
    work.mkdir(exist_ok=True)
    stages = ["lora" if adapter else "base"]
    if config:
        check_destination(adapter)
        stages = ["base", "train", "lora"] if base_first else ["train", "lora"]
    elif prepared.get("moments") or prepared.get("general_check"):
        stages = (["scout"] if prepared.get("moments") else []) + (["general"] if prepared.get("general_check") else [])
    for stage in stages:
        if stage == "train":
            out = work / "checkpoints"
            argv = ["halo", "launch", "sft", f"kairos/configs/{config}", "--", f"--output_dir={out}",
                    f"--model_revision={prepared['model_revision']}",
                    "--push_to_hub=true", f"--hub_model_id={adapter}", "--hub_private_repo=true",
                    "--hub_strategy=end", "--report_to=none"]
            if epochs:
                argv.append(f"--num_train_epochs={epochs}")
            if lr:
                argv.append(f"--learning_rate={lr}")
            yield from stream_command(stage, argv)
            # Halo saves PEFT at the final Trainer step. Publish only the adapter files.
            final = max(out.glob("checkpoint-[0-9]*"), key=lambda p: int(p.name.split("-")[-1]))
            state = json.loads((final / "trainer_state.json").read_text())
            if state["global_step"] != state["max_steps"] or not all((final / f).is_file() for f in ADAPTER_FILES):
                raise RuntimeError(f"Incomplete final adapter at {final}")
            api = HfApi()
            if not api.model_info(adapter).private:
                raise ValueError(f"Adapter destination must be private: {adapter}")
            commit = api.upload_folder(repo_id=adapter, folder_path=final, allow_patterns=ADAPTER_FILES,
                                       commit_message="Upload final Kairos LoRA adapter")
            yield "info", "adapter_revision", commit.oid
            # Reload the published files. Offline eval then resolves the Hub ID to this revision.
            if Path(snapshot_download(adapter, allow_patterns=ADAPTER_FILES)).name != commit.oid:
                raise RuntimeError("The adapter repository changed before evaluation")
        else:
            result = work / f"{stage}.json"
            if stage == "general":
                argv = [sys.executable, "kairos/general_check.py"]
            else:
                if stage == "scout":
                    argv = [sys.executable, "kairos/scout.py", "--moments",
                            str(Path(prepared["dataset_snapshot"]) / prepared["moments"])]
                else:
                    argv = [sys.executable, "kairos/eval.py", "--items", f"/data/kairos/{prepared.get('items', ITEMS)}",
                            "--temperature", "0"]
                argv += ["--field", field, "--no-sheets", "--batch", str(batch), "--limit", str(limit), "--seed", str(seed)]
            argv += ["--model", model, "--out", str(result)]
            if adapter and stage != "base":
                argv += ["--adapter", adapter]
            yield from stream_command(stage, argv)
            yield "result", stage, result.read_text()
    yield "seconds", "gpu", time.monotonic() - started


@app.local_entrypoint()
def main(model: str, config: str = "", adapter: str = "", base_first: bool = False, field: str = "nuance_text",
         batch: int = 8, limit: int = 0, seed: int = 0, gpu: str = "H100", results_dir: str = "",
         train: str = TRAIN, items: str = ITEMS, epochs: float = 0.0, lr: float = 0.0, moments: str = "",
         general_check: bool = False, data_revision: str = "", gpu_timeout: int = 0):
    if config:
        path = Path(config)
        path = (HERE / "configs" / path if path.parent == Path(".") else path).resolve()
        if path.parent != HERE / "configs" or not path.is_file():
            raise ValueError("--config must name a file under kairos/configs")
        config = path.name
        check_destination(adapter)
    if base_first and not config:
        raise ValueError("--base-first needs --config")
    if config and (general_check or moments):
        raise ValueError("Run the follow-up checks separately with the selected adapter or base model")
    if (epochs or lr) and (not config or epochs < 0 or lr < 0):
        raise ValueError("Training overrides need --config and positive values")
    if gpu_timeout < 0:
        raise ValueError("--gpu-timeout must be nonnegative (seconds)")
    if gpu not in {"H100", "H200"} or batch < 1 or limit < 0:
        raise ValueError("Choose H100 or H200, a positive batch size and a nonnegative limit")
    root = Path(results_dir) if results_dir else HERE.parent.parent / "_scratch" / "kairos-data" / "results-modal"
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    folder = root / f"{stamp}-{model.split('/')[-1]}"
    folder.mkdir(parents=True)
    sys.stdout.write(f"Results: {folder}\n")
    sys.stdout.flush()
    run = {"image": IMAGE, "model": model, "config": config, "adapter": adapter, "gpu": gpu, "field": field,
           "batch": batch, "limit": limit, "seed": seed, "base_first": base_first, "seconds": {},
           "train": train, "items": items, "epochs_override": epochs or None, "lr_override": lr or None,
           "data_revision": data_revision or None, "gpu_timeout": gpu_timeout or None}
    start = time.monotonic()
    try:
        prepared = prepare.remote(model, config, adapter, train, items, moments, general_check, data_revision)
        run.update(prepared)
        run["seconds"]["prepare"] = time.monotonic() - start
        worker = job.with_options(gpu=gpu, timeout=gpu_timeout or (7200 if config else 1200))
        for kind, name, value in worker.remote_gen(model, config, adapter, base_first, field, batch, limit, seed, prepared,
                                                   epochs, lr):
            if kind == "line":
                with (folder / f"{name}.log").open("a", encoding="utf-8") as log:
                    log.write(value)
                sys.stdout.write(value)
                sys.stdout.flush()
            elif kind == "result":
                (folder / f"{name}.json").write_text(value, encoding="utf-8")
            elif kind == "seconds":
                run["seconds"][name] = value
            else:
                run[name] = value
        run["status"] = "complete"
    except Exception as exc:
        run["status"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        run["seconds"]["wall"] = time.monotonic() - start
        (folder / "run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
