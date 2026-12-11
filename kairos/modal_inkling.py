"""Stage and run the private Kairos Inkling-2-Mini experiment on Modal."""

import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import modal

from kairos import modal_v4 as v4
from kairos.eval import busiest_decoy
from kairos.inkling import TRAIN
from kairos.prompt import text_prompt

MODEL = "thinkingmachines/Inkling-2-Mini"
REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
FROZEN = "v3/eval/items.jsonl"
KEY = "inkling2-mini"
app = modal.App("kairos-inkling-v4")
image = v4.hopper
for filename in ("modal_inkling.py", "inkling.py", "test_inkling_eval.py", "run_train_inkling.sh"):
    image = image.add_local_file(v4.shared.HERE / filename, f"/workspace/kairos/{filename}")
volume = v4.shared.cache
results = v4.RESULTS / KEY
STAGING = Path("/cache/kairos-inkling-v4")
NAMES = {"base", *v4.RECIPES, "final", "rep1", "rep2"}
with image.imports():
    from huggingface_hub import HfApi, snapshot_download


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


@app.function(image=image, volumes={"/cache": volume}, cpu=2, memory=8192, timeout=1800,
              retries=0, single_use_containers=True)
def prepare():
    model = Path(snapshot_download(MODEL, revision=REVISION, ignore_patterns=["*/*"]))
    counts = {"v4val/train/sft.jsonl": 1420, "v4/train/sft.jsonl": 2493,
              v4.VAL: 128, FROZEN: 161, v4.FROZEN: 161}
    snapshot = Path(snapshot_download(v4.shared.DATASET, repo_type="dataset", revision=v4.DATA_REVISION,
                                      allow_patterns=list(counts)))
    hashes = {}
    for name, size in counts.items():
        target = snapshot / name
        with target.open(encoding="utf-8") as src:
            if sum(1 for line in src if line.strip()) != size:
                raise ValueError(f"Unexpected row count in {name}")
        hashes[name] = v4.digest(target)

    def signatures(name):
        rows = [json.loads(line) for line in (snapshot / name).read_text().splitlines()]
        return [(r["id"], r["answer"], busiest_decoy(r), text_prompt(r)) for r in rows]

    if signatures(FROZEN) != signatures(v4.FROZEN):
        raise ValueError("The v3 and v4 frozen text comparisons differ")
    general = {}
    for name, subset in (("openai/gsm8k", "main"), ("cais/mmlu", "all")):
        ds = v4.load_dataset(name, subset, split="test")
        general[name] = {"rows": len(ds), "fingerprint": ds._fingerprint}
    volume.commit()
    return {"model": MODEL, "revision": model.name, "model_dir": str(model), "data_dir": str(snapshot),
            "dataset_revision": snapshot.name, "rows": counts, "sha256": hashes, "general": general,
            "frozen_v3_v4_prompt_label_decoy_match": True}


@app.local_entrypoint()
def warm():
    results.mkdir(exist_ok=True, parents=True)
    if (results / "inputs.json").exists():
        raise FileExistsError("Pinned Inkling inputs already exist in the result directory")
    record = prepare.remote()
    frozen_hash = "cd2a1db66fb16c76b94426c49f38617ebaf826e3d336381c58677c308fb903b3"
    expected = {f"{k}/train/sft.jsonl": v[1] for k, v in TRAIN.items()}
    expected.update({v4.VAL: "794295902673f17ae5875974f0f93e0384c7ca14440a66aaf0e22e9eb077dc17",
                     FROZEN: frozen_hash, v4.FROZEN: frozen_hash})
    if record["sha256"] != expected:
        raise ValueError("Input drift against the registered v4 splits")
    with (results / "inputs.json").open("x", encoding="utf-8") as out:
        json.dump(record, out, indent=2)
    sys.stdout.write("Pinned Inkling weights and Kairos inputs are ready.\n")


@app.function(image=image, volumes={"/cache": volume}, gpu="H200", cpu=4, memory=65536,
              single_use_containers=True,
              env={"HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "PYTHONUNBUFFERED": "1"})
def gpu_job(name, recipe, stages, inputs, attempt, checkpoint):
    start = time.monotonic()
    yield "start", "gpu", time.time()
    try:
        device = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,memory.free",
                                          "--format=csv,noheader"], text=True).strip()
        yield "info", "device", device
        model_dir = inputs["model_dir"]
        data = Path(inputs["data_dir"])
        work = Path("/tmp/kairos-inkling")
        work.mkdir()
        adapter = None
        if checkpoint:
            adapter = Path(checkpoint["path"])
            if not adapter.is_relative_to(STAGING) or adapter.name != name:
                raise ValueError("Unexpected saved adapter path")
            if {f: v4.digest(adapter / f) for f in v4.shared.ADAPTER_FILES} != checkpoint["sha256"]:
                raise ValueError("The saved adapter hash changed")
        if "train" in stages:
            split = "v4val" if name in v4.RECIPES else "v4"
            lr, epochs = v4.RECIPES[recipe]
            out = work / "checkpoints"
            args = ["env", f"KAIROS_SPLIT={split}", f"HF_DATASETS_CACHE={work / 'datasets'}",
                    "bash", "kairos/run_train_inkling.sh", str(out),
                    f"--learning_rate={lr}", f"--num_train_epochs={epochs}"]
            yield from v4.logged("train", args)
            adapter = v4.trained_checkpoint(out)
            staged = STAGING / attempt / name
            staged.mkdir(parents=True)
            for f in v4.shared.ADAPTER_FILES:
                shutil.copyfile(adapter / f, staged / f)
            volume.commit()
            yield "checkpoint", "adapter", {"path": str(staged),
                                           "sha256": {f: v4.digest(staged / f) for f in v4.shared.ADAPTER_FILES}}
        for stage in stages:
            if stage == "train":
                continue
            out = work / f"{stage}.json"
            if stage == "general":
                args = [sys.executable, "kairos/general_check.py", "--n", "100", "--batch", "16"]
            else:
                target = v4.VAL if stage == "val" else FROZEN
                args = [sys.executable, "kairos/eval.py", "--items", str(data / target),
                        "--field", "nuance_text", "--no-sheets", "--batch", "8", "--seed", "0", "--temperature", "0"]
            args += ["--model", model_dir, "--out", str(out)]
            if adapter:
                args += ["--adapter", str(adapter)]
            yield from v4.logged(stage, args)
            yield "result", stage, out.read_text(encoding="utf-8")
    except Exception as exc:
        yield "error", "job", v4.clean_error(exc)
    yield "seconds", "gpu", time.monotonic() - start


def run_one(name, recipe, stages, minutes):
    folder = results / name
    folder.mkdir(exist_ok=True)
    path = folder / "run.json"
    record = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {
        "model": MODEL, "model_revision": REVISION, "dataset_revision": v4.DATA_REVISION, "gpu": "H200",
        "image": v4.shared.IMAGE, "run": name, "recipe": recipe, "seed": 0, "attempts": [], "commands": {},
    }
    if record["recipe"] != recipe or any((folder / f"{s}.json").exists() for s in stages if s != "train"):
        raise ValueError(f"{name}: recipe changed or a requested score already exists")
    if "train" in stages and record.get("checkpoint"):
        raise ValueError(f"{name} already has a trained checkpoint")
    if name != "base" and "train" not in stages and not record.get("checkpoint"):
        raise ValueError(f"{name} scoring requires a completed checkpoint")
    inputs = json.loads((results / "inputs.json").read_text(encoding="utf-8"))
    number = len(record["attempts"]) + 1
    attempt = {"number": number, "app_id": app.app_id, "stages": stages, "minutes_limit": minutes, "seconds": {}}
    record["attempts"].append(attempt)
    record["status"] = "submitted"
    save(path, record)
    began = None
    try:
        stream = gpu_job.with_options(timeout=60 * minutes).remote_gen(
            name, recipe, stages, inputs, app.app_id, record.get("checkpoint"))
        for kind, stage, val in stream:
            if kind == "start":
                began = val
                attempt["started_utc"] = datetime.fromtimestamp(val, UTC).isoformat()
                record["status"] = "running"
            elif kind == "line":
                logfile = folder / (f"{stage}.log" if number == 1 or not (folder / f"{stage}.log").exists()
                                    else f"{stage}-attempt-{number}.log")
                if stage not in attempt.setdefault("logs", {}):
                    attempt["logs"][stage] = logfile.name
                if val.startswith("$ "):
                    record["commands"][stage] = val.splitlines()[0][2:]
                with (folder / attempt["logs"][stage]).open("a", encoding="utf-8", newline="\n") as out:
                    out.write(val)
            elif kind == "result":
                doc = json.loads(val)
                if stage != "general" and doc["summary"]["items"] != (128 if stage == "val" else 161):
                    raise ValueError(f"Incomplete {stage} result")
                save(folder / f"{stage}.json", doc)
            elif kind == "seconds":
                attempt["seconds"][stage] = round(val, 3)
            elif kind == "error":
                attempt["error"] = val
            elif kind == "checkpoint":
                record["checkpoint"] = val
            else:
                record[stage] = val
            if kind != "line" or val.startswith("$ "):
                save(path, record)
        if "error" in attempt:
            raise RuntimeError(attempt["error"])
        if "gpu" not in attempt["seconds"] or any(not (folder / f"{s}.json").exists()
                                                  for s in stages if s != "train"):
            raise RuntimeError("The GPU worker ended before it returned all requested outputs")
        record["status"] = "complete"
    except Exception as exc:
        attempt.setdefault("error", v4.clean_error(exc))
        record["status"] = "failed"
        if began and "gpu" not in attempt["seconds"]:
            attempt["seconds"]["gpu_estimated"] = min(60 * minutes, max(0, round(time.time() - began, 3)))
    finally:
        save(path, record)
    sys.stdout.write(f"{name}: {record['status']}\n")
    sys.stdout.flush()
    return record["status"] == "complete"


def check_budget(new_minutes):
    # A pending HF refit or ranking reserves its whole timeout. A completed job uses provider time.
    bill_file = results / "billing.json"
    bill = json.loads(bill_file.read_text(encoding="utf-8")) if bill_file.exists() else {}
    posted = bill.get("modal_total_usd", 0.0)
    covered = {key for key, item in bill.get("apps", {}).items() if item["state"] == "stopped" and item["usd"]}
    total = posted + 0.25 + new_minutes * 0.10  # H200, four CPU cores and 64 GiB on Modal.
    rank_root = results.parent.parent / "results-rank" / "frozen-scout"
    rank_paths = [rank_root / name / "run.json" for name in ("inkling-base", "inkling-v4")]
    for path in [*results.glob("*/run.json"), *rank_paths]:
        if not path.exists():
            total += 36 * 0.083333  # The required HF scout has a 35-minute timeout.
            continue
        run = json.loads(path.read_text(encoding="utf-8"))
        for attempt in run["attempts"]:
            if run.get("provider") == "HF Jobs":
                total += attempt.get("provider_usd_upper_estimate", (attempt["minutes_limit"] + 1) * 0.083333)
            elif attempt["app_id"] not in covered:
                seconds = attempt["seconds"]
                actual = seconds.get("gpu", seconds.get("gpu_estimated"))
                total += ((actual / 60 if actual is not None else attempt["minutes_limit"]) + 1) * 0.10
    if total > 40:
        raise ValueError(f"GPU timeouts would reserve more than $40 ({total:.2f} USD)")


@app.local_entrypoint()
def select():
    from kairos.sweep_v4 import choose  # noqa: PLC0415

    paths = {r: results / r / "val.json" for r in v4.RECIPES}
    choice = choose(paths)
    signatures = []
    for path in paths.values():
        rows = json.loads(path.read_text(encoding="utf-8"))["results"]
        signatures.append([(r["id"], r["answer"]) for r in rows])
    if not all(signature == signatures[0] for signature in signatures):
        raise ValueError("The recipes did not score the same validation items")
    choice["split"] = v4.VAL
    choice["selected_utc"] = datetime.now(UTC).isoformat()
    with (results / "selection.json").open("x", encoding="utf-8") as out:
        json.dump(choice, out, indent=2)
        out.write("\n")
    sys.stdout.write(json.dumps(choice) + "\n")


@app.local_entrypoint()
def jobs(names: str, minutes: str, stages: str = "", selected: str = ""):
    items = names.split(",")
    limits = [int(m) for m in minutes.split(",")]
    if len(items) != len(limits) or len(set(items)) != len(items) or not set(items) <= NAMES:
        raise ValueError("Supply one timeout per distinct run name")
    plans = []
    for name, limit in zip(items, limits, strict=True):
        if not 1 <= limit <= 120:
            raise ValueError("GPU time limits must be between 1 and 120 minutes")
        if name in {"final", "rep1", "rep2"}:
            choice = json.loads((results / "selection.json").read_text(encoding="utf-8"))["recipe"]
            if selected != choice:
                raise ValueError("A refit must use the validation-selected recipe")
            recipe = selected
        else:
            recipe = name if name in v4.RECIPES else None
        default = (["val", "frozen"] if name == "base" else
                   ["train", "val"] if name in v4.RECIPES else ["train", "frozen"])
        phases = stages.split(",") if stages else default
        allowed = ({"val", "frozen", "general"} if name == "base" else
                   {"train", "val"} if name in v4.RECIPES else {"train", "frozen", "general"})
        if name in v4.RECIPES and phases == ["frozen"] and (results / "selection.json").is_file():
            allowed.add("frozen")
        if not set(phases) <= allowed or len(phases) != len(set(phases)):
            raise ValueError(f"Invalid phases for {name}")
        plans.append((name, recipe, phases, limit))
    check_budget(sum(limits) + len(plans))
    with ThreadPoolExecutor(max_workers=len(plans)) as pool:
        futures = [pool.submit(run_one, *p) for p in plans]
        if not all(f.result() for f in futures):
            raise RuntimeError("A run failed. See its local run record and stage log.")


@app.function(image=image, volumes={"/cache": volume}, secrets=v4.shared.secrets, cpu=1,
              memory=4096, timeout=600, retries=0, single_use_containers=True)
def publish_private(name, checkpoint):
    if name not in {"final", "rep1", "rep2"}:
        raise ValueError("Only the final checkpoint and its two registered repeats can be published")
    path = Path(checkpoint["path"])
    if not path.is_relative_to(STAGING) or path.name != name:
        raise ValueError("Unexpected adapter staging path")
    files = v4.shared.ADAPTER_FILES
    if {f: v4.digest(path / f) for f in files} != checkpoint["sha256"]:
        raise ValueError("Staged adapter differs from the training receipt")
    repo = "hocky/kairos-inkling2-mini-v4-lora" + ("" if name == "final" else f"-{name}")
    api = HfApi()
    if not api.repo_exists(repo, repo_type="model"):
        api.create_repo(repo, repo_type="model", private=True)
    info = api.model_info(repo, files_metadata=True)
    if not info.private:
        raise ValueError("The requested adapter destination is public")
    existing = {s.rfilename for s in info.siblings} & set(files)
    if existing and existing != set(files):
        raise ValueError("A partial adapter already exists at the destination")
    revision = info.sha
    if not existing:
        commit = api.upload_folder(repo_id=repo, folder_path=path, allow_patterns=files, parent_commit=info.sha,
                                   commit_message="Add validation-selected Kairos Inkling adapter")
        revision = commit.oid
    remote = Path(snapshot_download(repo, revision=revision, allow_patterns=files))
    verified = {f: v4.digest(remote / f) for f in files}
    if verified != checkpoint["sha256"] or not api.model_info(repo, revision=revision).private:
        raise ValueError("Private adapter verification failed")
    return {"repo": repo, "private": True, "revision": revision, "sha256": verified}


@app.local_entrypoint()
def publish(name: str):
    folder = results / name
    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    frozen = json.loads((folder / "frozen.json").read_text(encoding="utf-8"))
    if len(frozen["results"]) != 161:
        raise ValueError("Publishing requires the complete frozen evaluation")
    save(folder / "adapter.json", publish_private.remote(name, run["checkpoint"]))


@app.function(image=image, volumes={"/cache": volume}, cpu=1, memory=2048, timeout=180,
              retries=0, single_use_containers=True)
def clear_verified(receipts):
    paths = []
    for name, receipt in receipts.items():
        path = Path(receipt["path"])
        if path.parent.parent != STAGING or path.name != name or name not in NAMES - {"base"}:
            raise ValueError("A checkpoint is outside the task's staging directory")
        if not path.exists():
            continue
        if path.is_symlink() or path.parent.is_symlink() or path.resolve().parent.parent != STAGING.resolve():
            raise ValueError("A staging directory resolves outside the recorded location")
        if {p.name for p in path.iterdir()} != set(v4.shared.ADAPTER_FILES):
            raise ValueError("A staging directory contains unexpected files")
        if any((path / f).is_symlink() for f in v4.shared.ADAPTER_FILES):
            raise ValueError("A staged adapter file is a symlink")
        if {f: v4.digest(path / f) for f in v4.shared.ADAPTER_FILES} != receipt["sha256"]:
            raise ValueError("A staging receipt no longer matches")
        paths.append(path)
    for path in paths:
        for filename in v4.shared.ADAPTER_FILES:
            (path / filename).unlink()
        path.rmdir()
        if not any(path.parent.iterdir()):
            path.parent.rmdir()
    if STAGING.exists() and not any(STAGING.iterdir()):
        STAGING.rmdir()
    volume.commit()
    return {"cleared": [p.name for p in paths]}


@app.local_entrypoint()
def clear_staging():
    receipts = {}
    for path in results.glob("*/run.json"):
        record = json.loads(path.read_text(encoding="utf-8"))
        checkpoint = record.get("checkpoint")
        if not checkpoint or not Path(checkpoint["path"]).as_posix().startswith(STAGING.as_posix() + "/"):
            continue
        name = record["run"]
        score = "val.json" if name in v4.RECIPES else "frozen.json"
        if not (path.parent / score).is_file():
            raise ValueError(f"Missing evaluation for {name}")
        if name not in v4.RECIPES:
            hub = json.loads((path.parent / "adapter.json").read_text(encoding="utf-8"))
            if not hub["private"] or hub["sha256"] != checkpoint["sha256"]:
                raise ValueError(f"Missing verified private adapter for {name}")
        receipts[name] = checkpoint
    save(results / "staging-cleanup.json", clear_verified.remote(receipts))


@app.function(image=image, volumes={"/cache": volume}, cpu=8, memory=24576, timeout=1500,
              retries=0, single_use_containers=True)
def verify_image(model_dir):
    env = dict(os.environ, KAIROS_INKLING_SNAPSHOT=model_dir, HF_HUB_OFFLINE="1", TRANSFORMERS_VERBOSITY="error")
    checks = {
        "prompt_and_mask": [sys.executable, "-m", "pytest", "-q", "--tb=short", "--disable-warnings", "-c", "/dev/null",
                            "-p", "no:cacheprovider", "kairos/test_inkling_eval.py"],
        "lint": ["ruff", "check", "kairos/inkling.py", "kairos/modal_inkling.py", "kairos/test_inkling_eval.py"],
        "conventions": [sys.executable, "-m", "pytest", "-q", "--tb=line", "--disable-warnings", "-n", "4",
                        "--dist=loadfile", "-m", "cpu", "tests/cpu/conventions"],
    }
    output = {}
    with TemporaryDirectory() as tmp:
        for label, argv in checks.items():
            cwd = Path("/workspace")
            if label == "conventions" and not (cwd / "tests/cpu/conventions").is_dir():
                commit = "37fee13fca39a47b7ee4d3b357ec468f66b514ff"
                archive = Path(tmp) / "halo.tar.gz"
                url = f"https://codeload.github.com/whitecircle/halo/tar.gz/{commit}"
                urllib.request.urlretrieve(url, archive)
                with tarfile.open(archive) as tar:
                    tar.extractall(tmp, filter="data")
                cwd = Path(tmp) / f"halo-{commit}"
            try:
                limit = 1200 if label == "conventions" else 180
                run_env = dict(env, PYTHONPATH=str(cwd) + os.pathsep + env.get("PYTHONPATH", ""))
                if label == "conventions":
                    run_env.update({"GLOO_SOCKET_IFNAME": "lo", "OMP_NUM_THREADS": "1"})
                run = subprocess.run(argv, cwd=cwd, env=run_env, text=True, errors="replace",
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=limit, check=False)
                output[label] = {"returncode": run.returncode, "output": run.stdout}
            except subprocess.TimeoutExpired:
                output[label] = {"returncode": 124, "output": f"The CPU check exceeded {limit} seconds."}
    return output


@app.local_entrypoint()
def verify():
    inputs = json.loads((results / "inputs.json").read_text(encoding="utf-8"))
    checks = verify_image.remote(inputs["model_dir"])
    save(results / "image-checks.json", checks)
    sys.stdout.write(str({label: result["returncode"] for label, result in checks.items()}) + "\n")
    if any(result["returncode"] for result in checks.values()):
        raise RuntimeError("An image verification check failed. See image-checks.json.")
