"""Reproduce the v4 development R1 letter comparator alone on its original H100 image."""

import json
import shutil
import subprocess
import time
from pathlib import Path

import modal

from kairos import modal_app as shared

app = modal.App("kairos-rank-r1")
image = shared.image
for module in ("modal_app.py", "modal_rank_r1.py"):
    image = image.add_local_file(shared.HERE / module, f"/workspace/kairos/{module}")
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REV = "cdbee75f17c01a7cc42f958dc650907174af0554"
DATA_REV = "976c20e10c1b9358959804663ade5e6bfb4f0eda"
DATA_FILE = "v4val/train/sft.jsonl"
PRIVATE = "hocky/kairos-work"

with shared.image.imports():
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download


@app.function(image=image, volumes={"/cache": shared.cache}, secrets=shared.secrets,
              gpu="H100", cpu=4, memory=49152, timeout=1200, retries=0, max_containers=1, single_use_containers=True)
def reproduce(tag: str):
    start = time.monotonic()
    api = HfApi()
    if not api.dataset_info(PRIVATE).private:
        raise RuntimeError("The comparator requires a private destination")
    bundle = Path("/tmp/rank-r1-bundle")
    bundle.mkdir()
    config = Path("/workspace/kairos/configs/sft-qwen3-4b-v4val-lora.yaml")
    shutil.copyfile(config, bundle / "config.yaml")
    dest = Path("/data/kairos") / DATA_FILE
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(hf_hub_download(shared.DATASET, DATA_FILE, repo_type="dataset", revision=DATA_REV), dest)
    if len(dest.read_text().splitlines()) != 1420:
        raise ValueError("R1 training file must contain 1,420 development items")
    snapshot_download(MODEL, revision=REV, local_files_only=True)
    out = Path("/tmp/kairos-rank-r1/checkpoints")
    cmd = ["env", "HF_HUB_OFFLINE=1", "HF_DATASETS_OFFLINE=1", "HF_DATASETS_CACHE=/tmp/kairos-rank-r1/datasets",
           "halo", "launch", "sft", str(config), "--", f"--output_dir={out}", f"--model_revision={REV}",
           "--learning_rate=0.0001", "--num_train_epochs=2", "--seed=0", "--push_to_hub=false", "--report_to=none"]
    print("Starting R1 on the original 1,420 development rows", flush=True)  # noqa: T201
    with (bundle / "train.log").open("w") as log:
        rc = subprocess.run(cmd, cwd="/workspace", stdout=log, stderr=subprocess.STDOUT, check=False).returncode
    if rc == 0:
        last = max(out.glob("checkpoint-[0-9]*"), key=lambda p: int(p.name.split("-")[-1]))
        state = json.loads((last / "trainer_state.json").read_text())
        if state["global_step"] != state["max_steps"]:
            raise RuntimeError("Incomplete R1 checkpoint")
        for name in (*shared.ADAPTER_FILES, "trainer_state.json"):
            shutil.copyfile(last / name, bundle / name)
    remote = f"rank/r1/{tag}"
    report = {"remote": remote, "model_revision": REV, "data_revision": DATA_REV, "returncode": rc,
              "training_command": cmd, "hardware": "H100", "seconds_before_upload": time.monotonic() - start}
    (bundle / "run.json").write_text(json.dumps(report, indent=2))
    info = api.upload_folder(repo_id=PRIVATE, repo_type="dataset", folder_path=bundle, path_in_repo=remote)
    return dict(report, revision=info.oid, gpu_seconds=time.monotonic() - start)


@app.local_entrypoint()
def main(tag: str, out: str):
    report = reproduce.remote(tag)
    path = Path(out)
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if report["returncode"]:
        raise RuntimeError("R1 training failed. See the private train.log")
