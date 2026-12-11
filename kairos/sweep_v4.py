"""Launch the budgeted v4 Modal sweep after `modal run -q -m kairos.modal_v4::warm`."""

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path

from kairos import modal_v4 as workers

app = workers.app
# Minutes per GPU call, in the order base, R1, R2, R3, final.
LIMITS = {
    "qwen3-4b": (13, 17, 12, 17, 35),
    "qwen3.5-9b": (16, 23, 15, 23, 43),
    "gemma4-e4b": (17, 32, 20, 32, 57),
    "ministral3-8b": (17, 34, 21, 34, 61),
}
RUNS = ("base", *workers.RECIPES, "final")
RATES = {"H100": 4.0, "B200": 6.25}


def progress(message):
    sys.stdout.write(message + "\n")
    sys.stdout.flush()


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def hardware(key):
    return "B200" if key == "qwen3.5-9b" else "H100"


def choose(val_files):
    scores = {}
    for recipe in workers.RECIPES:
        result = json.loads(val_files[recipe].read_text(encoding="utf-8"))
        rows, summary = result["results"], result["summary"]
        if len(rows) != 128 or summary["items"] != 128 or len({r["id"] for r in rows}) != 128:
            raise ValueError(f"Incomplete validation predictions for {recipe}")
        scores[recipe] = sum(row["got"] == row["answer"] for row in rows)
    chosen = max(workers.RECIPES, key=lambda r: (scores[r], -workers.RECIPES[r][1]))
    return {"recipe": chosen, "correct": scores, "n": 128,
            "rule": "Most correct on v4val/val, then fewer epochs, then declared recipe order."}


def run_gpu(folder, key, run, recipe, inputs, attempt):
    folder.mkdir(parents=True)
    device = hardware(key)
    limit = LIMITS[key][RUNS.index(run)]
    rate = RATES[device]
    state = {"model": workers.MODELS[key], "run": run, "recipe": recipe, "gpu": device, "hourly_usd": rate,
             "gpu_timeout_seconds": limit * 60, "image": workers.BLACKWELL if device == "B200" else workers.shared.IMAGE,
             "model_revision": inputs["models"][key], "dataset_revision": workers.DATA_REVISION,
             "seed": 0, "seconds": {}, "commands": {}, "status": "submitted"}
    if recipe:
        state["learning_rate"], state["epochs"] = workers.RECIPES[recipe]
    started = None
    path = folder / "run.json"
    write_json(path, state)
    fn = workers.blackwell_job if device == "B200" else workers.hopper_job
    before = time.monotonic()
    try:
        for kind, stage, value in fn.with_options(timeout=limit * 60).remote_gen(
                key, run, recipe, inputs["data"], state["model_revision"], attempt):
            if kind == "line":
                if stage not in state["commands"] and value.startswith("$ "):
                    state["commands"][stage] = value.splitlines()[0][2:]
                    state["stage"] = stage
                    write_json(path, state)
                with (folder / f"{stage}.log").open("a", encoding="utf-8", newline="\n") as log:
                    log.write(value)
            elif kind == "result":
                (folder / f"{stage}.json").write_text(value, encoding="utf-8")
                progress(f"Saved {key}/{run}/{stage}")
            elif kind == "start":
                started = value
                state["started_utc"] = datetime.fromtimestamp(value, UTC).isoformat()
                state["status"] = "running"
                write_json(path, state)
            elif kind == "error":
                state["error"] = value
            elif kind == "seconds":
                state["seconds"][stage] = round(value, 3)
            elif kind == "checkpoint":
                state["checkpoint"] = value
                write_json(path, state)
            else:
                state[stage] = value
        if "error" in state:
            raise RuntimeError(state["error"])
        expected = {"frozen", "fresh", "scout", "general"} if run == "final" else {"val", "frozen"}
        if run == "base":
            expected.update({"fresh", "scout", "general"})
        if "gpu" not in state["seconds"] or not all((folder / f"{s}.json").is_file() for s in expected):
            raise RuntimeError("GPU call ended with missing outputs")
        state["status"] = "complete"
    except Exception as exc:
        state["status"] = "failed"
        state.setdefault("error", workers.clean_error(exc))
        if "gpu" not in state["seconds"] and started is not None:
            state["seconds"]["gpu"] = round(min(max(time.time() - started, 0), limit * 60), 3)
            state["gpu_time_estimated_from_start"] = True
        progress(f"Failed {key}/{run}: {state['error']}")
    finally:
        state["seconds"]["wall"] = round(time.monotonic() - before, 3)
        seconds = state["seconds"].get("gpu")
        state["estimated_gpu_usd"] = round(seconds * rate / 3600, 5) if seconds is not None else None
        write_json(path, state)
    return state


def model_branch(root, key, inputs, attempt):
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = {pool.submit(run_gpu, root / key / r, key, r, None if r == "base" else r, inputs, attempt): r
                for r in RUNS[:-1]}
        sweeps = {}
        final = None
        for future in as_completed(jobs):
            r = jobs[future]
            state = future.result()
            if r != "base":
                sweeps[r] = state["status"]
            if len(sweeps) == len(workers.RECIPES) and final is None and all(s == "complete" for s in sweeps.values()):
                choice = choose({r: root / key / r / "val.json" for r in workers.RECIPES})
                write_json(root / key / "selection.json", choice)
                recipe = choice["recipe"]
                progress(f"Selected {key} {recipe} on validation: {choice['correct']}")
                final = pool.submit(run_gpu, root / key / "final", key, "final", recipe, inputs, attempt)
        if final:
            state = final.result()
            if "checkpoint" in state:
                try:
                    published = workers.publish_adapter.remote(key, state["checkpoint"])
                    write_json(root / key / "adapter.json", published)
                    progress(f"Verified private adapter {key} at {published['revision']}")
                except Exception as exc:
                    write_json(root / key / "adapter-error.json", {"error": workers.clean_error(exc)})
            return state["status"]
        return "incomplete sweep"


@app.local_entrypoint()
def main(results_dir: str = ""):
    root = Path(results_dir) if results_dir else workers.RESULTS
    inputs = json.loads((root / "inputs.json").read_text(encoding="utf-8"))
    if "data" not in inputs or inputs["data"]["dataset_revision"] != workers.DATA_REVISION:
        raise ValueError("Pinned task and general-check inputs must be prepared first")
    attempt = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    max_cost = sum(sum(limits) / 60 * RATES[hardware(key)] for key, limits in LIMITS.items())
    if max_cost >= 42:
        raise ValueError("GPU call timeouts leave insufficient startup margin below $45")
    if any((root / key).exists() for key in workers.MODELS):
        raise FileExistsError("A model run already exists in this result directory")
    write_json(root / "plan.json", {"attempt": attempt, "rates_usd_per_hour": RATES,
               "max_gpu_call_cost_usd": round(max_cost, 4), "budget_usd": 45, "timeouts_minutes": LIMITS,
               "timeout_order": RUNS, "recipes_lr_epochs": workers.RECIPES, "seed": 0,
               "selection": "validation correct count, fewer epochs, declaration order"})
    progress(f"Starting parallel model runs; GPU function timeouts sum to ${max_cost:.2f}")
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = {pool.submit(model_branch, root, key, inputs, attempt): key for key in workers.MODELS
                if key in inputs["models"]}
        for job in as_completed(jobs):
            key = jobs[job]
            try:
                progress(f"Finished {key}: {job.result()}")
            except Exception as exc:
                write_json(root / key / "branch-error.json", {"error": workers.clean_error(exc)})
                progress(f"Stopped {key}: {workers.clean_error(exc)}")
