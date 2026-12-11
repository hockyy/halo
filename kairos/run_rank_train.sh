#!/usr/bin/env bash
# bash kairos/run_rank_train.sh [OUT] [CONFIG] [Halo overrides...]
# KAIROS_RANK_SPLIT=dev|full, KAIROS_RANK_CAP=capped|uncapped, KAIROS_RANK_ARM=a|b|c|d.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="$here/..${PYTHONPATH:+:$PYTHONPATH}"
out="$(realpath -m "${1:-checkpoints/kairos-qwen3-4b-ranker}")"
config="$(realpath "${2:-$here/configs/rm-qwen3-4b-ranker.yaml}")"
if (($# > 0)); then shift; fi
if (($# > 0)); then shift; fi
data="${KAIROS_DATA:-/data/kairos}"
part="rank/${KAIROS_RANK_SPLIT:-dev}/${KAIROS_RANK_CAP:-capped}.jsonl"
pairs="${KAIROS_RANK_PAIRS:-$data/$part}"
if [[ ! -f "$pairs" ]]; then
  if [[ -n "${KAIROS_RANK_PAIRS:-}" ]]; then echo "Missing pair file: $pairs" >&2; exit 1; fi
  hf download hocky/kairos-laugh "$part" --repo-type dataset --local-dir "$data" >/dev/null
fi
if [[ -e "$out/adapter_config.json" ]] || compgen -G "$out/checkpoint-*" >/dev/null; then
  echo "Output already contains training artifacts: $out" >&2
  exit 1
fi
work="$(mktemp -d)"
trap 'rm -f "$work/recipe.yaml" "$work/train.log" "$work/pairs.jsonl"; rmdir "$work"' EXIT
# Halo's CLI parser cannot override the union-typed dataset field. Preserve the resolved recipe with the run.
python - "$config" "$pairs" "$out" "$work" "${KAIROS_RANK_ARM:-}" <<'PY'
import json
import sys
from pathlib import Path
import yaml
from kairos.rank_input import ARMS

config, pairs, out, work = map(Path, sys.argv[1:5])
arm = sys.argv[5]
recipe = yaml.safe_load(config.read_text())
if arm:
    recipe["learning_rate"] = ARMS[arm]
    if arm == "d":
        with pairs.open() as source, (work / "pairs.jsonl").open("w") as dest:
            for line in source:
                if line.strip():
                    dest.write(json.dumps(dict(json.loads(line), margin=0.0), ensure_ascii=False) + "\n")
        pairs = work / "pairs.jsonl"
recipe.update(dataset=str(pairs.resolve()), output_dir=str(out))
(work / "recipe.yaml").write_text(yaml.safe_dump(recipe, sort_keys=False))
PY
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  halo launch reward/reward-model "$work/recipe.yaml" --nproc 1 -- \
    --log_level=info --report_to=none "$@" 2>&1 | tee "$work/train.log"
cp "$work/recipe.yaml" "$work/train.log" "$out/"

# Require Halo's completed final step. An older checkpoint can exist after an interrupted save.
python - "$out" "$pairs" <<'PY'
import json
import re
import shutil
import sys
from pathlib import Path

out = Path(sys.argv[1])
with Path(sys.argv[2]).open() as source:
    expected = sum(1 for line in source if line.strip())
matches = re.findall(r"Num examples\s*=\s*([\d,]+)", (out / "train.log").read_text(errors="replace"))
if not matches or int(matches[0].replace(",", "")) != expected:
    raise RuntimeError(f"Trainer's post-preprocessing count {matches[:1]} differs from {expected}")
(out / "row-count.json").write_text(json.dumps({"input": expected, "trainer": expected}) + "\n")
checkpoints = [p for p in out.glob("checkpoint-*") if p.name.removeprefix("checkpoint-").isdigit()]
if not checkpoints:
    raise RuntimeError("Halo did not save a checkpoint")
last = max(checkpoints, key=lambda p: int(p.name.split("-")[-1]))
state = json.loads((last / "trainer_state.json").read_text())
if state["global_step"] != state["max_steps"] or state["global_step"] != int(last.name.split("-")[-1]):
    raise RuntimeError(f"Incomplete final checkpoint: {last.name}")
for name in ("adapter_model.safetensors", "adapter_config.json"):
    shutil.copyfile(last / name, out / name)
print(f"Saved final adapter at step {state['global_step']} to {out}")
PY
