#!/usr/bin/env bash
# Refit the Kairos Inkling letter adapter on one H200 in public.ecr.aws/whitecircle/halo:hopper-1.3.0.
#   bash kairos/run_train_inkling.sh [OUTPUT_DIR] [HALO_OVERRIDES...]
set -euo pipefail
cd "$(dirname "$0")/.."
split="${KAIROS_SPLIT:-v4}"
case "$split" in v4|v4val) ;; *) echo "Expected v4 or v4val" >&2; exit 2 ;; esac
output="${1:-/tmp/kairos-inkling2-mini-v4-lora}"
if (( $# )); then shift; fi
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python kairos/inkling.py "$split"
halo launch sft "kairos/configs/sft-inkling2-mini-${split}-lora.yaml" -- \
  "--output_dir=$output" --push_to_hub=false --report_to=none "$@"
# Halo keeps the final adapter in the last checkpoint-N/ folder; copy it up so the output folder is the adapter:
#   bash kairos/run_eval.sh thinkingmachines/Inkling-2-Mini "$output" 0
last="$(ls -d "$output"/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -1)"
if [ -n "$last" ] && [ ! -f "$output/adapter_config.json" ]; then
  cp "$last"/adapter_config.json "$last"/adapter_model.safetensors "$output"/
fi
echo "adapter: $output"
