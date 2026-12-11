#!/usr/bin/env bash
# Retrain the Kairos adapter from its recipe on the Halo image (one H200 took about 8 minutes): it downloads the public
# training set to /data/kairos, the path the config reads, then runs Halo's SFT with seed 0.
#   bash kairos/run_train.sh [OUTPUT_DIR]
set -euo pipefail
OUT="${1:-checkpoints/kairos-qwen3-4b-text-lora}"
hf download hocky/kairos-laugh --repo-type dataset --local-dir /data/kairos --include "data/train/*" > /dev/null
halo launch sft kairos/configs/sft-qwen3-4b-text-lora.yaml -- --output_dir="$OUT" --report_to=none
