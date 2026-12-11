#!/usr/bin/env bash
# Retrain a Kairos adapter from its recipe on the Halo image: it downloads the public training set to /data/kairos,
# the path the configs read, then runs Halo's SFT (seed 0, in the config).
#   bash kairos/run_train.sh [OUTPUT_DIR] [EPOCHS]
# KAIROS_SET picks the recipe:
#   v1 (default)  Qwen3-4B-Instruct-2507 reads Scribe's transcripts       kairos/configs/sft-qwen3-4b-text-lora.yaml
#   vl            Qwen3.5-9B sees contact sheets and reads the transcripts kairos/configs/sft-qwen3.5-9b-vl-lora.yaml
#   text9b        Qwen3.5-9B reads the transcripts only (vl's ablation)    kairos/configs/sft-qwen3.5-9b-text-lora.yaml
#   v2            Qwen3-4B-Instruct-2507 reads YouTube's captions only     kairos/configs/sft-qwen3-4b-asr-lora.yaml
set -euo pipefail
SET="${KAIROS_SET:-v1}"
case "$SET" in
  v1)     PART="data/train/*"; CONFIG="kairos/configs/sft-qwen3-4b-text-lora.yaml" ;;
  vl)     PART="vl/train/*";   CONFIG="kairos/configs/sft-qwen3.5-9b-vl-lora.yaml" ;;
  text9b) PART="data/train/*"; CONFIG="kairos/configs/sft-qwen3.5-9b-text-lora.yaml" ;;
  v2)     PART="v2/train/*";   CONFIG="kairos/configs/sft-qwen3-4b-asr-lora.yaml" ;;
  *) echo "unknown KAIROS_SET=$SET (v1, vl, text9b or v2)" >&2; exit 2 ;;
esac
OUT="${1:-checkpoints/kairos-$SET-lora}"
EPOCHS="${2:-}"
hf download hocky/kairos-laugh --repo-type dataset --local-dir /data/kairos --include "$PART" > /dev/null
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  halo launch sft "$CONFIG" -- --output_dir="$OUT" --report_to=none ${EPOCHS:+--num_train_epochs="$EPOCHS"}
