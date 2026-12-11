#!/usr/bin/env bash
# Retrain a Kairos adapter from its recipe on the Halo image: it downloads the public training set to /data/kairos,
# the path the configs read, then runs Halo's SFT (seed 0, in the config).
#   bash kairos/run_train.sh [OUTPUT_DIR] [EPOCHS]
# KAIROS_SET picks the recipe:
#   v1 (default)  Qwen3-4B-Instruct-2507, Scribe's transcripts          kairos/configs/sft-qwen3-4b-text-lora.yaml
#   vl8           Qwen3-VL-8B-Instruct, contact sheets + transcripts    kairos/configs/sft-qwen3-vl-8b-lora.yaml
#   vl            Qwen3.5-9B, contact sheets + transcripts (*)          kairos/configs/sft-qwen3.5-9b-vl-lora.yaml
#   text9b        Qwen3.5-9B, transcripts (*)                           kairos/configs/sft-qwen3.5-9b-text-lora.yaml
#   v3            Qwen3-4B-Instruct-2507, v3 data (Scribe + captions)   kairos/configs/sft-qwen3-4b-v3-lora.yaml
#   ministral     Ministral 3 8B, Scribe's transcripts                  kairos/configs/sft-ministral3-8b-text-lora.yaml
#   gemma         Gemma 4 E4B, Scribe's transcripts                     kairos/configs/sft-gemma4-e4b-text-lora.yaml
#   ministral-v4  Ministral 3 8B, v4 data, 1 epoch (ft-mistral entry)   kairos/configs/sft-ministral3-8b-v4-lora.yaml
#   gemma-v4      Gemma 4 E4B, v4 data, 2 epochs (ft-gemma entry)       kairos/configs/sft-gemma4-e4b-v4-lora.yaml
#   v2            Qwen3-4B-Instruct-2507, YouTube's captions only       kairos/configs/sft-qwen3-4b-asr-lora.yaml
# (*) Qwen3.5's gated-delta-rule backward refuses Hopper under the hopper image's Triton: train these on a B200 with
#     public.ecr.aws/whitecircle/halo:blackwell-1.3.0.
set -euo pipefail
SET="${KAIROS_SET:-v1}"
case "$SET" in
  v1)        PART="data/train/*"; CONFIG="kairos/configs/sft-qwen3-4b-text-lora.yaml" ;;
  vl8)       PART="vl/train/*";   CONFIG="kairos/configs/sft-qwen3-vl-8b-lora.yaml" ;;
  vl)        PART="vl/train/*";   CONFIG="kairos/configs/sft-qwen3.5-9b-vl-lora.yaml" ;;
  text9b)    PART="data/train/*"; CONFIG="kairos/configs/sft-qwen3.5-9b-text-lora.yaml" ;;
  v3)        PART="v3/train/*";   CONFIG="kairos/configs/sft-qwen3-4b-v3-lora.yaml" ;;
  ministral) PART="data/train/*"; CONFIG="kairos/configs/sft-ministral3-8b-text-lora.yaml" ;;
  gemma)     PART="data/train/*"; CONFIG="kairos/configs/sft-gemma4-e4b-text-lora.yaml" ;;
  ministral-v4) PART="v4/train/*"; CONFIG="kairos/configs/sft-ministral3-8b-v4-lora.yaml" ;;
  gemma-v4)  PART="v4/train/*";   CONFIG="kairos/configs/sft-gemma4-e4b-v4-lora.yaml" ;;
  v2)        PART="v2/train/*";   CONFIG="kairos/configs/sft-qwen3-4b-asr-lora.yaml" ;;
  *) echo "unknown KAIROS_SET=$SET" >&2; exit 2 ;;
esac
OUT="${1:-checkpoints/kairos-$SET-lora}"
EPOCHS="${2:-}"
hf download hocky/kairos-laugh --repo-type dataset --local-dir /data/kairos --include "$PART" > /dev/null
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  halo launch sft "$CONFIG" -- --output_dir="$OUT" --report_to=none ${EPOCHS:+--num_train_epochs="$EPOCHS"}
# Halo keeps the final adapter in the last checkpoint-N/ folder; copy it up so OUT itself is the adapter:
#   bash kairos/run_eval.sh <base model> "$OUT" 0
LAST="$(ls -d "$OUT"/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -1)"
if [ -n "$LAST" ] && [ ! -f "$OUT/adapter_config.json" ]; then
  cp "$LAST"/adapter_config.json "$LAST"/adapter_model.safetensors "$OUT"/
fi
echo "adapter: $OUT"
