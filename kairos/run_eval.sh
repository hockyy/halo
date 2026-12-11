#!/usr/bin/env bash
# The one command that scores a model on Kairos: it downloads the public eval set, then runs kairos/eval.py
# (greedy decoding, so every seed gives the same answers). Prints accuracy with a 95% interval; chance is 0.25.
#   bash kairos/run_eval.sh Qwen/Qwen3-4B-Instruct-2507                                    # the base model
#   bash kairos/run_eval.sh Qwen/Qwen3-4B-Instruct-2507 hocky/kairos-qwen3-4b-text-lora 0  # the fine-tune, seed 0
set -euo pipefail
MODEL="${1:-Qwen/Qwen3-4B-Instruct-2507}"
ADAPTER="${2:-}"
SEED="${3:-0}"
DATA="${KAIROS_DATA:-data/kairos}"
hf download hocky/kairos-laugh data/eval/items.jsonl --repo-type dataset --local-dir "$DATA" > /dev/null
python kairos/eval.py --model "$MODEL" ${ADAPTER:+--adapter "$ADAPTER"} --items "$DATA/data/eval/items.jsonl" \
  --seed "$SEED" --batch 8
