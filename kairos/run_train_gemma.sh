#!/usr/bin/env bash
# The ft-gemma entry: retrain the Gemma 4 E4B Kairos adapter with Halo SFT (v4 data; recipe R1, chosen on the
# validation channels: 2 epochs at learning rate 1e-4, seed 0). About 35 minutes on one H100.
#   bash kairos/run_train_gemma.sh [OUTPUT_DIR]
# Score it on the official 4-way pick with
#   bash kairos/run_eval.sh google/gemma-4-E4B-it OUTPUT_DIR 0
# and on the second benchmark, ranking, with
#   bash kairos/run_rank_eval.sh google/gemma-4-E4B-it OUTPUT_DIR 0
set -euo pipefail
KAIROS_SET=gemma-v4 exec bash "$(dirname "$0")/run_train.sh" "${1:-checkpoints/kairos-gemma4-e4b-v4-lora}"
