#!/usr/bin/env bash
# The ft-mistral entry: retrain the Ministral 3 8B Kairos adapter with Halo SFT (v4 data; recipe R2, chosen on the
# validation channels: 1 epoch at learning rate 1e-4, seed 0). About 18 minutes on one H100.
#   bash kairos/run_train_mistral.sh [OUTPUT_DIR]
# Score it on the official 4-way pick with
#   bash kairos/run_eval.sh mistralai/Ministral-3-8B-Instruct-2512-BF16 OUTPUT_DIR 0
# and on the second benchmark, ranking, with
#   bash kairos/run_rank_eval.sh mistralai/Ministral-3-8B-Instruct-2512-BF16 OUTPUT_DIR 0
set -euo pipefail
KAIROS_SET=ministral-v4 exec bash "$(dirname "$0")/run_train.sh" "${1:-checkpoints/kairos-ministral3-8b-v4-lora}"
