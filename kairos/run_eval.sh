#!/usr/bin/env bash
# The one command that scores a model on Kairos: it downloads the public eval set, then runs kairos/eval.py
# (greedy decoding, so every seed gives the same answers). Prints accuracy with a 95% interval; chance is 0.25.
#   bash kairos/run_eval.sh Qwen/Qwen3-4B-Instruct-2507                                    # the base model
#   bash kairos/run_eval.sh Qwen/Qwen3-4B-Instruct-2507 hocky/kairos-qwen3-4b-text-lora 0  # the fine-tune, seed 0
# KAIROS_SET picks the eval's form (the same 124 items in v1, vl and text9b):
#   v1 (default)  Scribe's transcripts                   data/eval/items.jsonl
#   vl            contact sheets and the transcripts     vl/eval/items.jsonl, with vl/eval/sheets/
#   text9b        the transcripts, for a vision model    data/eval/items.jsonl, --no-sheets
#   v2            YouTube's captions (other streams)     v2/eval/items.jsonl
set -euo pipefail
MODEL="${1:-Qwen/Qwen3-4B-Instruct-2507}"
ADAPTER="${2:-}"
SEED="${3:-0}"
DATA="${KAIROS_DATA:-data/kairos}"
SET="${KAIROS_SET:-v1}"
EXTRA=()
case "$SET" in
  v1)     ITEMS="data/eval/items.jsonl"; FIELD="nuance_text"; GET="$ITEMS" ;;
  vl)     ITEMS="vl/eval/items.jsonl";   FIELD="nuance_text"; GET="vl/eval/*" ;;
  text9b) ITEMS="data/eval/items.jsonl"; FIELD="nuance_text"; GET="$ITEMS"; EXTRA=(--no-sheets) ;;
  v2)     ITEMS="v2/eval/items.jsonl";   FIELD="asr_text";    GET="$ITEMS" ;;
  *) echo "unknown KAIROS_SET=$SET (v1, vl, text9b or v2)" >&2; exit 2 ;;
esac
hf download hocky/kairos-laugh --repo-type dataset --local-dir "$DATA" --include "$GET" > /dev/null
python kairos/eval.py --model "$MODEL" ${ADAPTER:+--adapter "$ADAPTER"} --items "$DATA/$ITEMS" --field "$FIELD" \
  --seed "$SEED" --batch 8 ${EXTRA[@]+"${EXTRA[@]}"}
