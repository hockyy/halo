#!/usr/bin/env bash
# The one command that scores a model on Kairos: it downloads the public eval set, then runs kairos/eval.py
# (greedy decoding, so every seed gives the same answers). Prints accuracy with a 95% interval; chance is 0.25.
#   bash kairos/run_eval.sh MODEL [ADAPTER] [SEED]
#   bash kairos/run_eval.sh Qwen/Qwen3-4B-Instruct-2507                                    # a base model
#   bash kairos/run_eval.sh Qwen/Qwen3-4B-Instruct-2507 hocky/kairos-qwen3-4b-text-lora 0  # with its adapter, seed 0
# KAIROS_SET picks the eval (v3 and v3vl hold the same 161 items, 18 held-out channels; v1 and vl hold 124 of them):
#   v3 (default)  161 items, Scribe's transcripts                  v3/eval/items.jsonl
#   v3vl          161 items, contact sheets and the transcripts    v3vl/eval/ (items and sheets)
#   v1            124 items, Scribe's transcripts                  data/eval/items.jsonl
#   vl            124 items, contact sheets and the transcripts    vl/eval/ (items and sheets)
#   v2            other streams, YouTube's captions                v2/eval/items.jsonl
# A vision model scores on the transcripts alone with KAIROS_EXTRA=--no-sheets.
set -euo pipefail
MODEL="${1:-Qwen/Qwen3-4B-Instruct-2507}"
ADAPTER="${2:-}"
SEED="${3:-0}"
DATA="${KAIROS_DATA:-data/kairos}"
SET="${KAIROS_SET:-v3}"
# The text sets carry no contact sheets, so they always run with --no-sheets: the same prompt for every model
# (Gemma 4 and Ministral 3 need it to take their text path; for Qwen it changes nothing).
case "$SET" in
  v3)   ITEMS="v3/eval/items.jsonl";   FIELD="nuance_text"; GET="$ITEMS"; TEXT="--no-sheets" ;;
  v3vl) ITEMS="v3vl/eval/items.jsonl"; FIELD="nuance_text"; GET="v3vl/eval/*"; TEXT="" ;;
  v1)   ITEMS="data/eval/items.jsonl"; FIELD="nuance_text"; GET="$ITEMS"; TEXT="--no-sheets" ;;
  vl)   ITEMS="vl/eval/items.jsonl";   FIELD="nuance_text"; GET="vl/eval/*"; TEXT="" ;;
  v2)   ITEMS="v2/eval/items.jsonl";   FIELD="asr_text";    GET="$ITEMS"; TEXT="--no-sheets" ;;
  *) echo "unknown KAIROS_SET=$SET (v3, v3vl, v1, vl or v2)" >&2; exit 2 ;;
esac
hf download hocky/kairos-laugh --repo-type dataset --local-dir "$DATA" --include "$GET" > /dev/null
# shellcheck disable=SC2086
python kairos/eval.py --model "$MODEL" ${ADAPTER:+--adapter "$ADAPTER"} --items "$DATA/$ITEMS" --field "$FIELD" \
  --seed "$SEED" --batch 8 $TEXT ${KAIROS_EXTRA:-}
