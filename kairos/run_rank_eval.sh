#!/usr/bin/env bash
# bash kairos/run_rank_eval.sh MODEL [ADAPTER] [SEED]
# Also accepts an adapter alone, --seed N, --moments DIR, --items FILE, and --scorer NAME.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="$here${PYTHONPATH:+:$PYTHONPATH}"
model="${1:?Pass a base model or a PEFT adapter}"
shift
adapter=""
adapter_revision=""
seed=0
if (($#)) && [[ "$1" != --* ]]; then adapter="$1"; shift; fi
if (($#)) && [[ "$1" != --* ]]; then seed="$1"; shift; fi
scorer="${KAIROS_RANK_SCORER:-auto}"
moments=""
items=""
while (($#)); do
  case "$1" in
    --seed) seed="$2"; shift 2 ;;
    --adapter-revision) adapter_revision="$2"; shift 2 ;;
    --scorer) scorer="$2"; shift 2 ;;
    --moments) moments="$2"; shift 2 ;;
    --items) items="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done
revision=ca6859a341e1f59b3c0a777b2ba53ab23cc57f2c
data="${KAIROS_DATA:-${XDG_CACHE_HOME:-$HOME/.cache}/kairos-rank/$revision}"
out="${KAIROS_RANK_OUT:-$(mktemp -d)}"
mkdir -p "$out"
if [[ -z "$moments" ]]; then
  split="${KAIROS_RANK_SPLIT:-eval}"
  case "$split" in val|eval) ;; *) echo "Unknown ranking split: $split" >&2; exit 2 ;; esac
  moments="$data/rank/$split"
  if [[ ! -f "$moments/streams.json" ]]; then
    hf download hocky/kairos-laugh --revision "$revision" --repo-type dataset \
      --local-dir "$data" --include "rank/$split/*" >/dev/null
  fi
  if [[ "$split" == eval && -z "$items" ]]; then
    items="$data/v3/eval/items.jsonl"
    if [[ ! -f "$items" ]]; then
      hf download hocky/kairos-laugh v3/eval/items.jsonl --revision "$revision" --repo-type dataset \
        --local-dir "$data" >/dev/null
    fi
  fi
fi
opts=(--model "$model" --scorer "$scorer" --seed "$seed" --moments "$moments" --out "$out/scores.json")
if [[ -n "$adapter" ]]; then opts+=(--adapter "$adapter"); fi
if [[ -n "$adapter_revision" ]]; then opts+=(--adapter-revision "$adapter_revision"); fi
python -m kairos.rank_eval "${opts[@]}"
metrics=(--scout "$out/scores.json" --moments "$moments" --out "$out/metrics.json")
if [[ -n "$items" ]]; then metrics+=(--items "$items"); fi
python -m kairos.rank_metrics "${metrics[@]}"
echo "Scores and metrics: $out"
