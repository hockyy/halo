# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: modal, lovable, openrouter
- Team lead: @hockyy
- Branch of the public fork that holds the final code: work

## What changed and why

Kairos finds the moment of a long live stream that made its chat laugh hardest, for the Poiesis clip scout. `kairos/`
builds the data from CC BY YouTube streams:
- **Labels:** exact, from the chat replays. Laugh messages are counted with a 6 s lag, and a winner drew at least 2x the
  laughs of every other moment.
- **Moments:** each is an ElevenLabs Scribe transcript with sounds, pauses, speakers and loudness.
- **Split:** train and eval are split by channel.

The model is Qwen3-4B-Instruct-2507 with a LoRA trained by Halo's SFT on four-way choices
(`kairos/configs/sft-qwen3-4b-text-lora.yaml`; 38 streams of 14 channels). Halo itself is unchanged. Our other
entries are Ministral 3 8B (branch ft-mistral), Gemma 4 E4B (branch ft-gemma)
and Inkling 2 Mini (branch ft-inkling).

## Result

4-way accuracy on 161 held-out items (46 streams, 18 channels never in training; letters balanced, chance 0.25):
**0.329 for the base model, 0.404 fine-tuned.** Greedy decoding, at most 8 new tokens, seed 0, 3 repeats with identical
answers, 1x H200.

- 4-way accuracy, 37 items from 14 streams added after training: 0.270 → 0.378
- 4-way, picked the busiest decoy (lower is better): 0.186 → 0.224
- 4-way accuracy, mean of six identical retrains of the recipe: 0.329 → 0.340
- ranking 46 held-out streams, clear-pair accuracy (stream mean): 0.653 → 0.651
- ranking, clear-pair accuracy, channel-macro: 0.702 → 0.680
- ranking, NDCG@3: 0.535 → 0.492
- ranking, the 4-way winner ranked first among its four (161 items): 0.410 → 0.435
- general check: GSM8K 0.91 → 0.94, MMLU 0.63 → 0.71, format instructions 0.967 → 0.967

## How to reproduce

```bash
bash kairos/run_train.sh                                                                     # retrain the adapter
bash kairos/run_eval.sh Qwen/Qwen3-4B-Instruct-2507 hocky/kairos-qwen3-4b-text-lora 0        # 4-way pick (official)
bash kairos/run_rank_eval.sh Qwen/Qwen3-4B-Instruct-2507 hocky/kairos-qwen3-4b-text-lora 0   # ranking (second)
```

All need 1 GPU and were measured on an H200; training takes about 9 minutes. The base model runs without the adapter
argument. The retrained adapter is written to `checkpoints/kairos-v1-lora`;
`bash kairos/run_eval.sh Qwen/Qwen3-4B-Instruct-2507 checkpoints/kairos-v1-lora 0` scores it.

## What it builds on

- Qwen/Qwen3-4B-Instruct-2507 (base model, Apache-2.0); Qwen3-VL-8B-Instruct (the vision variant's base); Qwen3-VL-4B-Instruct and Qwen3-VL-8B-Instruct (mask the on-screen chat)
- CC BY YouTube streams, credited in attribution.csv of hocky/kairos-laugh
- openai/gsm8k and cais/mmlu (the general check)

## Limits

- **Small, mostly letter-bias gain:** +7.5 points is not significant on its own (paired test, p about 0.1), and most of
  it comes from removing the base model's letter bias.
- **Unstable recipe:** six identical retrains scored 0.211-0.429 on the 4-way pick (mean 0.340, base 0.329).
- **No ranking gain:** on the second benchmark the adapter does not beat its base (0.653 → 0.651).
- **Narrow training data:** 38 streams of 14 channels.
- **Mostly English eval:** 12 of 161 items are Indonesian or Malay.
- **Labels** are what one stream's audience laughed at.
- **New items** need the ElevenLabs API (Scribe).

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @hockyy, 2026-12-11
