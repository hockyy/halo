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

Kairos teaches a small model which moment of a live stream made its chat laugh. `kairos/` builds the data from CC BY
YouTube streams:
- **Labels:** exact, from the chat replays. Laugh messages are counted with a 6 s lag, and the winner drew at least 2x
  the laughs of every decoy.
- **Decoys:** the same stream's other busy chat moments.
- **Moments:** each is an ElevenLabs Scribe transcript with sounds, pauses, speakers and loudness, and every candidate
  has the same shape.
- **Split:** train and eval are split by channel.

The model is Qwen3-4B-Instruct-2507 with a LoRA trained by Halo's SFT (`kairos/configs/sft-qwen3-4b-text-lora.yaml`).
Halo itself is unchanged.

## Result

4-way accuracy on 161 held-out items (46 streams, 18 channels never in training; letters balanced, chance 0.25):
**0.329 for the base model, 0.404 fine-tuned.** Greedy decoding, at most 8 new tokens, seed 0, 3 repeats with identical
answers, 1x H200.

- accuracy, 161 eval items: 0.329 → 0.404
- accuracy, the first release's 124 items: 0.347 → 0.411
- accuracy, 37 items from 14 streams added after training: 0.270 → 0.378
- picked the busiest decoy (lower is better): 0.186 → 0.224
- scout, Spearman rho of a stream's 16 moments against chat's laughs (46 streams): 0.196 → 0.245
- scout, top-3 yield: 0.564 → 0.560
- general check: GSM8K 0.91 → 0.94, MMLU 0.63 → 0.71, format instructions 0.967 → 0.967

## How to reproduce

```bash
bash kairos/run_train.sh                                                               # retrain the adapter
bash kairos/run_eval.sh Qwen/Qwen3-4B-Instruct-2507 hocky/kairos-qwen3-4b-text-lora 0  # score it
```

Both need 1 GPU and were measured on an H200: training takes about 9 minutes, the eval about 2. The base model runs
with `bash kairos/run_eval.sh Qwen/Qwen3-4B-Instruct-2507`.

## What it builds on

- Qwen/Qwen3-4B-Instruct-2507 (base model, Apache-2.0); Qwen3-VL-8B-Instruct (the vision variant's base); Qwen3-VL-4B-Instruct (masks the on-screen chat)
- CC BY YouTube streams, credited in attribution.csv of hocky/kairos-laugh
- openai/gsm8k and cais/mmlu (the general check)

## Limits

- **Not significant on its own:** +7.5 points, paired test p about 0.1; the 95% intervals of a 161-item eval overlap.
- **Narrow training data:** 38 streams of 14 channels, so the adapter partly memorizes their moments (training loss
  near zero); 17 more channels of YouTube captions did not help.
- **Mostly English eval:** 12 of 161 items are Indonesian or Malay.
- **Labels** are what one stream's audience laughed at.
- **New items** need the ElevenLabs API (Scribe).

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @hockyy, 2026-12-11
