# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: none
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

4-way accuracy on 124 held-out items (32 streams, 12 channels never in training; letters balanced, chance 0.25):
**0.371 for the base model, 0.403 fine-tuned.** Greedy decoding, at most 8 new tokens, seed 0, 3 repeats with identical
answers, 1x H200.

- accuracy, 124 eval items: 0.371 → 0.403
- picked the busiest decoy (lower is better): 0.202 → 0.234

## How to reproduce

```bash
bash kairos/run_eval.sh Qwen/Qwen3-4B-Instruct-2507 hocky/kairos-qwen3-4b-text-lora 0
```

It needs 1 GPU, was measured on an H200, and takes about 2 minutes. The base model runs with
`bash kairos/run_eval.sh Qwen/Qwen3-4B-Instruct-2507`. To retrain the adapter: `bash kairos/run_train.sh`.

## What it builds on

- Qwen/Qwen3-4B-Instruct-2507 (base model, Apache-2.0)
- CC BY YouTube streams, credited in data/attribution.csv of hocky/kairos-laugh

## Limits

- **Small gain:** +3.2 points, within the 95% intervals of a 124-item eval.
- **Narrow training data:** 38 streams of 14 channels, so the adapter partly memorizes their moments (training loss
  near zero).
- **Mostly English eval.**
- **Labels** are what one stream's audience laughed at.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @hockyy, 2026-12-11
