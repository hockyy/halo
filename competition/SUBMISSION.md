# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gemma
- Model: google/gemma-4-E4B-it
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: none on this branch (they are listed on the ft-hf entry, branch work)
- Team lead: @hockyy
- Branch of the public fork that holds the final code: ft-gemma

## What changed and why

Kairos finds the moment of a long live stream that made its chat laugh hardest, for the Poiesis clip scout. `kairos/`
builds the data from CC BY YouTube streams: exact labels from the chat replays (laugh messages counted with a 6 s lag;
a winner drew at least 2x the laughs of every other moment), each moment an ElevenLabs Scribe transcript with sounds,
pauses, speakers and loudness, and train and eval split by channel.

The model is Gemma 4 E4B with a LoRA trained by Halo's SFT on four-way choices: `kairos/configs/sft-gemma4-e4b-v4-lora.yaml`, 2 epochs at learning rate 1e-4 (recipe R1, chosen out of three on 7 validation channels),
on 2,493 training sets from 85 streams of 27 channels (v4/train). Halo itself is unchanged.

## Result

4-way accuracy on 161 held-out items (46 streams, 18 channels never in training; letters balanced, chance 0.25):
**0.453 for the base model, 0.429 fine-tuned.** Greedy decoding, at most 8 new tokens, seed 0, 3 repeats
with identical answers, 1x H100.

- 4-way accuracy, 161 eval items: 0.453 → 0.429
- 4-way, the base's letter-balanced pick (read from the ranking scout, every letter position used equally) against the adapter's direct answer: 0.472 → 0.429
- 4-way, picked the busiest decoy (lower is better): 0.199 → 0.255
- ranking 46 held-out streams, clear-pair accuracy (stream mean): 0.715 → 0.643
- ranking, clear-pair accuracy, channel-macro: 0.727 → 0.668
- ranking, NDCG@3: 0.614 → 0.544
- general check: GSM8K 0.86 → 0.87, MMLU 0.69 → 0.72, format instructions 0.867 → 0.900

## How to reproduce

```bash
bash kairos/run_train_gemma.sh                                       # retrain the adapter (about 35 minutes on one H100)
bash kairos/run_eval.sh google/gemma-4-E4B-it hocky/kairos-gemma4-e4b-v4-lora 0        # 4-way pick (official)
bash kairos/run_rank_eval.sh google/gemma-4-E4B-it hocky/kairos-gemma4-e4b-v4-lora 0   # ranking (second)
```

The base model runs without the adapter argument. The retrained adapter is written to `checkpoints/kairos-gemma4-e4b-v4-lora`;
`bash kairos/run_eval.sh google/gemma-4-E4B-it checkpoints/kairos-gemma4-e4b-v4-lora 0` scores it.

## What it builds on

- google/gemma-4-E4B-it (base model, Apache-2.0)
- CC BY YouTube streams, credited in attribution.csv of hocky/kairos-laugh
- openai/gsm8k and cais/mmlu (the general check)

## Limits

- **A negative result:** worse than its base on both benchmarks.
- **Mostly English eval:** 12 of 161 items are Indonesian or Malay.
- **Labels** are what one stream's audience laughed at.
- **New items** need the ElevenLabs API (Scribe).

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @hockyy, 2026-12-11
