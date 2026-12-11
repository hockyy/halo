# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: none on this branch (they are listed on the ft-hf entry, branch work)
- Team lead: @hockyy
- Branch of the public fork that holds the final code: ft-mistral

## What changed and why

Kairos finds the moment of a long live stream that made its chat laugh hardest, for the Poiesis clip scout. `kairos/`
builds the data from CC BY YouTube streams: exact labels from the chat replays (laugh messages counted with a 6 s lag;
a winner drew at least 2x the laughs of every other moment), each moment an ElevenLabs Scribe transcript with sounds,
pauses, speakers and loudness, and train and eval split by channel.

The model is Ministral 3 8B with a LoRA trained by Halo's SFT on four-way choices: `kairos/configs/sft-ministral3-8b-v4-lora.yaml`, 1 epoch at learning rate 1e-4 (recipe R2, chosen out of three on 7 validation channels),
on 2,493 training sets from 85 streams of 27 channels (v4/train). Halo itself is unchanged.

## Result

4-way accuracy on 161 held-out items (46 streams, 18 channels never in training; letters balanced, chance 0.25):
**0.410 for the base model, 0.478 fine-tuned.** Greedy decoding, at most 8 new tokens, seed 0, 3 repeats
with identical answers, 1x H100.

- 4-way accuracy, 161 eval items: 0.410 → 0.478
- 4-way accuracy, mean of three identical retrains (0.478, 0.503, 0.478): 0.410 → 0.487
- 4-way, the base's letter-balanced pick (read from the ranking scout, every letter position used equally) against the adapter's direct answer: 0.472 → 0.478
- 4-way, picked the busiest decoy (lower is better): 0.230 → 0.168
- ranking 46 held-out streams, clear-pair accuracy (stream mean): 0.684 → 0.679
- ranking, clear-pair accuracy, channel-macro: 0.707 → 0.696
- ranking, NDCG@3: 0.561 → 0.580
- general check: GSM8K 0.92 → 0.90, MMLU 0.67 → 0.67, format instructions 0.867 → 0.900

## How to reproduce

```bash
bash kairos/run_train_mistral.sh                                       # retrain the adapter (about 18 minutes on one H100)
bash kairos/run_eval.sh mistralai/Ministral-3-8B-Instruct-2512-BF16 hocky/kairos-ministral3-8b-v4-lora 0        # 4-way pick (official)
bash kairos/run_rank_eval.sh mistralai/Ministral-3-8B-Instruct-2512-BF16 hocky/kairos-ministral3-8b-v4-lora 0   # ranking (second)
```

The base model runs without the adapter argument. The retrained adapter is written to `checkpoints/kairos-ministral3-8b-v4-lora`;
`bash kairos/run_eval.sh mistralai/Ministral-3-8B-Instruct-2512-BF16 checkpoints/kairos-ministral3-8b-v4-lora 0` scores it.

## What it builds on

- mistralai/Ministral-3-8B-Instruct-2512-BF16 (base model, Apache-2.0)
- CC BY YouTube streams, credited in attribution.csv of hocky/kairos-laugh
- openai/gsm8k and cais/mmlu (the general check)

## Limits

- **Mostly letter-bias removal:** base direct 66/161, base letter-balanced pick (ranking scout) 76/161, adapter direct 77/161.
- **No ranking gain:** on the second benchmark the adapter does not beat its base.
- **Mostly English eval:** 12 of 161 items are Indonesian or Malay.
- **Labels** are what one stream's audience laughed at.
- **New items** need the ElevenLabs API (Scribe).

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @hockyy, 2026-12-11
