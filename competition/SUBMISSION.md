# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: none on this branch (they are listed on the ft-hf entry, branch work)
- Team lead: @hockyy
- Branch of the public fork that holds the final code: ft-inkling

## What changed and why

Kairos finds the moment of a long live stream that made its chat laugh hardest, for the Poiesis clip scout. `kairos/`
builds the data from CC BY YouTube streams: exact labels from the chat replays (laugh messages counted with a 6 s lag;
a winner drew at least 2x the laughs of every other moment), each moment an ElevenLabs Scribe transcript with sounds,
pauses, speakers and loudness, and train and eval split by channel.

The model is Inkling 2 Mini with a LoRA trained by Halo's SFT on four-way choices: `kairos/configs/sft-inkling2-mini-v4-lora.yaml`, 2 epochs at learning rate 1e-4 (recipe R1, the best of three trained recipes on 7 validation channels, though all three scored below the untrained model there); LoRA on the attention projections only, with the mixture-of-experts weights frozen,
on 2,493 training sets from 85 streams of 27 channels (v4/train). Halo itself is unchanged.

## Result

4-way accuracy on 161 held-out items (46 streams, 18 channels never in training; letters balanced, chance 0.25):
**0.447 for the base model, 0.497 fine-tuned.** Greedy decoding, at most 8 new tokens, seed 0, 3 repeats
with identical answers, 1x H200.

- 4-way accuracy, 161 eval items: 0.447 → 0.497
- 4-way accuracy, mean of three identical retrains (byte-identical adapters): 0.447 → 0.497
- 4-way, base letter-balanced pick (ranking scout) against adapter direct answer: 0.497 → 0.497
- 4-way, picked the busiest decoy (lower is better): 0.124 → 0.205
- ranking 46 held-out streams, clear-pair accuracy (stream mean): 0.696 → 0.712
- ranking, clear-pair accuracy, channel-macro: 0.702 → 0.721
- ranking, NDCG@3: 0.580 → 0.603
- general check: GSM8K 0.95 → 0.95, MMLU 0.80 → 0.82, format instructions 0.900 → 0.900

## How to reproduce

```bash
bash kairos/run_train_inkling.sh                                       # retrain the adapter (about 63 minutes of training on one H100)
bash kairos/run_eval.sh thinkingmachines/Inkling-2-Mini hocky/kairos-inkling2-mini-v4-lora 0        # 4-way pick (official)
bash kairos/run_rank_eval.sh thinkingmachines/Inkling-2-Mini hocky/kairos-inkling2-mini-v4-lora 0   # ranking (second)
```

The base model runs without the adapter argument. The retrained adapter is written to `/tmp/kairos-inkling2-mini-v4-lora`;
`bash kairos/run_eval.sh thinkingmachines/Inkling-2-Mini /tmp/kairos-inkling2-mini-v4-lora 0` scores it.

## What it builds on

- thinkingmachines/Inkling-2-Mini (base model, Apache-2.0)
- CC BY YouTube streams, credited in attribution.csv of hocky/kairos-laugh
- openai/gsm8k and cais/mmlu (the general check)

## Limits

- **Not significant on its own:** +5.0 points, paired 95% interval -3.1 to +13.0.
- **Mostly letter-habit removal:** the base's letter-balanced pick also gets 80/161.
- **Validation disagreed:** all three trained recipes scored below the base on validation.
- **Mostly English eval:** 12 of 161 items are Indonesian or Malay.
- **Labels** are what one stream's audience laughed at.
- **New items** need the ElevenLabs API (Scribe).

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @hockyy, 2026-12-11
