"""Score 16 busy moments with a reward head, balanced quads, digit ratings, or a both-order pairwise round-robin."""

import argparse
import hashlib
import json
import math
import sys
from itertools import combinations
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from peft import PeftConfig, PeftModel
from safetensors import safe_open
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    set_seed,
)
from transformers.utils.hub import cached_file

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kairos.eval import inkling_direct_tokenizer  # noqa: E402
from kairos.pairwise import pair_prompt  # noqa: E402
from kairos.prompt import LETTERS, text_prompt  # noqa: E402
from kairos.rank_input import MODELS, balanced_groups, moment_text, reward_turns  # noqa: E402
from kairos.rank_metrics import opponent_means, stream_ranking  # noqa: E402
from kairos.scout import spearman  # noqa: E402

EVAL_MODELS = {
    **MODELS,
    "thinkingmachines/Inkling-2-Mini": "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9",
    "mistralai/Ministral-3-8B-Instruct-2512-BF16": "fb3313d27dd71163eb24636a1845883489b542f2",
    "google/gemma-4-E4B-it": "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c",
}
SCORERS = ("auto", "rm", "scout-balanced", "rate", "pairwise")


def balanced_prompts(moments, video, seed):
    groups = balanced_groups(video, seed)
    candidates = [{"nuance_text": moment_text(moment)} for moment in moments]
    return groups, [text_prompt({"candidates": [candidates[i] for i in group]}) for group in groups]


def tokenize_chats(tokenizer, chats, generation):
    return tokenizer.apply_chat_template(chats, tokenize=True, padding=True, return_dict=True, return_tensors="pt",
                                         add_generation_prompt=generation, enable_thinking=False)


def verify_score_head(model, adapter, revision=None):
    path = (Path(adapter) / "adapter_model.safetensors" if Path(adapter).is_dir() else
            Path(hf_hub_download(adapter, "adapter_model.safetensors", revision=revision)))
    with safe_open(str(path), framework="pt", device="cpu") as file:
        keys = [k for k in file.keys() if k.endswith(".score.weight")]  # noqa: SIM118 (safetensors)
        if len(keys) != 1:
            raise ValueError("Expected one saved score.weight in the PEFT adapter")
        saved = file.get_tensor(keys[0])
    heads = [p for n, p in model.named_parameters() if n.endswith(".score.modules_to_save.default.weight")]
    if len(heads) != 1 or not torch.equal(heads[0].detach().cpu(), saved.to(heads[0].dtype)):
        raise ValueError("Loaded PEFT score head differs from the checkpoint")
    return hashlib.sha256(saved.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


class Scorer:
    def __init__(self, model_id, adapter, scorer, batch, adapter_revision=None):
        peft = PeftConfig.from_pretrained(adapter, revision=adapter_revision) if adapter else None
        is_reward = peft is not None and peft.task_type == "SEQ_CLS"
        self.kind = ("rm" if is_reward else "scout-balanced") if scorer == "auto" else scorer
        if (self.kind == "rm") != is_reward or (self.kind == "rate" and adapter):
            raise ValueError(f"Adapter task type is incompatible with the {self.kind} scorer")
        self.batch = (1 if is_reward else 8) if batch is None else batch
        if self.batch < 1:
            raise ValueError("Batch size must be positive")
        rev = EVAL_MODELS.get(model_id)
        config = AutoConfig.from_pretrained(model_id, revision=rev)
        self.text_composite = not is_reward and config.model_type in {"mistral3", "gemma4"}
        if config.model_type == "inkling2_loop" and not is_reward:
            self.tok = inkling_direct_tokenizer(model_id, revision=rev)
            self.text_composite = True
        else:
            self.tok = AutoTokenizer.from_pretrained(model_id, revision=rev)
        self.tok.padding_side = "right" if is_reward else "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        config.pad_token_id = self.tok.pad_token_id
        config.get_text_config().pad_token_id = self.tok.pad_token_id
        if is_reward:
            config.num_labels = 1
            model_cls = AutoModelForSequenceClassification
        elif any("ForCausalLM" in a for a in config.architectures or []):
            model_cls = AutoModelForCausalLM
        else:
            model_cls = AutoModelForImageTextToText
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # Gemma's audio tower cannot use SDPA. Let Transformers choose per tower as in eval.py.
        attention = {} if config.model_type in {"gemma4", "inkling2_loop"} else {"attn_implementation": "sdpa"}
        self.model = model_cls.from_pretrained(
            model_id, revision=rev, config=config, **attention,
            dtype=torch.bfloat16 if self.device == "cuda" else torch.float32, device_map={"": self.device},
        )
        if adapter:
            self.model = PeftModel.from_pretrained(self.model, adapter, revision=adapter_revision)
        self.model.eval()
        self.head_sha256 = verify_score_head(self.model, adapter, adapter_revision) if is_reward else None

    def inputs(self, conversations, generation):
        data = tokenize_chats(self.tok, conversations, generation)
        if self.text_composite:
            return data.to(self.device)
        return {k: data[k].to(self.device) for k in ("input_ids", "attention_mask")}

    @torch.inference_mode()
    def rewards(self, chats):
        order = list(range(len(chats)))
        if self.batch > 1:
            # Identical batches after a slate permutation also preserve bf16 rounding under dynamic padding.
            order.sort(key=lambda i: (len(chats[i][0]["content"]), chats[i][0]["content"]))
        scores = [0.0] * len(chats)
        for pos in range(0, len(chats), self.batch):
            chunk = order[pos:pos + self.batch]
            inputs = self.inputs([chats[i] for i in chunk], False)
            values = self.model(**inputs, use_cache=False).logits[:, 0].float().cpu().tolist()
            for i, value in zip(chunk, values, strict=True):
                scores[i] = value
        if not all(map(math.isfinite, scores)):
            raise ValueError("Non-finite reward")
        return scores

    @torch.inference_mode()
    def first_token_logits(self, inputs):
        if self.text_composite:
            # Follow eval.py --no-sheets through the model's own generation input preparation.
            # Read raw logits before any decoding-time suppression or sampling.
            output = self.model.generate(**inputs, max_new_tokens=1, do_sample=False, output_logits=True,
                                         return_dict_in_generate=True, use_cache=False)
            return output.logits[0].float()
        return self.model(**inputs, logits_to_keep=1, use_cache=False).logits[:, -1].float()

    @torch.inference_mode()
    def answer_logits(self, prompts, symbols):
        ids = [self.tok.encode(symbol, add_special_tokens=False) for symbol in symbols]
        if any(len(x) != 1 for x in ids) or len({x[0] for x in ids}) != len(symbols):
            raise ValueError("Expected one distinct first token per answer symbol")
        allowed = torch.tensor([x[0] for x in ids], device=self.device)
        rows, outside, misses = [], [], 0
        for pos in range(0, len(prompts), self.batch):
            chats = [[{"role": "user", "content": p}] for p in prompts[pos:pos + self.batch]]
            inputs = self.inputs(chats, True)
            logits = self.first_token_logits(inputs)
            valid = logits.index_select(1, allowed)
            if not torch.isfinite(valid).all():
                raise ValueError("Non-finite answer logits")
            misses += (~torch.isin(logits.argmax(dim=-1), allowed)).sum().item()
            mass = (valid.logsumexp(-1) - logits.logsumexp(-1)).exp().clamp(max=1)
            outside.extend((1 - mass).cpu().tolist())
            rows.append(valid.cpu())
        return torch.cat(rows), {"prompts": len(prompts), "non_answer_argmax": misses,
                                 "mean_non_answer_mass": sum(outside) / len(outside)}

    def stream(self, moments, video, seed):
        if self.kind == "pairwise":
            pairs = list(combinations(range(len(moments)), 2))
            prompts = [pair_prompt(moments[a], moments[b]) for i, j in pairs for a, b in ((i, j), (j, i))]
            logits, diagnostics = self.answer_logits(prompts, "AB")
            p_a = logits.double().softmax(-1)[:, 0].tolist()
            matrix = [[0.5] * len(moments) for _ in moments]
            for k, (i, j) in enumerate(pairs):
                # (P(A|i,j) + P(B|j,i))/2. Differencing P(A) cancels a constant slot bias exactly.
                p_i = 0.5 + 0.5 * (p_a[2 * k] - p_a[2 * k + 1])
                matrix[i][j], matrix[j][i] = p_i, 1.0 - p_i
            return opponent_means(matrix, range(len(moments))), {**diagnostics, "pairwise_win_probabilities": matrix}
        if self.kind == "rm":
            return self.rewards([reward_turns(m) for m in moments]), {}
        if self.kind == "rate":
            prompts = [f"Rate how hard the live chat laughed at this 90-second moment from 0 (least) to 9 (most)."
                       f"\n{moment_text(m)}\nAnswer with one digit only." for m in moments]
            logits, diagnostics = self.answer_logits(prompts, "0123456789")
            return (logits.softmax(-1) @ torch.arange(10, dtype=torch.float32)).tolist(), diagnostics
        groups, prompts = balanced_prompts(moments, video, seed)
        logits, diagnostics = self.answer_logits(prompts, LETTERS)
        centered = (logits - logits.mean(dim=1, keepdim=True)).tolist()
        totals = [[] for _ in moments]
        for group, values in zip(groups, centered, strict=True):
            for i, value in zip(group, values, strict=True):
                totals[i].append(value)
        return [math.fsum(values) / len(values) for values in totals], diagnostics


def smoke_check(scorer, path):
    if scorer.kind != "rm":
        raise ValueError("The reload check needs a reward adapter")
    chats = []
    with path.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            for side in ("chosen", "rejected"):
                chat = row.get("prompt", []) + row[side]
                if chat not in chats:
                    chats.append(chat)
            if len(chats) >= 4:
                break
    if len(chats) < 2:
        raise ValueError("Need at least two distinct training moments")
    scores = scorer.rewards(chats)
    repeated = [scorer.rewards(chats[:1])[0] for _ in range(2)]
    reversed_scores = scorer.rewards(chats[::-1])[::-1]
    if repeated != [scores[0], scores[0]] or scores != reversed_scores or len(set(scores)) < 2:
        raise ValueError("Smoke scores failed the repeat, order, or distinct-moment check")
    return {"head_sha256": scorer.head_sha256, "scores": scores, "repeated": repeated,
            "reverse_aligned": reversed_scores, "batch_size": scorer.batch, "exact_match": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", nargs="?", choices=SCORERS, help="Scoring method (also accepted via --scorer)")
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter")
    parser.add_argument("--adapter-revision", help="Immutable Hub revision for the PEFT adapter")
    parser.add_argument("--scorer", choices=SCORERS)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--moments", type=Path)
    source.add_argument("--smoke-pairs", type=Path, help="Test the reloaded head on training rows")
    parser.add_argument("--batch", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.kind and args.scorer and args.kind != args.scorer:
        parser.error("Conflicting positional scorer and --scorer")
    set_seed(args.seed)
    if not args.adapter and args.model not in EVAL_MODELS and cached_file(
        args.model, "adapter_config.json", _raise_exceptions_for_missing_entries=False,
    ):
        args.adapter = args.model
        args.model = PeftConfig.from_pretrained(args.adapter, revision=args.adapter_revision).base_model_name_or_path
    if args.adapter_revision and not args.adapter:
        parser.error("--adapter-revision requires an adapter")
    scorer = Scorer(args.model, args.adapter, args.scorer or args.kind or "auto", args.batch, args.adapter_revision)
    if args.smoke_pairs:
        result = smoke_check(scorer, args.smoke_pairs)
        print(json.dumps(result))  # noqa: T201
    else:
        index = json.loads((args.moments / "streams.json").read_text(encoding="utf-8"))
        streams = {}
        for video, meta in sorted(index.items()):
            with (args.moments / f"{video}.jsonl").open(encoding="utf-8") as source:
                moments = sorted((json.loads(line) for line in source if line.strip()), key=lambda m: m["start"])
            if len(moments) != 16 or len({m["start"] for m in moments}) != 16:
                raise ValueError(f"Incomplete ranking slate for {video}")
            scores, diagnostics = scorer.stream(moments, video, args.seed)
            laughs = [m["laughs"] for m in moments]
            streams[video] = {**meta, **stream_ranking(scores, laughs), "rho": spearman(scores, laughs),
                              "moments": len(moments), "scores": scores,
                              "laughs": laughs, "starts": [m["start"] for m in moments], **diagnostics}
            print(f"{len(streams)}/{len(index)} streams", file=sys.stderr, flush=True)  # noqa: T201
        result = {"summary": {"model": args.model, "adapter": args.adapter, "scorer": scorer.kind, "seed": args.seed,
                              "model_revision": EVAL_MODELS.get(args.model), "adapter_revision": args.adapter_revision,
                              "streams": len(streams), "head_sha256": scorer.head_sha256}, "streams": streams}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
