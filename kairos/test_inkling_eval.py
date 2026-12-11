"""Pin the messages, rendering arguments and processor selected by the Kairos eval CLI."""

import json
import os
import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from jinja2 import Template

from kairos import eval as evaluator

HEAD = ("Here are 4 moments from the same live stream (example). For each moment you get "
        "what was said and heard (sounds in brackets, (loud) for a line said much louder, S1/S2 for different speakers). "
        "The stream's live chat laughed much harder at one of these moments than at the other three. Which one?\n")
QUADS = ["alpha", "bravo", "charlie", "delta"]
PARTS = [HEAD]
for letter, transcript in zip("ABCD", QUADS, strict=True):
    PARTS.extend([f"\nMoment {letter}:\n", transcript + "\n"])
PARTS.append("\nAnswer with the letter only.")


@pytest.mark.parametrize("no_sheets", [True, False])
@pytest.mark.parametrize(("family", "causal", "text_when_no_sheets"), [
    ("qwen3", True, True), ("qwen3_5", False, False), ("gemma4", False, True),
    ("mistral3", False, True), ("inkling2_loop", False, True),
])
def test_eval_prompt(monkeypatch, tmp_path, family, causal, text_when_no_sheets, no_sheets):
    class Batch(dict):
        def to(self, device):
            return self

    class Tokens:
        shape = (1, 12)

        def __getitem__(self, indices):
            return self

    def processor():
        obj = Mock()
        obj.pad_token = "<pad>"
        obj.apply_chat_template.return_value = Batch(input_ids=Tokens())
        obj.batch_decode.return_value = ["B"]
        obj.get_chat_template.return_value = "{% for m in messages %}{{ m.content }}{% endfor %}"
        return obj

    tokenizer, multimodal = processor(), processor()
    model = Mock(device="cpu")
    model.generate.return_value = Tokens()
    arch = "ExampleForCausalLM" if causal else "ExampleForConditionalGeneration"
    config = SimpleNamespace(model_type=family, architectures=[arch])
    fake = SimpleNamespace(AutoConfig=Mock(), AutoTokenizer=Mock(), AutoProcessor=Mock(),
                           AutoModelForCausalLM=Mock(), AutoModelForImageTextToText=Mock(), set_seed=Mock())
    fake.AutoConfig.from_pretrained.return_value = config
    fake.AutoTokenizer.from_pretrained.return_value = tokenizer
    fake.AutoProcessor.from_pretrained.return_value = multimodal
    (fake.AutoModelForCausalLM if causal else fake.AutoModelForImageTextToText).from_pretrained.return_value = model
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(no_grad=nullcontext, bfloat16="bf16"))
    monkeypatch.setitem(sys.modules, "transformers", fake)
    items = tmp_path / "items.jsonl"
    items.write_text(json.dumps({"id": "test", "answer": "B", "channel": "example", "candidates": [
        {"nuance_text": t, "messages": i, "sheet": f"{i}.jpg"} for i, t in enumerate(QUADS)]}))
    argv = ["eval.py", "--model", family, "--items", str(items)]
    monkeypatch.setattr(sys, "argv", argv + (["--no-sheets"] if no_sheets else []))
    evaluator.main()

    string_input = causal or (no_sheets and text_when_no_sheets)
    expected = "".join(PARTS) if string_input else [{"type": "text", "text": t} for t in PARTS]
    if not causal and not no_sheets:
        frames = "frames from the moment (a contact sheet: left to right, top to bottom, each frame stamped with its time) and "
        expected[0]["text"] = HEAD.replace("what was said and heard", frames + "what was said and heard")
        for i in reversed(range(4)):
            expected.insert(2 + 2 * i, {"type": "image", "image": str(tmp_path / f"{i}.jpg")})
    proc, unused = (tokenizer, multimodal) if string_input else (multimodal, tokenizer)
    proc.apply_chat_template.assert_called_once_with(
        [[{"role": "user", "content": expected}]], tokenize=True, add_generation_prompt=True, return_dict=True,
        return_tensors="pt", padding=True, enable_thinking=False,
    )
    unused.apply_chat_template.assert_not_called()
    if family == "inkling2_loop" and no_sheets:
        text = Template(proc.chat_template).render(messages=[{"content": expected}], add_generation_prompt=True)
        assert text == expected + "<|message_model|><|content_text|>"
    else:
        proc.get_chat_template.assert_not_called()


@pytest.mark.skipif("KAIROS_INKLING_SNAPSHOT" not in os.environ, reason="needs the pinned tokenizer in the Halo image")
def test_native_training_and_generation_match():
    from transformers import AutoTokenizer  # noqa: PLC0415

    from halo.data.collators.packing import DataCollatorForCompletionOnlyLMWithPacking  # noqa: PLC0415

    path = os.environ["KAIROS_INKLING_SNAPSHOT"]
    native = AutoTokenizer.from_pretrained(path)
    native.padding_side = "right"
    direct = evaluator.inkling_direct_tokenizer(path)
    user = [{"role": "user", "content": "Which moment?"}]
    prompt = direct.apply_chat_template(user, tokenize=False, add_generation_prompt=True)
    assert "Thinking effort level: 0<|end_message|>" in prompt
    assert "Thinking effort level: 0.9<|end_message|>" in native.apply_chat_template(
        user, tokenize=False, enable_thinking=False)
    assert prompt.endswith("<|message_model|><|content_text|>")
    collator = DataCollatorForCompletionOnlyLMWithPacking("<|message_model|>", native)
    docs, expected_labels = [], []
    for letter in "ABCD":
        turn = native.apply_chat_template(user + [{"role": "assistant", "content": letter}],
                                          tokenize=False, reasoning_effort="none")
        suffix = letter + "<|end_message|><|content_model_end_sampling|>"
        assert turn == prompt + suffix
        ids = native.encode(turn, add_special_tokens=False)
        prefix = direct.encode(prompt, add_special_tokens=False)
        assert ids[:len(prefix)] == prefix
        docs.append(ids)
        expected_labels.extend(native.encode("<|message_model|><|content_text|>" + suffix, add_special_tokens=False))
    all_ids = [t for doc in docs for t in doc]
    packed = collator([{"input_ids": all_ids, "attention_mask": [1] * len(all_ids),
                        "seq_lengths": [len(doc) for doc in docs]}])
    assert [t for t in packed["labels"].flatten().tolist() if t != -100] == expected_labels
