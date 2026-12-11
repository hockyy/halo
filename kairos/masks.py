"""Find the on-screen chat in every frame a contact sheet will show, to paint it out.

    python -I kairos/masks.py --data DIR [--model Qwen/Qwen3-VL-4B-Instruct] [--batch 6] [--preview N]

On-screen chat shows the very laughs the model must predict, and viewers' names. A stream's layout changes from scene
to scene, so each of the sheet's frames is looked at on its own: a vision model answers whether it shows a live chat
and where. The frame's mask is that box, padded. A box covering more than ``MAX_AREA`` of the frame is not trusted
(the model boxed a whole window or scene), and that frame is left out of the sheet. The result goes to
``DIR/masks/{section}.json`` as ``{"frames": [boxes or null, ...]}``. ``--preview N`` saves N frames with their
masks drawn in red, for a person to check.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image, ImageDraw  # noqa: E402

from kairos import media  # noqa: E402

PROMPT = ("This is one frame of a live stream. Is there an on-screen live chat in it: a list of viewer messages, each "
          "with a username? Answer with JSON only. If there is: {\"chat\": true, \"bbox_2d\": [x1, y1, x2, y2]} with "
          "coordinates from 0 to 1000 relative to the image. If there is none: {\"chat\": false}.")
PAD = 0.015
MAX_AREA = 0.45
SECTION = re.compile(r"[\w-]+-\d+\.mp4")


def load(model_id: str):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda")
    proc = AutoProcessor.from_pretrained(model_id)
    proc.tokenizer.padding_side = "left"
    return model, proc


def ask(model, proc, images: list[Image.Image]) -> list[list | None]:
    """Per image: [] (no chat), [box] (x, y, w, h fractions, padded), or None (a box too big to trust)."""
    import torch

    msgs = [[{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": PROMPT}]}]
            for im in images]
    inp = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True,
                                   return_tensors="pt", padding=True).to(model.device)
    with torch.no_grad():
        gen = model.generate(**inp, max_new_tokens=60, do_sample=False)
    out: list[list | None] = []
    for text in proc.batch_decode(gen[:, inp["input_ids"].shape[1]:], skip_special_tokens=True):
        m = re.search(r"\{.*\}", text, re.S)
        try:
            answer = json.loads(m.group(0)) if m else {}
        except json.JSONDecodeError:
            answer = {}
        b = answer.get("bbox_2d") if answer.get("chat") else None
        if not (isinstance(b, list) and len(b) == 4 and all(isinstance(v, (int, float)) for v in b)):
            out.append([] if not answer.get("chat") else None)  # said chat but gave no usable box: not trusted
            continue
        x1, y1, x2, y2 = (max(0.0, min(1.0, v / 1000)) for v in b)
        if x2 <= x1 or y2 <= y1 or (x2 - x1) * (y2 - y1) > MAX_AREA:
            out.append(None)
            continue
        x1, y1 = max(0.0, x1 - PAD), max(0.0, y1 - PAD)
        x2, y2 = min(1.0, x2 + PAD), min(1.0, y2 + PAD)
        out.append([[round(x1, 3), round(y1, 3), round(x2 - x1, 3), round(y2 - y1, 3)]])
    return out


def frames_of(section: Path) -> list[Image.Image]:
    pre = section.parent.parent / "frames" / section.stem
    if pre.is_dir():  # taken out beforehand with --extract, for a machine without ffmpeg
        return [Image.open(p).convert("RGB").copy() for p in sorted(pre.glob("*.png"), key=lambda p: int(p.stem))]
    images = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, t in enumerate(media.sheet_times(media.duration(section))):
            png = media.frame(section, t, Path(tmp) / f"{i}.png")
            images.append(Image.open(png).convert("RGB").copy())
    return images


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--preview", type=int, default=0)
    ap.add_argument("--extract", action="store_true",
                    help="only take each unmasked section's frames out to DIR/frames/ (ffmpeg, no GPU); a run on a "
                         "machine without ffmpeg then reads them from there")
    a = ap.parse_args()
    data = Path(a.data)
    out_dir = data / "masks"
    out_dir.mkdir(exist_ok=True)
    sections = {p.stem: p for p in sorted((data / "media").glob("*.mp4")) if SECTION.fullmatch(p.name)}
    for d in sorted((data / "frames").glob("*")) if (data / "frames").is_dir() else []:
        sections.setdefault(d.name, data / "media" / f"{d.name}.mp4")  # frames only: the section itself isn't here
    todo = [p for stem, p in sorted(sections.items()) if not (out_dir / f"{stem}.json").exists()]
    print(f"{len(todo)} sections without masks", file=sys.stderr)
    if a.extract:
        for sec in todo:
            if not sec.exists() or (data / "frames" / sec.stem).is_dir():
                continue
            try:
                images = frames_of(sec)
            except Exception:  # a broken section: no frames, no mask, no sheet
                print(f"  no frames: {sec.name}", file=sys.stderr)
                continue
            (data / "frames" / sec.stem).mkdir(parents=True, exist_ok=True)
            for i, im in enumerate(images):
                im.save(data / "frames" / sec.stem / f"{i}.png")
        return
    if not todo:
        return
    model, proc = load(a.model)
    previews = 0
    for k, sec in enumerate(todo):
        try:
            images = frames_of(sec)
        except Exception:  # a section still being written, or broken: the next run tries again
            continue
        masks: list[list | None] = []
        for i in range(0, len(images), a.batch):
            masks += ask(model, proc, images[i: i + a.batch])
        (out_dir / f"{sec.stem}.json").write_text(json.dumps({"frames": masks}), encoding="utf-8")
        if previews < a.preview:
            for i, (im, boxes) in enumerate(zip(images, masks)):
                im = im.copy()
                draw = ImageDraw.Draw(im)
                W, H = im.size
                if boxes is None:
                    draw.line((0, 0, W, H), fill="red", width=6)
                for x, y, w, h in boxes or []:
                    draw.rectangle((x * W, y * H, (x + w) * W, (y + h) * H), outline="red", width=4)
                im.thumbnail((320, 320))
                im.save(out_dir / f"{sec.stem}.{i}.preview.jpg", quality=80)
            previews += 1
        if (k + 1) % 10 == 0 or k + 1 == len(todo):
            print(f"  {k + 1}/{len(todo)}", file=sys.stderr)


if __name__ == "__main__":
    main()
