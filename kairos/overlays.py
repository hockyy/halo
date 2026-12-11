"""Second masking pass, on the finished contact sheets: paint out the viewer names and messages masks.py misses.

    python -I kairos/overlays.py --sheets DIR --out DIR [--model Qwen/Qwen3-VL-8B-Instruct] [--batch 18]
                                 [--shard 0 --shards 1] [--preview N]

masks.py finds one box per frame: the on-screen chat list. Streams also show viewers' names and words elsewhere:
alerts (new member, subscriber, follower, Super Chat, donation, gift, raid), one highlighted message, a scrolling
ticker, a list of names (giveaway winners, a leaderboard). Each of a sheet's six tiles is shown to a vision model at
twice its size; the model boxes every such place, and the boxes are painted black on the sheet. A tile whose boxes
cover more than ``MAX_AREA`` of it is painted black whole. Writes OUT/{sheet}.jpg for every sheet and
OUT/boxes-{shard}.jsonl: per sheet, per tile, the boxes as [x1, y1, x2, y2] fractions of the tile ("hidden" for a
tile painted whole, null for an answer that could not be read). ``--preview N`` also saves N sheets that got boxes to
OUT/preview/, drawn in red, for a person to check.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from PIL import Image, ImageDraw

PROMPT = ("This is one frame of a live stream. Find every place on screen that shows viewers' names or viewers' "
          "messages: a chat box or part of one, a single highlighted chat message, an alert about a viewer (new "
          "member, subscriber, follower, Super Chat, donation, gift, raid), a scrolling ticker of messages, or a list "
          "of viewer names (giveaway, leaderboard). Do not box the game's own text, player names inside a game, the "
          "streamer's own name or logo, or subtitles of what people say. Answer with JSON only: "
          "{\"boxes\": [[x1, y1, x2, y2], ...]} with coordinates from 0 to 1000 relative to the image, or "
          "{\"boxes\": []} if there is none.")
COLS, ROWS = 3, 2  # media.contact_sheet: six frames, three a row
TILES = COLS * ROWS
SCALE = 2
PAD = 0.015
MAX_AREA = 0.6
BOX = re.compile(r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]")


def tiles(size: tuple[int, int]) -> list[tuple[int, int, int, int]]:
    W, H = size
    tw, th = W // COLS, H // ROWS
    return [(c * tw, r * th, tw, th) for r in range(ROWS) for c in range(COLS)]


def parse(text: str) -> list[list[float]] | None:
    """The boxes in one answer, padded, as tile fractions; None if it holds neither boxes nor an empty list."""
    found = BOX.findall(text)
    if not found:
        return [] if re.search(r"\[\s*\]", text) else None
    out = []
    for b in found:
        x1, y1, x2, y2 = (max(0.0, min(1.0, float(v) / 1000)) for v in b)
        if x2 > x1 and y2 > y1:
            out.append([round(max(0.0, x1 - PAD), 3), round(max(0.0, y1 - PAD), 3),
                        round(min(1.0, x2 + PAD), 3), round(min(1.0, y2 + PAD), 3)])
    return out


def settle(boxes: list | None) -> list | str | None:
    """A tile's boxes, or "hidden" when they would cover most of it anyway."""
    if boxes and sum((x2 - x1) * (y2 - y1) for x1, y1, x2, y2 in boxes) > MAX_AREA:
        return "hidden"
    return boxes


def load(model_id: str):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda")
    proc = AutoProcessor.from_pretrained(model_id)
    proc.tokenizer.padding_side = "left"
    return model, proc


def ask(model, proc, images: list[Image.Image]) -> list[list | None]:
    import torch

    msgs = [[{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": PROMPT}]}]
            for im in images]
    inp = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True,
                                   return_tensors="pt", padding=True).to(model.device)
    with torch.no_grad():
        gen = model.generate(**inp, max_new_tokens=200, do_sample=False)
    return [parse(t) for t in proc.batch_decode(gen[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)]


def paint(sheet: Image.Image, per_tile: list, outline: bool = False) -> Image.Image:
    sheet = sheet.copy()
    draw = ImageDraw.Draw(sheet)
    for (tx, ty, tw, th), boxes in zip(tiles(sheet.size), per_tile):
        if boxes == "hidden":
            boxes = [[0.0, 0.0, 1.0, 1.0]]
        for x1, y1, x2, y2 in boxes or []:
            r = (tx + int(x1 * tw), ty + int(y1 * th), tx + int(x2 * tw), ty + int(y2 * th))
            if outline:
                draw.rectangle(r, outline="red", width=3)
            else:
                draw.rectangle(r, fill="black")
    return sheet


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheets", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--batch", type=int, default=18, help="tiles per forward pass, in whole sheets of six")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--preview", type=int, default=0)
    a = ap.parse_args()
    src, out = Path(a.sheets), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    paths = [p for p in sorted(src.glob("*.jpg"))[a.shard::a.shards] if not (out / p.name).exists()]
    print(f"{len(paths)} sheets to check", file=sys.stderr)
    model, proc = load(a.model)
    step = max(1, a.batch // TILES)
    previews = 0
    with (out / f"boxes-{a.shard}.jsonl").open("a", encoding="utf-8") as log:
        for k in range(0, len(paths), step):
            group = paths[k:k + step]
            sheets = [Image.open(p).convert("RGB") for p in group]
            crops = [s.crop((tx, ty, tx + tw, ty + th)).resize((tw * SCALE, th * SCALE), Image.LANCZOS)
                     for s in sheets for tx, ty, tw, th in tiles(s.size)]
            got = ask(model, proc, crops)
            for j, (p, s) in enumerate(zip(group, sheets)):
                per_tile = [settle(b) for b in got[j * TILES:(j + 1) * TILES]]
                paint(s, per_tile).save(out / p.name, quality=92)
                log.write(json.dumps({"sheet": p.name, "tiles": per_tile}) + "\n")
                if previews < a.preview and any(per_tile):
                    (out / "preview").mkdir(exist_ok=True)
                    paint(s, per_tile, outline=True).save(out / "preview" / p.name, quality=85)
                    previews += 1
            log.flush()
            if (k // step + 1) % 20 == 0:
                print(f"  {k + len(group)}/{len(paths)}", file=sys.stderr, flush=True)
    print(f"done: {sum(1 for _ in out.glob('*.jpg'))} sheets in {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
