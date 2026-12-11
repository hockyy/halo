"""Split built items into train and eval by channel, and write them in the shapes Halo and the eval read.

    python -I kairos/export.py --data DIR --out OUT [--eval-frac 0.3] [--seed 0]

A channel's streams all land on one side, so the eval never shows a streamer the model trained on. Writes:

- ``OUT/{train,eval}/items.jsonl``: the items (counts of chat only, never its text), each moment with its texts and the
  path of its contact sheet, relative to the split's folder; the sheets are copied to ``OUT/{split}/sheets/``.
- ``OUT/train/sft.jsonl``: Halo SFT-VLM rows, ``{"prompt": [user turn with text and image parts, assistant: letter]}``.
- ``OUT/scout/``: every prepared moment of each eval stream, for kairos/scout.py.
- ``OUT/attribution.csv``: every video used, with its channel and licence, as CC BY requires.

``--fallback-field asr_text`` lets a training stream with no Scribe transcripts train on YouTube's captions instead
(text-only); the eval and validation always read ``--field``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kairos.prompt import messages, text_prompt  # noqa: E402

KEEP = ("id", "video", "channel", "channel_id", "language", "license", "title", "answer")


def complete(item: dict, text_only: bool = False, field: str = "nuance_text") -> bool:
    return all((text_only or c.get("sheet")) and (c.get(field) or "").strip() for c in item["candidates"])


def augment(data: Path, train: list[dict], combos: int, seed: int, text_only: bool = False,
            field: str = "nuance_text") -> list[dict]:
    """Training sets drawn from each training stream's prepared moments (``DIR/moments/{video}.jsonl``): every moment
    that laughed at least MIN_LAUGHS times wins up to ``combos`` sets, each with three different decoys it out-laughed
    RATIO times, at a random letter. Streams without a moments file keep their seeded items."""
    import random

    from kairos.moments import LETTERS, MIN_LAUGHS, RATIO

    by_video: dict[str, list[dict]] = {}
    for it in train:
        by_video.setdefault(it["video"], []).append(it)
    out: list[dict] = []
    for video, seeded in by_video.items():
        path = data / "moments" / f"{video}.jsonl"
        if not path.exists():
            out += seeded
            continue
        field = seeded[0].get("_field", field)  # a stream trains on one text: Scribe's, or the fallback's
        rng = random.Random(f"{seed}:{video}:train")
        moments = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
        moments = [m for m in moments if (text_only or m.get("sheet")) and (m.get(field) or "").strip()]
        head = {k: seeded[0].get(k) for k in ("video", "channel", "channel_id", "language", "license", "title")}
        n = 0
        for w in moments:
            if w["laughs"] < MIN_LAUGHS:
                continue
            decoys = [m for m in moments if m is not w and m["laughs"] * RATIO <= w["laughs"]]
            if len(decoys) < 3:
                continue
            seen = set()
            for _ in range(combos * 4):
                if len(seen) >= combos:
                    break
                trio = tuple(sorted(rng.sample(range(len(decoys)), 3)))
                if trio in seen:
                    continue
                seen.add(trio)
                four = [decoys[i] for i in trio]
                slot = rng.randrange(4)
                four.insert(slot, w)
                out.append(head | {"id": f"{video}-t{n}", "answer": LETTERS[slot], "candidates": four, "_field": field})
                n += 1
    return out


def balance(items: list[dict], seed: int) -> None:
    """Move each item's winner so the answers spread evenly over A-D (a model that favours a letter gains nothing);
    the decoys keep their order."""
    import random

    from kairos.moments import LETTERS

    rng = random.Random(f"kairos-eval-letters:{seed}")
    slots = [k % 4 for k in range(len(items))]
    rng.shuffle(slots)
    for it, slot in zip(items, slots):
        cs = it["candidates"]
        w = LETTERS.index(it["answer"])
        rest = cs[:w] + cs[w + 1:]
        rest.insert(slot, cs[w])
        it["candidates"], it["answer"] = rest, LETTERS[slot]


def side(channel_id: str, seed: int, eval_frac: float, val_frac: float = 0.0) -> str:
    """A channel's split, from a hash of its id: eval, then validation (for choosing a recipe), then train."""
    h = int(hashlib.sha256(f"{seed}:{channel_id}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "eval" if h < eval_frac else "val" if h < eval_frac + val_frac else "train"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--eval-frac", type=float, default=0.4)
    ap.add_argument("--val-frac", type=float, default=0.0, help="channels held out to choose a recipe on, not the eval")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--image-root", default="data/kairos/train",
                    help="where the training run finds the train split, relative to the directory it starts in")
    ap.add_argument("--text-only", action="store_true", help="no contact sheets: the prompt is text only")
    ap.add_argument("--field", default="nuance_text", help="the text the model reads: nuance_text (Scribe) or asr_text")
    ap.add_argument("--combos", type=int, default=8,
                    help="training sets drawn per winning moment from a stream's moments (0: the seeded items only)")
    ap.add_argument("--fallback-field", help="the text a training stream without --field reads, e.g. asr_text")
    a = ap.parse_args()
    data, out = Path(a.data), Path(a.out)
    items = [json.loads(line) for f in sorted((data / "items").glob("*.jsonl"))
             for line in f.read_text(encoding="utf-8").splitlines() if line.strip()]
    for it in items:  # the text each item is read in: --field where every moment has it, else the fallback
        it["_field"] = a.field if complete(it, a.text_only, a.field) else (
            a.fallback_field if a.fallback_field and complete(it, a.text_only, a.fallback_field) else None)
    ready = [it for it in items if it["_field"]]
    print(f"{len(ready)}/{len(items)} items have every sheet and text "
          f"({sum(it['_field'] == a.field for it in ready)} in {a.field})", file=sys.stderr)

    splits: dict[str, list[dict]] = {"train": [], "eval": [], "val": []}
    for it in ready:
        name = side(it.get("channel_id") or it["video"], a.seed, a.eval_frac, a.val_frac)
        if name == "train" or it["_field"] == a.field:  # the eval and validation read --field only
            splits[name].append(it)
    if a.combos:  # more training sets from each training stream's own moments (the eval keeps its seeded items)
        splits["train"] = augment(data, splits["train"], a.combos, a.seed, a.text_only, a.field)
    balance(splits["eval"], a.seed)  # every letter the answer to exactly a quarter of the eval (±1)
    balance(splits["val"], a.seed + 1)
    videos = {}
    for name, rows in splits.items():
        folder = out / name
        (folder / "sheets").mkdir(parents=True, exist_ok=True)
        with open(folder / "items.jsonl", "w", encoding="utf-8") as f:
            for it in rows:
                rec = {k: it.get(k) for k in KEEP}
                if it.get("_field") != a.field:
                    rec["text_field"] = it.get("_field")  # a training stream that reads the fallback text
                rec["candidates"] = []
                for c in it["candidates"]:
                    if c.get("sheet") and not a.text_only:
                        shutil.copy2(data / c["sheet"], folder / c["sheet"])
                    rec["candidates"].append({k: c.get(k) for k in ("start", "end", "window", "laughs", "messages",
                                                                     "asr_text", "nuance_text", "sheet")})
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                videos[it["video"]] = (it.get("channel"), it.get("license"), it.get("title"), name)
        channels = {it.get("channel_id") for it in rows}
        print(f"{name}: {len(rows)} items, {len({it['video'] for it in rows})} streams, {len(channels)} channels",
              file=sys.stderr)

    with open(out / "train" / "sft.jsonl", "w", encoding="utf-8") as f:
        for it in splits["train"]:
            if a.text_only:
                f.write(json.dumps({"prompt": [{"role": "user", "content": text_prompt(it, it.get("_field") or a.field)},
                                               {"role": "assistant", "content": it["answer"]}]}, ensure_ascii=False) + "\n")
                continue
            turn = messages(it, None, "nuance_text", sheets=False)  # text parts first, images put back in below
            parts = []
            for p in messages(it, Path(a.image_root), "nuance_text", sheets=True)[0]["content"]:
                parts.append(p if p["type"] == "text" else {"type": "image", "image": p["image"].replace("\\", "/")})
            turn[0]["content"] = parts
            f.write(json.dumps({"prompt": turn + [{"role": "assistant", "content": it["answer"]}]},
                               ensure_ascii=False) + "\n")
    scout = out / "scout"  # every prepared moment of each eval stream, for kairos/scout.py
    (scout / "sheets").mkdir(parents=True, exist_ok=True)
    streams: dict[str, dict] = {}
    for it in splits["eval"]:
        path = data / "moments" / f"{it['video']}.jsonl"
        if it["video"] in streams or not path.exists():
            continue
        rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
        rows = [m for m in rows if (m.get(a.field) or "").strip() and (a.text_only or m.get("sheet"))]
        with open(scout / f"{it['video']}.jsonl", "w", encoding="utf-8") as f:
            for m in rows:
                if m.get("sheet") and not a.text_only:
                    shutil.copy2(data / m["sheet"], scout / m["sheet"])
                f.write(json.dumps({k: m.get(k) for k in ("start", "end", "window", "laughs", "messages", "asr_text",
                                                           "nuance_text", "sheet")}, ensure_ascii=False) + "\n")
        streams[it["video"]] = {k: it.get(k) for k in ("channel", "channel_id", "language", "license", "title")}
    (scout / "streams.json").write_text(json.dumps(streams, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"scout: {len(streams)} eval streams, every moment", file=sys.stderr)

    with open(out / "attribution.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["video", "url", "channel", "license", "title", "split"])
        for v, (ch, lic, title, name) in sorted(videos.items()):
            w.writerow([v, f"https://www.youtube.com/watch?v={v}", ch, lic, title, name])


if __name__ == "__main__":
    main()
