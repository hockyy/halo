"""The task as the model sees it: four moments of one stream, each with its contact sheet (optional) and what was said
and heard; the answer is the letter of the moment chat laughed at the most."""

from __future__ import annotations

import re
from pathlib import Path

LETTERS = "ABCD"

INTRO = "Here are {count} moments from the same live stream{who}. For each moment you get {what}. "
FOUR_QUESTION = "The stream's live chat laughed much harder at one of these moments than at the other three. Which one?"
PAIR_QUESTION = "The stream's live chat laughed much harder at one of these two moments. Which one?"
ASK = {
    "direct": "Answer with the letter only.",
    "reason": "Think it through briefly, then end with a line 'Answer: X' where X is the letter.",
}


def text_of(c: dict, field: str) -> str:
    text = (c.get(field) or "").strip()
    return text or "(nothing was said)"


def messages(item: dict, data: Path | None, field: str = "nuance_text", sheets: bool = True,
             mode: str = "direct", pairwise: bool = False) -> list[dict]:
    """One user turn in the chat format Halo's VLM path and transformers take: text parts and image parts."""
    who = f" ({item['channel']})" if item.get("channel") else ""
    what = ("frames from the moment (a contact sheet: left to right, top to bottom, each frame stamped with its time) and "
            "what was said and heard" if sheets else "what was said and heard")
    if field == "nuance_text":
        what += " (sounds in brackets, (loud) for a line said much louder, S1/S2 for different speakers)"
    intro = INTRO.format(count=2 if pairwise else 4, who=who, what=what)
    question = PAIR_QUESTION if pairwise else FOUR_QUESTION
    parts: list[dict] = [{"type": "text", "text": intro + question + "\n"}]
    for letter, c in zip(LETTERS, item["candidates"], strict=False):
        parts.append({"type": "text", "text": f"\nMoment {letter}:\n"})
        if sheets and c.get("sheet") and data is not None:
            parts.append({"type": "image", "image": str(data / c["sheet"])})
        parts.append({"type": "text", "text": text_of(c, field) + "\n"})
    parts.append({"type": "text", "text": "\n" + ASK[mode]})
    return [{"role": "user", "content": parts}]


def parse_letter(text: str) -> str | None:
    m = re.search(r"Answer:\s*\(?([ABCD])\b", text) or re.search(r"\b([ABCD])\b", text.strip()[:20])
    return m.group(1) if m else None


def text_prompt(item: dict, field: str = "nuance_text", mode: str = "direct", pairwise: bool = False) -> str:
    """The same task for a text-only model: one string, no contact sheets."""
    parts = messages(item, None, field, sheets=False, mode=mode, pairwise=pairwise)[0]["content"]
    return "".join(p["text"] for p in parts)
