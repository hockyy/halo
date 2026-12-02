"""YouTube's own speech-recognition captions (yt-dlp ``*.{lang}-orig.json3``) as timed words, and a stretch of them as
text the model reads: one line per caption, with its time from the start of the stretch."""

from __future__ import annotations

import json
from pathlib import Path


def read_json3(path: str | Path) -> list[tuple[float, float, str]]:
    """Caption lines as (start, end, text), in time order. Empty and newline-only segments are dropped."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    lines = []
    for event in data.get("events", []):
        segs = event.get("segs")
        if not segs:
            continue
        text = "".join(s.get("utf8", "") for s in segs).replace("\n", " ").strip()
        if not text:
            continue
        start = event.get("tStartMs", 0) / 1000.0
        end = start + event.get("dDurationMs", 0) / 1000.0
        lines.append((start, end, " ".join(text.split())))
    lines.sort()
    return lines


def stretch_text(lines: list[tuple[float, float, str]], a: float, b: float) -> str:
    """The captions that start inside [a, b), each as ``[m:ss] text`` relative to ``a``."""
    out = []
    for start, _end, text in lines:
        if a <= start < b:
            rel = int(start - a)
            out.append(f"[{rel // 60}:{rel % 60:02d}] {text}")
    return "\n".join(out)
