"""Candidate moments of a stream and 4-way items: which of these moments made chat laugh the most?

A candidate is a moment chat reacted to: one of the stream's busiest windows of chat. Its laughs are counted in the
window it starts, ``LAG_S`` later (chat reacts after the stream). The model reads the same stretch for every candidate,
``LEAD_S`` before the window to its end, so where the laughs fall inside a stretch gives nothing away.

An item is four candidates of one stream. Its winner laughed at least ``RATIO`` times as much as every other one and at
least ``MIN_LAUGHS`` times; the other three are the decoys: moments chat was busy at but laughed less (a raid, Super
Chat reading, a hype moment, a sad story). Only counts are kept, never chat text.
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass

from kairos.chat import Message

WINDOW_S = 60.0  # the window chat's laughs are counted in
LAG_S = 6.0  # chat reacts this long after the stream
LEAD_S = 30.0  # what the model reads before the window: the setup
SKIP_START_S = 600.0  # a stream's opening: greetings
GOODBYE_S = 180.0  # a stream's last minutes: goodbyes
STEP_S = 5.0
CANDIDATES = 16  # busiest windows kept per stream
RATIO = 2.0
MIN_LAUGHS = 10
PER_STREAM = 6  # items per stream at most
LETTERS = "ABCD"


@dataclass
class Moment:
    start: float  # the stretch the model reads: [start, end]
    end: float
    window: tuple[float, float]  # where chat's laughs are counted (already shifted by LAG_S)
    laughs: int
    messages: int

    def to_json(self) -> dict:
        d = asdict(self)
        d["window"] = [round(x, 1) for x in self.window]
        d["start"], d["end"] = round(self.start, 1), round(self.end, 1)
        return d


def _count(times: list[float], a: float, b: float) -> int:
    import bisect

    return bisect.bisect_left(times, b) - bisect.bisect_left(times, a)


def candidates(messages: list[Message], duration: float, n: int = CANDIDATES) -> list[Moment]:
    """The stream's ``n`` busiest non-overlapping chat windows, in time order."""
    texts = [m.t for m in messages if m.kind == "text"]
    laughs = [m.t for m in messages if m.laugh]
    first = max(SKIP_START_S, LEAD_S)
    last = duration - GOODBYE_S - WINDOW_S - LAG_S
    scored = []
    s = first
    while s <= last:
        a, b = s + LAG_S, s + LAG_S + WINDOW_S
        scored.append((_count(texts, a, b), s))
        s += STEP_S
    scored.sort(key=lambda x: -x[0])
    chosen: list[float] = []
    gap = WINDOW_S + LEAD_S  # stretches never overlap
    for busy, s in scored:
        if busy == 0 or len(chosen) >= n:
            break
        if all(abs(s - c) >= gap for c in chosen):
            chosen.append(s)
    out = []
    for s in sorted(chosen):
        a, b = s + LAG_S, s + LAG_S + WINDOW_S
        out.append(Moment(s - LEAD_S, s + WINDOW_S, (a, b), _count(laughs, a, b), _count(texts, a, b)))
    return out


def items(video: str, moments: list[Moment], seed: int = 0, per_stream: int = PER_STREAM,
          ratio: float = RATIO, min_laughs: int = MIN_LAUGHS) -> list[dict]:
    """Up to ``per_stream`` 4-way items, each winner a different moment, answer letters balanced by the seed."""
    rng = random.Random(f"{video}:{seed}")
    winners = [m for m in moments if m.laughs >= min_laughs]
    rng.shuffle(winners)
    out = []
    for w in winners:
        decoys = [m for m in moments if m is not w and m.laughs * ratio <= w.laughs]
        if len(decoys) < 3:
            continue
        chosen = rng.sample(decoys, 3)
        slot = len(out) % 4  # balanced letters within a stream; streams start at different slots below
        slot = (slot + rng.randrange(4)) % 4 if not out else slot
        four = chosen[:]
        four.insert(slot, w)
        out.append({"id": f"{video}-{len(out)}", "video": video, "answer": LETTERS[slot],
                    "candidates": [m.to_json() for m in four]})
        if len(out) >= per_stream:
            break
    return out
