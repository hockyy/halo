"""Find past live streams on YouTube that their creators licensed CC BY, with a chat replay.

    python -I kairos/find_streams.py --out DIR [--queries FILE] [--min-views 1000] [--check 400]

1. Searches YouTube with its own filter for Creative Commons and long videos (``sp=EgQYAjAB``) for each query.
2. Keeps videos of an hour or more with enough views, leaving out clip, highlight and compilation uploads.
3. Reads each kept video's page (most viewed first) and keeps it only when YouTube shows the CC BY licence, it was a
   live stream, and it has a chat replay.

Writes ``DIR/search/*.json`` (raw search pages), ``DIR/videos/{id}.json`` (each video's metadata) and
``DIR/pool.csv``. Nothing is downloaded but metadata. Uses yt-dlp from PATH.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CC_LONG = "EgQYAjAB"  # YouTube search filter: Creative Commons, over 20 minutes
CC_BY = "Creative Commons Attribution license (reuse allowed)"
NOT_A_STREAM = re.compile(r"(?i)\b(?:clips?|highlights?|best of|compilation|kirinuki|moments|#shorts|shorts|recap|"
                          r"funniest|edit(?:ed)?|potongan|cuplikan)\b")

QUERIES_EN = """just chatting stream; zatsudan stream; vtuber debut stream; vtuber collab stream; vtuber karaoke stream;
horror game stream; minecraft stream; minecraft hardcore stream; lethal company stream; phasmophobia stream;
content warning stream; repo game stream; peak game stream; jackbox stream; geoguessr stream; react stream;
reacting to memes stream; reddit reading stream; storytime stream; try not to laugh stream; podcast live stream;
birthday stream; anniversary stream; subathon stream; marshmallow reading stream; superchat reading stream;
q&a stream; tier list stream; debate stream; trivia stream; would you rather stream; game night stream;
mario kart stream; among us stream; fall guys stream; elden ring stream; dark souls stream; pokemon stream;
hollow knight stream; silksong stream; balatro stream; stardew valley stream; terraria stream; sims stream;
gta rp stream; valorant stream; league of legends stream; overwatch stream; apex legends stream; fortnite stream;
dead by daylight stream; roblox stream; chess stream; art stream; drawing stream; cooking stream; watch party stream;
speedrun stream; first time playing stream; scary game stream; indie game stream; puzzle game stream;
english vtuber stream; indie vtuber stream; vtuber gaming stream; vtuber chatting stream"""

QUERIES_ID = """live streaming indonesia; mabar live; ngobrol santai live; live minecraft indonesia; live horror indonesia;
live mobile legends indonesia; live valorant indonesia; live free fire indonesia; live pubg mobile indonesia;
live roblox indonesia; live gta roleplay indonesia; live genshin indonesia; live among us indonesia;
live phasmophobia indonesia; live dbd indonesia; live karaoke indonesia; live nobar indonesia; podcast live indonesia;
live reaction indonesia; live santai malam; live dadakan; live subathon indonesia; vtuber indonesia live;
vtuberid live; vtuber indonesia debut; vtuber indonesia zatsudan; vtuber indonesia karaoke; vtuber indonesia collab;
live game horror lucu; live ngakak; live gaming indonesia; live main game bareng; live ngobrol bareng penonton;
live baca komentar; live tier list indonesia; live lethal company indonesia; live repo indonesia; live peak indonesia"""


def _queries(path: str | None) -> list[str]:
    text = Path(path).read_text(encoding="utf-8") if path else QUERIES_EN + ";" + QUERIES_ID
    return [q.strip() for q in re.split(r"[;\n]", text) if q.strip()]


def _yt_json(args: list[str]) -> dict | None:
    # yt-dlp's messages on Windows are in the console's code page, not UTF-8: undecodable bytes are replaced
    done = subprocess.run(["yt-dlp", "--no-warnings", "-J", *args], capture_output=True, text=True, encoding="utf-8",
                          errors="replace")
    if done.returncode != 0 or not done.stdout.strip():
        return None
    try:
        return json.loads(done.stdout)
    except json.JSONDecodeError:
        return None


def search(query: str, out: Path) -> list[dict]:
    path = out / "search" / (re.sub(r"\W+", "_", query).strip("_") + ".json")
    if path.exists():
        page = json.loads(path.read_text(encoding="utf-8"))
    else:
        url = "https://www.youtube.com/results?" + urllib.parse.urlencode({"search_query": query, "sp": CC_LONG})
        page = _yt_json(["--flat-playlist", "--playlist-end", "120", url]) or {"entries": []}
        path.write_text(json.dumps(page, ensure_ascii=False), encoding="utf-8")
    return [e for e in page.get("entries") or [] if e.get("id")]


def check(video_id: str, out: Path) -> dict | None:
    path = out / "videos" / f"{video_id}.json"
    if path.exists():
        meta = json.loads(path.read_text(encoding="utf-8"))
    else:
        meta = _yt_json(["--skip-download", f"https://www.youtube.com/watch?v={video_id}"])
        if meta is None:
            return None
        keep = ("id", "title", "channel", "channel_id", "duration", "view_count", "license", "was_live", "live_status",
                "language", "upload_date", "release_timestamp", "categories", "tags")
        meta = {k: meta.get(k) for k in keep} | {
            "live_chat": "live_chat" in (meta.get("subtitles") or {}),
            "asr": sorted(k for k in (meta.get("automatic_captions") or {}) if k.endswith("-orig")),
        }
        path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--queries")
    ap.add_argument("--min-views", type=int, default=1000)
    ap.add_argument("--min-hours", type=float, default=1.0)
    ap.add_argument("--check", type=int, default=400, help="how many candidates to read, most viewed first")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    out = Path(a.out)
    (out / "search").mkdir(parents=True, exist_ok=True)
    (out / "videos").mkdir(parents=True, exist_ok=True)

    queries = _queries(a.queries)
    with ThreadPoolExecutor(a.workers) as pool:
        pages = list(pool.map(lambda q: search(q, out), queries))
    seen: dict[str, dict] = {}
    for entries in pages:
        for e in entries:
            seen.setdefault(e["id"], e)
    candidates = [e for e in seen.values()
                  if (e.get("duration") or 0) >= a.min_hours * 3600 and (e.get("view_count") or 0) >= a.min_views
                  and not NOT_A_STREAM.search(e.get("title") or "")]
    candidates.sort(key=lambda e: -(e.get("view_count") or 0))
    print(f"{len(queries)} queries, {len(seen)} videos, {len(candidates)} candidates; reading {min(a.check, len(candidates))}",
          file=sys.stderr)

    with ThreadPoolExecutor(a.workers) as pool:
        metas = list(pool.map(lambda e: check(e["id"], out), candidates[: a.check]))
    rows = [m for m in metas if m and m.get("license") == CC_BY and m.get("was_live") and m.get("live_chat")]
    fields = ["id", "channel", "channel_id", "hours", "view_count", "language", "asr", "upload_date", "title"]
    with open(out / "pool.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for m in rows:
            w.writerow({"id": m["id"], "channel": m.get("channel"), "channel_id": m.get("channel_id"),
                        "hours": round((m.get("duration") or 0) / 3600, 2), "view_count": m.get("view_count"),
                        "language": m.get("language"), "asr": " ".join(m.get("asr") or []),
                        "upload_date": m.get("upload_date"), "title": m.get("title")})
    channels = {m.get("channel_id") for m in rows}
    print(f"pool: {len(rows)} CC BY past live streams with chat replay, {len(channels)} channels -> {out / 'pool.csv'}",
          file=sys.stderr)


if __name__ == "__main__":
    main()
