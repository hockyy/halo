"""Build 4-way "which moment made chat laugh" items from CC BY streams.

    python -I kairos/build.py --data DIR --videos ID[,ID...] | --pool DIR/pool/pool.csv  [--scribe] [--workers 4]

For each stream: download its chat replay and YouTube's captions (``DIR/raw/{id}/``), find the busiest chat windows
(:mod:`kairos.moments`), make items, then for every moment an item uses: the video section (``DIR/media/``), its
contact sheet with its on-screen chat painted out (``DIR/masks/``, from kairos/masks.py), YouTube's caption text and, with
``--scribe``, Scribe's text with nuance. Writes ``DIR/items/{id}.jsonl`` per stream and ``DIR/streams.jsonl`` with each
stream's counts (why a stream gave no item, too). Only counts of chat are kept, never its text.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kairos import fetch, media  # noqa: E402
from kairos.captions import read_json3, stretch_text  # noqa: E402
from kairos.chat import read_chat  # noqa: E402
from kairos.moments import candidates, items  # noqa: E402

SECTION_WORKERS = 8


def fetch_chat(data: Path, video: str) -> tuple[Path | None, Path | None, dict]:
    raw = data / "raw" / video
    raw.mkdir(parents=True, exist_ok=True)
    meta_path = raw / "meta.json"
    if not meta_path.exists():
        # yt-dlp's messages on Windows are in the console's code page, not UTF-8: undecodable bytes are replaced
        done = subprocess.run(["yt-dlp", "--no-warnings", "-J", "--skip-download", f"https://www.youtube.com/watch?v={video}"],
                              capture_output=True, text=True, encoding="utf-8", errors="replace")
        try:
            full = json.loads(done.stdout) if done.returncode == 0 and done.stdout.strip() else {}
        except json.JSONDecodeError:
            full = {}
        if not full.get("id"):
            raise RuntimeError("could not read the video's page")  # not cached: the next run tries again
        keep = ("id", "title", "channel", "channel_id", "duration", "view_count", "license", "was_live", "language",
                "upload_date")
        meta_path.write_text(json.dumps({k: full.get(k) for k in keep} | {
            "asr": sorted(k for k in (full.get("automatic_captions") or {}) if k.endswith("-orig"))}, ensure_ascii=False),
            encoding="utf-8")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    chat = raw / f"{video}.live_chat.json"
    if not chat.exists():
        langs = ",".join(["live_chat", *meta.get("asr", [])])
        subprocess.run(["yt-dlp", "--no-warnings", "--quiet", "--skip-download", "--write-subs", "--write-auto-subs",
                        "--sub-langs", langs, "--sub-format", "json3/json/best", "-o", str(raw / "%(id)s.%(ext)s"),
                        f"https://www.youtube.com/watch?v={video}"], capture_output=True)
    asr = next(iter(sorted(raw.glob(f"{video}.*-orig.json3"))), None)
    return (chat if chat.exists() else None), asr, meta


def build_stream(data: Path, video: str, use_scribe: bool, all_moments: bool = False, no_media: bool = False) -> dict:
    chat, asr, meta = fetch_chat(data, video)
    row = {"video": video, "channel": meta.get("channel"), "channel_id": meta.get("channel_id"),
           "language": meta.get("language"), "hours": round((meta.get("duration") or 0) / 3600, 2),
           "license": meta.get("license")}
    if chat is None:
        return row | {"status": "no chat replay"}
    messages = read_chat(chat)
    moments = candidates(messages, meta.get("duration") or (messages[-1].t if messages else 0))
    made = items(video, moments)
    row |= {"messages": len(messages), "laughs": sum(m.laugh for m in messages), "candidates": len(moments),
            "items": len(made)}
    if not made:
        return row | {"status": "no item (chat too quiet)"}
    lines = read_json3(asr) if asr else []
    if no_media and not lines:
        return row | {"status": "no captions"}

    def mask_of(stem: str) -> list | None:
        """A section's sheet waits for its frames' masks (kairos/masks.py finds the on-screen chat in each)."""
        path = data / "masks" / f"{stem}.json"
        return json.loads(path.read_text(encoding="utf-8")).get("frames") if path.exists() else None

    fetched: list = []
    fetch_lock = threading.Lock()

    def stream_files() -> tuple[Path, Path]:
        """The whole stream (small), fetched once: the fallback when byte ranges can't give a section."""
        with fetch_lock:
            if not fetched:
                fetched.append(media.fetch_stream(video, data / "raw" / video))
        return fetched[0]

    linked: list = []

    def stream_tracks():
        """The broadcast's picture and sound links with their indexes (kairos/fetch.py), asked once."""
        with fetch_lock:
            if not linked:
                try:
                    linked.append(fetch.tracks(video))
                except fetch.Unavailable:
                    linked.append(None)
        return linked[0]

    def cut(c: dict, mp4: Path) -> None:
        tr = stream_tracks()
        if tr is not None:
            try:
                fetch.picture(tr[0], tr[1], c["start"], c["end"], mp4)
                return
            except fetch.Unavailable:
                pass
        v, a = stream_files()
        media.cut_section(v, a, c["start"], c["end"], mp4)

    def prepare(c: dict) -> dict:
        stem = f"{video}-{int(c['start'])}"
        if no_media:  # YouTube's captions only: nothing downloaded but the chat and the captions
            return {"sheet": None, "asr_text": stretch_text(lines, c["start"], c["end"])}
        mp4 = data / "media" / f"{stem}.mp4"
        if not media.section_ok(mp4, c["end"] - c["start"]):
            # missing, or cut short by a killed run: it is cut again, and whatever was made from it goes too
            for stale in (mp4, data / "media" / f"{stem}.flac", data / "sheets" / f"{stem}.jpg",
                          data / "masks" / f"{stem}.json", data / "scribe" / f"{stem}.json"):
                stale.unlink(missing_ok=True)
            cut(c, mp4)
        extra = {"sheet": None, "asr_text": stretch_text(lines, c["start"], c["end"])}
        mask = mask_of(stem)
        if mask is not None:
            sheet = media.contact_sheet(mp4, data / "sheets" / f"{stem}.jpg", frame_masks=mask)
            extra["sheet"] = f"sheets/{sheet.name}"
        if use_scribe:
            from kairos import scribe

            flac = media.sound(mp4, data / "media" / f"{stem}.flac")
            said = scribe.transcribe(flac, data / "scribe" / f"{stem}.json")
            extra["nuance_text"] = scribe.nuanced_text(said, flac)
            extra["scribe_language"] = said.get("language_code")
        return extra

    # Every candidate with --all-moments (training draws many more 4-way sets from them), else only the items' own.
    unique = {round(m.start, 1): m.to_json() for m in moments} if all_moments else {}
    unique |= {c["start"]: c for item in made for c in item["candidates"]}
    with ThreadPoolExecutor(SECTION_WORKERS) as pool:  # sections download in parallel: each is mostly waiting
        texts = dict(zip(unique, pool.map(prepare, unique.values())))
    if all_moments:
        rows = [m.to_json() | texts[round(m.start, 1)] for m in moments]
        (data / "moments").mkdir(exist_ok=True)
        (data / "moments" / f"{video}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    for item in made:
        for c in item["candidates"]:
            c.update(texts[c["start"]])
        item |= {"channel": meta.get("channel"), "channel_id": meta.get("channel_id"), "language": meta.get("language"),
                 "license": meta.get("license"), "title": meta.get("title")}
    out = data / "items" / f"{video}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in made), encoding="utf-8")
    waiting = 0 if no_media else sum(1 for t in texts.values() if t["sheet"] is None)
    return row | {"status": "ok" if not waiting else f"ok, {waiting} sheets wait for a mask"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--videos")
    ap.add_argument("--pool")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--scribe", action="store_true")
    ap.add_argument("--no-media", action="store_true",
                    help="YouTube's captions only: no sections, sheets or Scribe (free, and fast)")
    ap.add_argument("--all-moments", action="store_true",
                    help="prepare every candidate moment (and write DIR/moments/), not only those in the items")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    data = Path(a.data)
    for sub in ("raw", "media", "sheets", "scribe", "items"):
        (data / sub).mkdir(parents=True, exist_ok=True)
    videos = [v for v in (a.videos or "").split(",") if v]
    if a.pool:
        with open(a.pool, encoding="utf-8") as f:
            videos += [r["id"] for r in csv.DictReader(f)]
    if a.limit:
        videos = videos[: a.limit]

    def run(video: str) -> dict:
        try:
            return build_stream(data, video, a.scribe, a.all_moments, a.no_media)
        except Exception as e:  # one stream's failure is reported, the rest go on
            traceback.print_exc()
            return {"video": video, "status": f"error: {type(e).__name__}"}

    from concurrent.futures import as_completed

    with ThreadPoolExecutor(a.workers) as pool, open(data / "streams.jsonl", "a", encoding="utf-8") as log:
        for done in as_completed([pool.submit(run, v) for v in videos]):  # logged as each stream finishes
            row = done.result()
            log.write(json.dumps(row, ensure_ascii=False) + "\n")
            log.flush()
            print(f"{row['video']}: {row.get('status')} items={row.get('items', 0)}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
