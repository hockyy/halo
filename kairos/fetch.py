"""A stretch of a finished YouTube broadcast by byte range: only its seconds, in a second or two.

Ported from the author's Poiesis / Kairos (``kairos/fetch.py``). A finished broadcast's DASH formats are fragmented
MP4: an init segment (``ftyp`` and ``moov``), a ``sidx`` box that indexes every fragment by its bytes and its time,
then the fragments. So a stretch is two small requests: the head, whose index says which bytes hold the stretch's
seconds, then those bytes, which behind the init segment are a file ffmpeg reads from its first fragment. yt-dlp's
``--download-sections`` takes minutes for the same stretch, as its ffmpeg seeks through the remote file.

A format the video lacks, a file without an index (a broadcast YouTube is still processing), or a link that ignores
byte ranges raises :class:`Unavailable`, and the caller falls back to fetching the whole stream.
"""

from __future__ import annotations

import os
import struct
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

VIDEO_ITAGS = ("133", "134", "160")  # H.264 MP4 at 240p, else 360p, else 144p: a sheet's frames are 384 px wide
AUDIO_ITAGS = ("139", "140")  # AAC in MP4: 48 kb/s (enough to hear speech), else 128 kb/s
FORMATS = "/".join(f"{v}+{a}" for v in VIDEO_ITAGS for a in AUDIO_ITAGS)
HEAD_BYTES = 1 << 16
MAX_HEAD_BYTES = 1 << 23
MAX_STRETCH_S = 900.0
MAX_STRETCH_BYTES = 96 << 20
TIMEOUT_S = 60.0
RETRIES = 3

_session = threading.local()


class Unavailable(Exception):
    """A stretch the byte ranges can't give."""


@dataclass(frozen=True)
class Fragment:
    start: int  # bytes [start, end)
    end: int
    t0: float  # seconds [t0, t1) on the stream's clock
    t1: float


@dataclass(frozen=True)
class Index:
    init: bytes
    fragments: tuple[Fragment, ...]

    def covering(self, a: float, b: float) -> list[Fragment]:
        return [f for f in self.fragments if f.t1 > a and f.t0 < b]


def boxes(data: bytes):
    """Top-level MP4 boxes whose header is in ``data``: (type, start, size, header size)."""
    at = 0
    while at + 8 <= len(data):
        size, kind = struct.unpack(">I4s", data[at:at + 8])
        header = 8
        if size == 1:
            if at + 16 > len(data):
                return
            size = struct.unpack(">Q", data[at + 8:at + 16])[0]
            header = 16
        if size < header:
            return
        yield kind.decode("latin-1"), at, size, header
        at += size


def parse_sidx(body: bytes, anchor: int) -> list[Fragment]:
    """A ``sidx`` box's references as fragments (ISO 14496-12, 8.16.3); ``anchor`` is the first byte after the box."""
    if len(body) < 24 or (body[0] != 0 and len(body) < 32):
        raise Unavailable("its index is cut short")
    version = body[0]
    _ref_id, timescale = struct.unpack(">II", body[4:12])
    at = 12
    if version == 0:
        earliest, first = struct.unpack(">II", body[at:at + 8])
        at += 8
    else:
        earliest, first = struct.unpack(">QQ", body[at:at + 16])
        at += 16
    count = struct.unpack(">H", body[at + 2:at + 4])[0]
    at += 4
    if not timescale or len(body) < at + 12 * count:
        raise Unavailable("its index is cut short")
    offset, t = anchor + first, earliest / timescale
    out = []
    for _ in range(count):
        ref, duration, _sap = struct.unpack(">III", body[at:at + 12])
        at += 12
        if ref >> 31:
            raise Unavailable("its index points at other indexes")
        size, seconds = ref & 0x7FFFFFFF, duration / timescale
        out.append(Fragment(offset, offset + size, t, t + seconds))
        offset += size
        t += seconds
    return out


def index_in(head: bytes) -> Index | int:
    """The index read from a file's first bytes, or how many first bytes it takes to read it."""
    init_end, need = None, len(head) * 2
    for kind, at, size, header in boxes(head):
        if kind == "moov":
            init_end = at + size
        elif kind == "sidx":
            if init_end is None:
                raise Unavailable("it has no init segment before its index")
            if at + size > len(head):
                return at + size
            return Index(head[:init_end], tuple(parse_sidx(head[at + header:at + size], at + size)))
        elif kind in ("moof", "mdat"):
            raise Unavailable("it has no index")
        need = max(need, at + size + 8)
    return need


def _get_range(url: str, lo: int, hi: int) -> bytes:
    """Bytes ``lo`` to ``hi`` (included) of ``url``. No message quotes the link: it is long and signed."""
    import requests

    if not hasattr(_session, "s"):
        _session.s = requests.Session()
    last = None
    for _ in range(RETRIES):
        try:
            r = _session.s.get(url, headers={"Range": f"bytes={lo}-{hi}"}, timeout=TIMEOUT_S)
        except requests.RequestException as error:
            last = type(error).__name__
            continue
        if r.status_code in (200, 206):
            if r.status_code != 206 and len(r.content) > hi - lo + 1:
                raise Unavailable("its link doesn't answer in byte ranges")
            return r.content
        last = f"HTTP {r.status_code}"
    raise Unavailable(f"its link didn't answer ({last})")


def read_index(url: str) -> Index:
    head = _get_range(url, 0, HEAD_BYTES - 1)
    while True:
        found = index_in(head)
        if isinstance(found, Index):
            return found
        if len(head) < HEAD_BYTES or found > MAX_HEAD_BYTES:
            raise Unavailable("it has no index")
        more = _get_range(url, len(head), found - 1)
        if not more:
            raise Unavailable("its head ended before its index")
        head += more


class Track:
    """One format of a broadcast: its direct link and its index, read once."""

    def __init__(self, url: str):
        self.url = url
        self._index: Index | str | None = None
        self._lock = threading.Lock()

    @property
    def index(self) -> Index:
        with self._lock:
            if self._index is None:
                try:
                    self._index = read_index(self.url)
                except Unavailable as error:
                    self._index = str(error)
                    raise
            if isinstance(self._index, str):
                raise Unavailable(self._index)
            return self._index

    def stretch(self, a: float, b: float) -> bytes:
        """The init segment and the fragments over ``a``-``b`` seconds, fetched in one request."""
        index = self.index
        use = index.covering(a, b)
        if not use:
            raise Unavailable(f"its index has nothing at {a:.0f}-{b:.0f} s")
        if use[-1].t1 - use[0].t0 > MAX_STRETCH_S or use[-1].end - use[0].start > MAX_STRETCH_BYTES:
            raise Unavailable("its index gives no stretch that short")
        data = _get_range(self.url, use[0].start, use[-1].end - 1)
        if len(data) != use[-1].end - use[0].start:
            raise Unavailable("the stretch came down short")
        return index.init + data


def itag_of(link: str) -> str:
    found = parse_qs(urlsplit(link).query).get("itag")
    if found:
        return found[0]
    parts = urlsplit(link).path.split("/")
    return parts[parts.index("itag") + 1] if "itag" in parts and parts.index("itag") + 1 < len(parts) else ""


def tracks(video_id: str) -> tuple[Track, Track]:
    """The picture and sound tracks of a broadcast, from one ``yt-dlp -g`` call."""
    done = subprocess.run(["yt-dlp", "--no-warnings", "--no-playlist", "-f", FORMATS, "-g",
                           f"https://www.youtube.com/watch?v={video_id}"], capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=120)
    found = {itag_of(line.strip()): line.strip() for line in (done.stdout or "").splitlines()
             if line.startswith("http")}
    video = next((found[i] for i in VIDEO_ITAGS if i in found), None)
    audio = next((found[i] for i in AUDIO_ITAGS if i in found), None)
    if not video or not audio:
        raise Unavailable("no DASH MP4 picture and sound")
    return Track(video), Track(audio)


def picture(video: Track, audio: Track, a: float, b: float, out: Path) -> Path:
    """[a, b] of the broadcast with its sound as one MP4, cut on the stream's own clock (re-encoded, so exact).
    Written under a temporary name and renamed, so a file under its name is whole."""
    pic, snd = video.stretch(a, b), audio.stretch(a, b)
    out.parent.mkdir(parents=True, exist_ok=True)
    parts = (out.with_name(f".{out.stem}.part.mp4"), out.with_name(f".{out.stem}.part.m4a"))
    tmp = out.with_name(f".{out.stem}.tmp.mp4")
    try:
        parts[0].write_bytes(pic)
        parts[1].write_bytes(snd)
        cmd = ["ffmpeg", "-v", "error", "-y", "-copyts", "-i", str(parts[0]), "-i", str(parts[1]),
               "-ss", f"{a:.6f}", "-t", f"{b - a:.6f}", "-map", "0:v:0", "-map", "1:a:0", "-pix_fmt", "yuv420p",
               "-c:v", "libx264", "-preset", "veryfast", "-crf", "26", "-c:a", "aac", "-b:a", "96k",
               "-movflags", "+faststart", str(tmp)]
        done = subprocess.run(cmd, capture_output=True, timeout=300)
        if done.returncode != 0:
            raise Unavailable("ffmpeg couldn't cut it")
        os.replace(tmp, out)
        return out
    finally:
        for p in (*parts, tmp):
            p.unlink(missing_ok=True)
