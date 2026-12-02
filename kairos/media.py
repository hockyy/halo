"""A candidate's stretch of a stream as files: the video section (yt-dlp), its sound for speech recognition, and a
contact sheet (frames in reading order, each stamped with its time in the stretch). Uses yt-dlp and ffmpeg from PATH."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def fetch_stream(video_id: str, folder: Path) -> tuple[Path, Path]:
    """The whole stream once, small: video at most 240p (a sheet's frames are 384 px wide) and low-bitrate sound
    (enough for speech recognition). Sections are then cut locally, which is exact and takes seconds, where asking
    YouTube for each section is slow. yt-dlp writes ``.part`` files and renames them when done."""
    folder.mkdir(parents=True, exist_ok=True)
    url = f"https://www.youtube.com/watch?v={video_id}"
    picks = ((folder / f"{video_id}.v.mp4", "bv*[height<=240][ext=mp4]/bv*[height<=240]/wv*"),
             (folder / f"{video_id}.a.m4a", "ba[ext=m4a][abr<=72]/ba[ext=m4a]/ba"))
    for out, fmt in picks:
        if not (out.exists() and out.stat().st_size > 0):
            subprocess.run(["yt-dlp", "--no-warnings", "--quiet", "-f", fmt, "-o", str(out), url], check=True,
                           capture_output=True)
    return picks[0][0], picks[1][0]


def cut_section(video: Path, sound_file: Path, start: float, end: float, out: Path) -> Path:
    """[start, end] of a fetched stream as one MP4, cut exactly. Written under a temporary name and renamed, so a
    killed cut never leaves a file that looks finished."""
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".tmp.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{start:.2f}", "-i", str(video), "-ss", f"{start:.2f}",
                    "-i", str(sound_file), "-t", f"{end - start:.2f}", "-map", "0:v:0", "-map", "1:a:0",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "26", "-c:a", "aac", "-b:a", "96k", str(tmp)],
                   check=True, capture_output=True)
    tmp.replace(out)
    return out


def section_ok(path: Path, expected: float) -> bool:
    """A finished section: it has video and sound and lasts at least 90% of what was asked."""
    if not path.exists() or path.stat().st_size == 0:
        return False
    done = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type:format=duration", "-of", "json",
                           str(path)], capture_output=True, text=True)
    if done.returncode != 0:
        return False
    import json

    info = json.loads(done.stdout or "{}")
    kinds = {s.get("codec_type") for s in info.get("streams", [])}
    try:
        length = float(info.get("format", {}).get("duration", 0))
    except (TypeError, ValueError):
        length = 0.0
    return {"video", "audio"} <= kinds and length >= 0.9 * expected


def download_section(video_id: str, start: float, end: float, out: Path, height: int = 360) -> Path:
    """The stream's [start, end] at most ``height`` px tall, cut at those exact times (re-encoded at the cuts)."""
    if out.exists() and out.stat().st_size > 0:
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    fmt = f"bv*[height<={height}][ext=mp4]+ba[ext=m4a]/b[height<={height}]/b"
    cmd = ["yt-dlp", "--no-warnings", "--quiet", "-f", fmt, "--download-sections", f"*{start:.2f}-{end:.2f}",
           "--force-keyframes-at-cuts", "--merge-output-format", "mp4", "-o", str(out),
           f"https://www.youtube.com/watch?v={video_id}"]
    subprocess.run(cmd, check=True, capture_output=True)
    return out


def duration(path: Path) -> float:
    done = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                          check=True, capture_output=True, text=True)
    return float(done.stdout.strip())


def sound(video: Path, out: Path) -> Path:
    """Mono 16 kHz FLAC of a section, for speech recognition and loudness."""
    if not out.exists():
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(video), "-vn", "-ac", "1", "-ar", "16000", "-c:a", "flac",
                        str(out)], check=True, capture_output=True)
    return out


def frame(video: Path, t: float, out: Path) -> Path:
    """One frame of a section at ``t`` seconds, as PNG."""
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t:.2f}", "-i", str(video), "-frames:v", "1", str(out)],
                   check=True, capture_output=True)
    return out


SHEET_FRAMES = 6


def sheet_times(total: float, n: int = SHEET_FRAMES) -> list[float]:
    """Where a sheet's frames are taken: ``n`` times spread evenly over a section of ``total`` seconds."""
    return [(i + 0.5) * total / n for i in range(n)]


def contact_sheet(video: Path, out: Path, n: int = SHEET_FRAMES, cols: int = 3, frame_w: int = 384,
                  crop: tuple[float, float, float, float] | None = None,
                  frame_masks: list[list[tuple[float, float, float, float]] | None] | None = None) -> Path:
    """``n`` frames spread evenly over the section, ``cols`` a row, each stamped ``m:ss``. ``crop`` is (x, y, w, h) as
    fractions of the frame, to keep only the part worth seeing. ``frame_masks`` holds, per frame, boxes in the same
    fractions painted black first (the on-screen chat, which would give the answer away and shows viewers' names), or
    None for a frame that is not shown at all (its chat could not be found for sure)."""
    if out.exists():
        return out
    total = duration(video)
    times = sheet_times(total, n)
    frames = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, t in enumerate(times):
            png = frame(video, t, Path(tmp) / f"{i}.png")
            img = Image.open(png).convert("RGB")
            boxes = frame_masks[i] if frame_masks is not None else []
            W, H = img.size
            paint = ImageDraw.Draw(img)
            if boxes is None:
                paint.rectangle((0, 0, W, H), fill="black")
                paint.text((W // 2 - 20, H // 2 - 6), "(hidden)", fill="gray", font=ImageFont.load_default())
            else:
                for x, y, w, h in boxes:
                    paint.rectangle((int(x * W), int(y * H), int((x + w) * W), int((y + h) * H)), fill="black")
            if crop:
                x, y, w, h = crop
                W, H = img.size
                img = img.crop((int(x * W), int(y * H), int((x + w) * W), int((y + h) * H)))
            img = img.resize((frame_w, max(1, round(img.height * frame_w / img.width))))
            frames.append(img)
    fh = frames[0].height
    rows = (n + cols - 1) // cols
    sheet = Image.new("RGB", (cols * frame_w, rows * fh), "black")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    for i, (img, t) in enumerate(zip(frames, times)):
        x, y = (i % cols) * frame_w, (i // cols) * fh
        sheet.paste(img, (x, y))
        label = f"{int(t) // 60}:{int(t) % 60:02d}"
        draw.rectangle((x, y, x + 34, y + 14), fill="black")
        draw.text((x + 3, y + 2), label, fill="white", font=font)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=88)
    return out
