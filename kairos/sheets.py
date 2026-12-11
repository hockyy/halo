"""Make the contact sheets of every prepared moment whose frames have masks, and write their paths into the items and
moments files. Nothing is downloaded or transcribed: sections, masks and texts are already on disk.

    python -I kairos/sheets.py --data DIR [--workers 8]
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kairos import media  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    data = Path(a.data)
    files = sorted((data / "moments").glob("*.jsonl")) + sorted((data / "items").glob("*.jsonl"))
    stems = set()
    def video_of(f: Path, row: dict) -> str:
        return row.get("video") or f.stem  # a moments file is named after its video

    for f in files:
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            for c in row.get("candidates", [row]):
                stems.add(f"{video_of(f, row)}-{int(c['start'])}")

    def make(stem: str) -> str | None:
        sheet = data / "sheets" / f"{stem}.jpg"
        mask = data / "masks" / f"{stem}.json"
        mp4 = data / "media" / f"{stem}.mp4"
        if sheet.exists():
            return stem
        if not (mask.exists() and mp4.exists()):
            return None
        frames = json.loads(mask.read_text(encoding="utf-8")).get("frames")
        try:
            media.contact_sheet(mp4, sheet, frame_masks=frames)
        except Exception:
            return None
        return stem

    with ThreadPoolExecutor(a.workers) as pool:
        made = {s for s in pool.map(make, sorted(stems)) if s}
    print(f"{len(made)}/{len(stems)} moments have a sheet", file=sys.stderr)

    for f in files:
        rows = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
        for row in rows:
            for c in row.get("candidates", [row]):
                stem = f"{video_of(f, row)}-{int(c['start'])}"
                c["sheet"] = f"sheets/{stem}.jpg" if stem in made else None
        f.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


if __name__ == "__main__":
    main()
