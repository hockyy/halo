"""Speech to text with nuance: ElevenLabs Scribe (paid API) hears the words, who says them, and the sounds between
them (laughter, screams, applause...), and a stretch becomes lines the model reads:

    [0:04] S1: no no no no NO (laughter)
    [0:09] S2: you did that on purpose
    [0:12] [pause 2.6s]

The key is read from ``ELEVENLABS_API_KEY`` or, when unset, the Windows Credential Manager entry the author's Poiesis
uses (service ``poiesis``, user ``ELEVENLABS_API_KEY``). It is never printed or written anywhere.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

URL = "https://api.elevenlabs.io/v1/speech-to-text"
MODEL = "scribe_v3"
PAUSE_S = 2.0  # a silence this long gets its own line
LOUD_DB = 8.0  # a line this much louder than the stretch's median line is marked (loud)


def api_key() -> str:
    key = os.environ.get("ELEVENLABS_API_KEY", "").strip()
    if not key:
        import keyring

        key = (keyring.get_password("poiesis", "ELEVENLABS_API_KEY") or
               keyring.get_password("vtrekoo", "ELEVENLABS_API_KEY") or "").strip()
    if not key or any(c.isspace() for c in key):
        raise RuntimeError("no ElevenLabs key: set ELEVENLABS_API_KEY")
    return key


def transcribe(audio: Path, out: Path, model: str = MODEL) -> dict:
    """Scribe's answer for one file, cached as JSON at ``out``."""
    if out.exists():
        return json.loads(out.read_text(encoding="utf-8"))
    import requests

    import time

    for attempt in range(6):  # rate limits and server errors are waited out: 5, 10, 20, 40, 80 s
        with open(audio, "rb") as f:
            r = requests.post(URL, headers={"xi-api-key": api_key()}, timeout=300,
                              data={"model_id": model, "timestamps_granularity": "word", "tag_audio_events": "true",
                                    "diarize": "true"},
                              files={"file": (audio.name, f)})
        if r.status_code not in (429, 500, 502, 503, 504):
            break
        time.sleep(5 * 2 ** attempt)
    if r.status_code != 200:
        raise RuntimeError(f"Scribe HTTP {r.status_code}")  # the body may echo request details: not shown
    data = r.json()
    out.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return data


def _loudness_db(audio: Path, spans: list[tuple[float, float]]) -> list[float]:
    import soundfile as sf

    wav, sr = sf.read(str(audio), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    out = []
    for a, b in spans:
        seg = wav[int(a * sr): max(int(a * sr) + 1, int(b * sr))]
        rms = float(np.sqrt(np.mean(seg ** 2))) if seg.size else 0.0
        out.append(20 * np.log10(rms + 1e-6))
    return out


def nuanced_text(data: dict, audio: Path | None = None) -> str:
    """Scribe's words as lines: a new line when the speaker changes or after a pause; sounds in brackets as Scribe
    tags them; a long pause on its own line; a line much louder than the rest marked (loud)."""
    words = [w for w in data.get("words", []) if w.get("type") in ("word", "audio_event")]
    speakers = sorted({w.get("speaker_id") for w in words if w.get("speaker_id")})
    many = len(speakers) > 1
    lines: list[dict] = []
    for w in words:
        start, end, text = float(w.get("start", 0)), float(w.get("end", 0)), w.get("text", "").strip()
        if not text:
            continue
        spk = w.get("speaker_id")
        last = lines[-1] if lines else None
        gap = start - last["end"] if last else 0.0
        if last is None or (many and spk != last["speaker"] and w.get("type") == "word") or gap >= PAUSE_S:
            if last is not None and gap >= PAUSE_S:
                lines.append({"start": last["end"], "end": start, "speaker": None, "text": f"[pause {gap:.1f}s]"})
            lines.append({"start": start, "end": end, "speaker": spk, "text": text})
        else:
            last["text"] += " " + text
            last["end"] = end
    if audio is not None and lines:
        spoken = [i for i, ln in enumerate(lines) if not ln["text"].startswith("[pause")]
        dbs = _loudness_db(audio, [(lines[i]["start"], lines[i]["end"]) for i in spoken])
        if dbs:
            median = float(np.median(dbs))
            for i, db in zip(spoken, dbs):
                if db - median >= LOUD_DB:
                    lines[i]["text"] = "(loud) " + lines[i]["text"]
    out = []
    for ln in lines:
        rel = int(ln["start"])
        who = f"S{speakers.index(ln['speaker']) + 1}: " if many and ln["speaker"] in speakers else ""
        out.append(f"[{rel // 60}:{rel % 60:02d}] {who}{ln['text']}")
    return "\n".join(out)
