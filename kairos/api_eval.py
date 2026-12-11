"""Score a hosted model on the Kairos eval through OpenRouter: the same items, prompt and scoring as kairos/eval.py, as a
reference point for how hard the task is (it is not part of the rerun, which needs no key).

    python kairos/api_eval.py --model google/gemini-4-hydrogen --items OUT/eval/items.jsonl [--sheets]
        [--field nuance_text] [--effort low] [--workers 8] [--out results.json] [--resume earlier.json]

The key is read from OPENROUTER_API_KEY or halo-private/.env and never printed. Decoding is temperature 0; reasoning
models get ``--effort`` (OpenRouter's unified reasoning setting) and answer with the letter at the end. ``--sheets``
sends each moment's contact sheet as an image. The cost OpenRouter reports is summed into the output. ``--resume``
keeps the answered items of an earlier run (same model and settings) and asks only the rest again, e.g. with a larger
``--max-tokens`` when a reasoning model spent its whole budget thinking and gave no letter.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kairos.eval import busiest_decoy, wilson  # noqa: E402
from kairos.prompt import messages, parse_letter, text_prompt  # noqa: E402

URL = "https://openrouter.ai/api/v1/chat/completions"


def api_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    env = Path(__file__).resolve().parents[1] / ".env"
    if not key and env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if line.startswith("OPENROUTER_API_KEY="):
                key = line.split("=", 1)[1].strip().strip('"')
    if not key:
        raise SystemExit("no OpenRouter key: set OPENROUTER_API_KEY")
    return key


def user_content(item: dict, folder: Path, field: str, sheets: bool) -> str | list[dict]:
    if not sheets:
        return text_prompt(item, field)
    parts = []
    for p in messages(item, folder, field, sheets=True)[0]["content"]:
        if p["type"] == "text":
            parts.append({"type": "text", "text": p["text"]})
        else:
            b64 = base64.b64encode(Path(p["image"]).read_bytes()).decode()
            parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
    return parts


def ask(model: str, content, effort: str | None, max_tokens: int) -> dict:
    body = {"model": model, "messages": [{"role": "user", "content": content}], "temperature": 0,
            "max_tokens": max_tokens, "usage": {"include": True}}
    if effort == "off":  # a direct answer, like the small models give
        body["reasoning"] = {"enabled": False}
    elif effort:
        body["reasoning"] = {"effort": effort}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), method="POST",
                                 headers={"Authorization": f"Bearer {api_key()}", "Content-Type": "application/json",
                                          "X-Title": "Kairos eval"})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                d = json.load(r)
            if "choices" not in d:
                raise RuntimeError(str(d.get("error"))[:200])
            msg = d["choices"][0]["message"]
            return {"text": msg.get("content") or "", "cost": (d.get("usage") or {}).get("cost") or 0.0,
                    "tokens": (d.get("usage") or {}).get("total_tokens")}
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, RuntimeError) as e:
            if attempt == 5:
                return {"text": "", "cost": 0.0, "tokens": None, "error": f"{type(e).__name__}: {str(e)[:200]}"}
            time.sleep(5 * (attempt + 1))
    return {"text": "", "cost": 0.0, "tokens": None}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--field", default="nuance_text")
    ap.add_argument("--sheets", action="store_true")
    ap.add_argument("--effort", default="low", help="reasoning effort for reasoning models; 'off' to turn reasoning off, 'none' to leave it unset")
    ap.add_argument("--max-tokens", type=int, default=4000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out")
    ap.add_argument("--resume", help="an earlier run's output: keep its answered items, ask only the rest again")
    a = ap.parse_args()
    items_path = Path(a.items)
    items = [json.loads(x) for x in items_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    items = items[: a.limit or None]
    effort = None if a.effort == "none" else a.effort
    kept: dict[str, dict] = {}
    prior_cost = 0.0
    if a.resume:
        prior = json.loads(Path(a.resume).read_text(encoding="utf-8"))
        if prior["summary"]["model"] != a.model or prior["summary"].get("effort") != effort:
            raise SystemExit("--resume: the earlier run used another model or effort")
        kept = {r["id"]: r for r in prior["results"] if r["got"] is not None and "error" not in r}
        prior_cost = sum(r["cost"] for r in prior["results"] if r["id"] not in kept)  # spent on the redone items too
        print(f"resume: keeping {len(kept)} answered items, asking {len(items) - len(kept)} again", file=sys.stderr)

    def one(it: dict) -> dict:
        if it["id"] in kept:
            return kept[it["id"]]
        r = ask(a.model, user_content(it, items_path.parent, a.field, a.sheets), effort, a.max_tokens)
        got = parse_letter(r["text"][-200:]) if r["text"] else None
        return {"id": it["id"], "language": it.get("language") or "?", "answer": it["answer"], "got": got,
                "busiest_decoy": busiest_decoy(it), "text": r["text"][-300:], "cost": r["cost"],
                "tokens": r["tokens"], **({"error": r["error"]} if "error" in r else {}),
                **({"max_tokens": a.max_tokens} if a.resume else {})}

    with ThreadPoolExecutor(a.workers) as pool:
        results = list(pool.map(one, items))
    n = len(results)
    k = sum(r["got"] == r["answer"] for r in results)
    lo, hi = wilson(k, n)
    by_lang: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for r in results:
        by_lang[r["language"]][0] += r["got"] == r["answer"]
        by_lang[r["language"]][1] += 1
    summary = {
        "model": a.model, "via": "openrouter", "field": a.field, "sheets": a.sheets, "effort": effort,
        "items": n, "accuracy": round(k / n, 4), "ci95": [round(lo, 4), round(hi, 4)], "chance": 0.25,
        "by_language": {lang: round(c / t, 4) for lang, (c, t) in sorted(by_lang.items())},
        "picked_busiest_decoy": round(sum(r["got"] == r["busiest_decoy"] for r in results) / n, 4),
        "unparsed": sum(r["got"] is None for r in results), "errors": sum("error" in r for r in results),
        "cost_usd": round(sum(r["cost"] for r in results) + prior_cost, 4),
        **({"max_tokens": a.max_tokens, "resumed_from": Path(a.resume).name, "kept": len(kept)} if a.resume
           else {"max_tokens": a.max_tokens}),
    }
    print(json.dumps(summary, indent=1))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps({"summary": summary, "results": results}, ensure_ascii=False, indent=1),
                               encoding="utf-8")


if __name__ == "__main__":
    main()
