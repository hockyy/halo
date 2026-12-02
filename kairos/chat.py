"""Read a YouTube chat replay (yt-dlp's ``*.live_chat.json``) into timed messages, without who wrote them.

Only the time (seconds into the video), the text and the kind of each message are kept: viewer names, channel ids and
avatars are never read, so nothing personal can reach the dataset. The dataset itself publishes counts only.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from kairos.laughs import is_laugh, message_text

_RENDERERS = (
    ("text", "liveChatTextMessageRenderer"),
    ("paid", "liveChatPaidMessageRenderer"),  # a Super Chat
    ("sticker", "liveChatPaidStickerRenderer"),
    ("member", "liveChatMembershipItemRenderer"),
)


@dataclass(frozen=True)
class Message:
    t: float  # seconds into the video
    text: str
    kind: str  # text | paid | sticker | member
    laugh: bool


def _runs_text(runs: list[dict]) -> str:
    parts = []
    for run in runs:
        if "text" in run:
            parts.append(run["text"])
        elif "emoji" in run:
            emoji = run["emoji"]
            shortcuts = emoji.get("shortcuts") or []
            if emoji.get("isCustomEmoji") and shortcuts:
                parts.append(shortcuts[0])
            else:
                parts.append(emoji.get("emojiId") or (shortcuts[0] if shortcuts else ""))
    return "".join(parts)


def read_chat(path: str | Path) -> list[Message]:
    """Every message of a replay with a time at or after the start of the video, in time order."""
    out: list[Message] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            replay = record.get("replayChatItemAction") or {}
            offset = replay.get("videoOffsetTimeMsec")
            if offset is None:
                continue
            t = int(offset) / 1000.0
            if t < 0:
                continue
            for action in replay.get("actions", []):
                item = (action.get("addChatItemAction") or {}).get("item") or {}
                for kind, key in _RENDERERS:
                    if key in item:
                        body = item[key]
                        message = body.get("message") or body.get("headerSubtext") or {}
                        text = message_text(_runs_text(message.get("runs", [])))
                        out.append(Message(t, text, kind, bool(text) and is_laugh(text)))
    out.sort(key=lambda m: m.t)
    return out
