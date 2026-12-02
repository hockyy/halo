"""Which chat messages laugh.

Ported from the author's Poiesis / Kairos clip scout (``kairos/moments.py``, ``is_laugh``), so the labels here match
the scout's: English, Indonesian and Spanish laugh words, emoji, the Japanese / Chinese / Korean laughs, runs of ``w``,
and emotes whose names say laugh (``:_heh:``, ``:_inahoLmao:``, ``croniLUL``).
"""

from __future__ import annotations

import re
from functools import lru_cache

# A message that laughs: whole words, any case; emoji and the CJK laughs anywhere. "dead" (I'm dead) is not a game title.
LAUGH = re.compile(
    r"(?i)\b(?:l+o+l+|lmf?a+o+|rofl|kek[wl]+|omegalul|lul[wz]?|icant|i cant|"
    r"(?<!red )dead(?! (?:by daylight|space|cells|island|rising|redemption|rails|realm|souls))|"
    # any haha: a word of only h and a, four letters or more with two h's (haha, ahaha, hahaa), and bwahaha
    r"(?=[ah]*h[ah]*h)[ah]{4,}|bwa+(?:ha)+h*|he(?:he)*h+|(?:he){2,}|xd+|wk(?:wk)+w?|w+k+w+k*|(?:kw){2,}k?|ngakak|(?:ja){2,}j?|(?:je){2,}j?|"
    r"anjir|anjay|awokawok\w*|asw|kocak|kusa+|(?:xi){2,}x?|(?:hi){3,}|"
    # Indonesian chat mashes w and k with a and o in any order (wkwkwk, wkao, akwak): four or more, with a w and a k
    r"(?!kawa\b)(?=[aokqw]*w)(?=[aokqw]*k)[aokqw]{4,})\b"
    r"|💀|😭|😂|🤣|😆|😹|🤭|🌱|🌿"
    r"|大草原|草(?![原地])|笑(?!顔)|ワロ[タス]|わろた|爆笑|ㅋ{2,}|ㅎ{2,}|哈哈+|笑死|ｗ|Ｗ"
    r"|[はハ]{3,}|[あア][はハ]{2,}|[ふフ]{3,}|[えエ][へヘ]{2,}|[へヘ]{3,}"
)
# Japanese chat laughs with the letter w, a run of them or one at the end; a lone "W" is a win, "aww"/"WW2" are not it.
_W_RUN = re.compile(r"(?<![A-Za-z0-9_.@/#-])[wW]{2,}(?![A-Za-z0-9_@/-]|\.[A-Za-z])")
_AFTER_JAPANESE = "぀-ヿ㐀-鿿"  # kana and the ideograph blocks
_W_END = re.compile(r"(?<![A-Za-z0-9_.@/#'-])w[\s.!?。…]*$|(?<=[" + _AFTER_JAPANESE + r"])w+(?![A-Za-z0-9_])")
# A custom emoji (":_heh:") or a channel's emote ("croniLUL") laughs when a word in its name does.
_SHORTCUT = re.compile(r":(\w[^\s:]{0,63}):")
_NAME_WORDS = re.compile(r"[A-Z]{2,}(?![a-z])|[A-Z]?[a-z]+|[^\W\d_]+|\d+")
_LAUGH_NAME = re.compile(
    r"(?i)^(?:laugh\w*|laughing|l+o+l+s?|lmf?a+o+|rofl\w*|kek[a-z]*|lul[wz]?|omegalul|heh+|hehe+|ha(?:ha)+h*|wkwk\w*|"
    r"ngakak|xd+|lel|joy|giggl\w*|chuckl\w*|wheez\w*|wara(?:i|u|ta|tta|ota)?|kusa|w{2,})$|草|笑|ワロ|わろ|爆笑|ｗ"
)
# YouTube's own emoji are named by their look, not their meaning: these are the faces its chats laugh with.
LAUGH_FACES = frozenset({"face-blue-smiling", "face-red-droopy-eyes", "face-purple-smiling-tears"})
# A message relayed from another platform's chat names its writer first ("[YT] name: text"): the name is dropped.
RELAY = re.compile(r"^\W*\[(?:YT|TWITCH|TT|TIKTOK)\]\s*[^:]{1,40}:\s*", re.IGNORECASE)


def message_text(raw: str) -> str:
    """A chat message without a relay's writer."""
    return RELAY.sub("", raw.strip())


@lru_cache(maxsize=1 << 16)
def is_laugh(text: str) -> bool:
    """Whether a chat message laughs (see the module docstring)."""
    if LAUGH.search(text):
        return True
    named = _SHORTCUT.findall(text)
    if LAUGH_FACES.intersection(named):
        return True
    plain = _SHORTCUT.sub(" ", text)  # an emote's shortcut sits against its words; they are read without it
    if _W_RUN.search(plain) or _W_END.search(plain.rstrip()):
        return True
    named += [word for word in plain.split() if re.search(r"[a-z][A-Z]", word)]  # croniLUL, pepeLaugh
    return any(_LAUGH_NAME.search(part) for name in named for part in _NAME_WORDS.findall(name))
