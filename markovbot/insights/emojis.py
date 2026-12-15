"""Which emojis someone uses, counted over their messages and the reactions
they gave. The same emoji counts as one however it was written: custom
emojis by id, the others by their Twemoji image."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable

from . import glyphs

_CUSTOM = re.compile(r"<a?:(\w+):(\d+)>")


@dataclass
class EmojiCounts:
    """Uses per emoji key, and a custom emoji's newest name by key."""

    uses: Counter = field(default_factory=Counter)
    names: dict[str, str] = field(default_factory=dict)


@dataclass
class EmojiUse:
    key: str  # a custom emoji's id, or the Twemoji file (else the character)
    name: str
    custom: bool
    in_messages: int
    as_reactions: int

    @property
    def total(self) -> int:
        return self.in_messages + self.as_reactions


def in_messages(contents: Iterable[str]) -> EmojiCounts:
    """Every emoji in the messages, repeats included."""
    counts = EmojiCounts()
    for text in contents:
        if "<" in text:
            for name, emoji_id in _CUSTOM.findall(text):
                counts.uses[emoji_id] += 1
                counts.names[emoji_id] = name
        counts.uses.update(glyphs.find_emoji(text))
    return counts


def _name(key: str, names: dict[str, str]) -> str:
    if key.isdigit():
        return names.get(key, "")
    return glyphs.emoji_text(key) if key.endswith(".png") else key


def top(
    written: EmojiCounts, reactions: Iterable[tuple[str, str, int]], limit: int = 3
) -> list[EmojiUse]:
    """The most used emojis; ``reactions`` are (emoji, name, count) as
    stored (see ``reactions.ReactionEvent``)."""
    given: Counter = Counter()
    names = dict(written.names)
    for emoji, name, count in reactions:
        key = emoji if emoji.isdigit() else glyphs.emoji_file(emoji) or emoji
        given[key] += count
        names.setdefault(key, name)
    found = [
        EmojiUse(
            key,
            _name(key, names),
            key.isdigit(),
            written.uses[key],
            given[key],
        )
        for key in written.uses.keys() | given.keys()
    ]
    found.sort(key=lambda use: (-use.total, use.key))
    return found[:limit]
