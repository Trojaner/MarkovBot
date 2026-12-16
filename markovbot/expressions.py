"""Custom emojis and stickers, with their images.

Those people use come along with what is stored anyway: the text and
metadata of every message (``messages.store``) and the reactions
(``reactions.store``). A client also sends the whole lists of its servers
(the ingestion API), which say where each one belongs. The
images are downloaded from Discord's CDN once each and kept in the
database (``run_images``), since a deleted emoji or sticker takes its
image with it sooner or later."""

from __future__ import annotations

import asyncio
import json
import re
from typing import TYPE_CHECKING, Any, Iterable, NamedTuple

import discord

from .profiles import store_images

if TYPE_CHECKING:
    from .bot import MarkovBot
    from .messages import MessageRow
    from .reactions import ReactionEvent

_WRITTEN = re.compile(r"<(a?):(\w{1,64}):(\d{15,20})>")
MAX_NAME = 64
# Not there, not allowed, or not in the format asked for: no use asking again.
GONE = (403, 404, 415)
MAX_IMAGE_BYTES = 8 * 1024 * 1024

# Discord's sticker formats: PNG and APNG are both served as .png.
LOTTIE, GIF = 3, 4


class Emoji(NamedTuple):
    id: int
    name: str
    animated: bool
    guild_id: int | None = None  # known from a server's own list only


class Sticker(NamedTuple):
    id: int
    name: str
    format: int
    guild_id: int | None = None


def _id(value: Any) -> int | None:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number if 0 < number < 2**63 else None


def _name(value: Any) -> str:
    return str(value or "").replace("\0", "")[:MAX_NAME]


def in_text(text: str) -> list[Emoji]:
    """The custom emojis written in a message, as ``<:name:id>``."""
    if "<" not in text:
        return []
    return [
        Emoji(emoji_id, name, bool(animated))
        for animated, name, digits in _WRITTEN.findall(text)
        if (emoji_id := _id(digits)) is not None
    ]


def in_metadata(value: Any) -> tuple[list[Emoji], list[Sticker]]:
    """The custom emojis and stickers anywhere in a message's metadata:
    its stickers, reactions, buttons, poll, embeds and forwarded message."""
    emojis: list[Emoji] = []
    stickers: list[Sticker] = []

    def walk(node: Any) -> None:
        if isinstance(node, str):
            emojis.extend(in_text(node))
        elif isinstance(node, list):
            for item in node:
                walk(item)
        elif isinstance(node, dict):
            for key, item in node.items():
                if key == "emoji" and isinstance(item, dict) and (emoji_id := _id(item.get("id"))):
                    emojis.append(Emoji(emoji_id, _name(item.get("name")), item.get("animated") is True))
                elif key in ("stickers", "sticker_items") and isinstance(item, list):
                    for sticker in item:
                        if isinstance(sticker, dict) and (sticker_id := _id(sticker.get("id"))):
                            kind = sticker.get("format_type")
                            stickers.append(Sticker(sticker_id, _name(sticker.get("name")), kind if kind in (1, 2, 3, 4) else 1))
                else:
                    walk(item)

    walk(value)
    return emojis, stickers


class Expressions:
    """Which emojis and stickers are stored, held in memory so that only
    new ones are written, and those a server renamed."""

    def __init__(self, db: Any) -> None:
        self._db = db
        self._emojis: dict[int, tuple[str, int | None]] = {}
        self._stickers: dict[int, tuple[str, int | None]] = {}
        self.images_due = asyncio.Event()

    async def load(self) -> None:
        emojis, stickers = await self._db.load_expressions()
        self._emojis = {emoji_id: (name, guild_id) for emoji_id, name, guild_id in emojis}
        self._stickers = {sticker_id: (name, guild_id) for sticker_id, name, guild_id in stickers}
        print(f"Expressions: {len(self._emojis)} custom emojis, {len(self._stickers)} stickers.")

    async def save(self, emojis: Iterable[Emoji], stickers: Iterable[Sticker]) -> int:
        """Write the new and changed ones; returns how many. A message may
        carry an emoji's old name, so only a server's list renames one."""

        def changed(items: Iterable[Any], known: dict) -> dict:
            return {
                item.id: item for item in items
                if item.id not in known
                or (item.guild_id is not None and known[item.id] != (item.name, item.guild_id))
            }

        new_emojis, new_stickers = changed(emojis, self._emojis), changed(stickers, self._stickers)
        if not new_emojis and not new_stickers:
            return 0
        await self._db.save_expressions(list(new_emojis.values()), list(new_stickers.values()))
        for new, known in ((new_emojis, self._emojis), (new_stickers, self._stickers)):
            known.update((item.id, (item.name, item.guild_id)) for item in new.values())
        self.images_due.set()
        return len(new_emojis) + len(new_stickers)

    async def _try_save(self, emojis: Iterable[Emoji], stickers: Iterable[Sticker]) -> None:
        try:
            await self.save(emojis, stickers)
        except Exception as exc:
            # The message they came with is stored, and they are written
            # the next time someone uses them.
            print(f"Could not store emojis and stickers: {exc!r}")

    async def from_messages(self, rows: "Iterable[MessageRow]") -> None:
        emojis: list[Emoji] = []
        stickers: list[Sticker] = []
        for row in rows:
            emojis += in_text(row[4])
            if len(row) > 8 and row[8]:
                found = in_metadata(json.loads(row[8]))
                emojis += found[0]
                stickers += found[1]
        await self._try_save(emojis, stickers)

    async def from_text(self, content: str) -> None:
        await self._try_save(in_text(content), [])

    async def from_reactions(self, events: "Iterable[ReactionEvent]") -> None:
        await self._try_save(
            [
                Emoji(int(event.emoji), _name(event.name), event.animated)
                for event in events
                if not event.removed and event.emoji and event.emoji.isdecimal()
            ],
            [],
        )


def emoji_url(emoji: Emoji) -> str:
    # An animated image is already compressed; a still one is kept as it is.
    quality = "" if emoji.animated else "&quality=lossless"
    return f"{discord.Asset.BASE}/emojis/{emoji.id}.webp?animated=true{quality}"


def sticker_url(sticker: Sticker) -> str:
    if sticker.format == GIF:
        return f"https://media.discordapp.net/stickers/{sticker.id}.gif"
    return f"{discord.Asset.BASE}/stickers/{sticker.id}.{'json' if sticker.format == LOTTIE else 'png'}"


async def run_images(bot: "MarkovBot") -> None:
    """Store the images of known emojis and stickers, a few a second."""

    async def due(limit: int) -> list[tuple]:
        emojis, stickers = await bot.db.expressions_to_store(limit)
        return [("custom_emojis", Emoji(*row)) for row in emojis] + [("stickers", Sticker(*row)) for row in stickers]

    async def download(table: str, item: Emoji | Sticker) -> None:
        url = emoji_url(item) if isinstance(item, Emoji) else sticker_url(item)
        try:
            image = await bot.http.get_from_cdn(url)
        except discord.HTTPException as exc:
            if exc.status not in GONE:
                raise
            image = None
        if image is not None and len(image) > MAX_IMAGE_BYTES:
            image = None
        await bot.db.save_expression_image(table, item.id, image)

    await store_images("Emojis and stickers", bot.expressions.images_due, due, download)
