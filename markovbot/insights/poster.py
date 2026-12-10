"""Typographic answer cards in the /stats card's style: a serif display
face for titles, quotes and figures, a grotesque for labels, on
Discord's dark surface. Every answer command (/wrapped, /trend,
/whosaidit, /search, …) describes its result as a ``Poster`` made of a
few blocks (rankings, quotes, figures, facts, words, a chart) and sends
the rendered PNG instead of an embed, in Discord and through the HTTP
API alike, so both show the same image."""

from __future__ import annotations

import asyncio
import io
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Union

import discord
from PIL import Image

from .. import i18n
from ..util import try_message
from .card import Canvas, _avatar, _eyebrow, clean
from .theme import ACCENT, ACCENT_DIM, ACCENT_SOFT, FAINT, HAIRLINE, INK, INK_2, MUTED, PANEL, TRACK

if TYPE_CHECKING:
    from ..bot import MarkovBot

WIDTH = 1200
MARGIN = 64
CONTENT = WIDTH - 2 * MARGIN
GAP = 44  # between blocks
GUTTER = 48  # between columns
# Charts are drawn 1000 px wide; at this scale they fill the content width
# at the card's pixel density.
CHART_SCALE = CONTENT * 2 / 1000


# ---------------------------------------------------------------- model


@dataclass
class Person:
    name: str
    avatar: bytes | None = None


@dataclass
class Row:
    """One ranked entry: a name, its value on the right, a meter for
    ``share`` (0..1) and a line of detail beneath."""

    name: str
    value: str = ""
    share: float | None = None
    note: str = ""
    person: Person | None = None
    value_color: str = INK
    quote: str = ""


@dataclass
class Ranking:
    title: str
    rows: list[Row]
    numbered: bool = True


@dataclass
class Pair:
    a: Person
    b: Person
    value: str
    share: float | None = None
    note: str = ""


@dataclass
class Pairs:
    title: str
    pairs: list[Pair]


@dataclass
class Quote:
    text: str
    who: Person | None = None
    meta: str = ""
    value: str = ""


@dataclass
class Quotes:
    title: str
    quotes: list[Quote]
    size: float = 26


@dataclass
class Figures:
    """Big serif numbers with a label under each."""

    items: list[tuple[str, str]]
    title: str = ""


@dataclass
class Facts:
    """Label · value lines."""

    title: str
    items: list[tuple[str, str]]


@dataclass
class Words:
    title: str
    words: list[str]


@dataclass
class Chart:
    png: bytes


@dataclass
class Note:
    text: str


@dataclass
class Columns:
    columns: list[list["Block"]]


Block = Union[Ranking, Pairs, Quotes, Figures, Facts, Words, Chart, Note, Columns]


@dataclass
class Poster:
    command: str
    kicker: str
    title: str
    subtitle: str = ""
    # "serif" for names and headings, "quote" for a phrase someone typed.
    title_style: str = "serif"
    person: Person | None = None
    blocks: list[Block] = field(default_factory=list)
    footer: str = ""
    lang: str = "en"


# --------------------------------------------------------------- render


def render(poster: Poster) -> bytes:
    """The poster as PNG bytes. Laid out twice: once on a 1 px canvas to
    measure (drawing outside an image is clipped), then at its height."""
    height = _draw(Canvas(1, poster.lang, WIDTH), poster)
    canvas = Canvas(int(height) + 2, poster.lang, WIDTH)
    _draw(canvas, poster)
    return canvas.png(height)


def _draw(c: Canvas, p: Poster) -> float:
    x, w = MARGIN, CONTENT
    y = 50.0
    if p.person is not None:
        _avatar(c, p.person.avatar, p.person.name, x + w - 72, 34, 72)
    head_w = w - (100 if p.person is not None else 0)
    _eyebrow(c, x, y, c.fit(p.kicker, head_w, "sans", 12, weight=600), ACCENT_SOFT, size=12)
    y += 26
    if p.title_style == "quote":
        title = f"“{clean(p.title, 'serif-italic')}”"
        size, lines = c.fit_lines(title, head_w, "serif-italic", range(72, 35, -4), max_lines=3)
        family = "serif-italic"
    else:
        title = clean(p.title, "serif") or "…"
        size, lines = c.fit_lines(title, head_w, "serif", range(84, 39, -4), max_lines=2)
        family = "serif"
    for line in lines:
        c.text((x - size * 0.03, y), line, family, size, INK)
        y += size * 0.92
    # Room for the last line's descenders.
    y += size * 0.24
    if p.subtitle:
        for line in c.wrap(p.subtitle, head_w, "serif-italic", 28, max_lines=2):
            c.text((x, y), line, "serif-italic", 28, ACCENT_SOFT)
            y += 34
    y += 26
    c.hairline(x, x + w, y)
    y += 36
    for block in p.blocks:
        y = _block(c, block, x, y, w) + GAP
    y -= GAP - 28
    c.hairline(x, x + w, y)
    when = i18n.fmt_date(p.lang, datetime.now(timezone.utc))
    footer = "  ·  ".join(part for part in (f"/{p.command}", p.footer, when) if part)
    c.text((x, y + 16), c.fit(footer, w, "sans", 11.5), "sans", 11.5, FAINT)
    return y + 46


def _block(c: Canvas, block: Block, x: float, y: float, w: float) -> float:
    if isinstance(block, Ranking):
        return _ranking(c, block, x, y, w)
    if isinstance(block, Pairs):
        return _pairs(c, block, x, y, w)
    if isinstance(block, Quotes):
        return _quotes(c, block, x, y, w)
    if isinstance(block, Figures):
        return _figures(c, block, x, y, w)
    if isinstance(block, Facts):
        return _facts(c, block, x, y, w)
    if isinstance(block, Words):
        return _words(c, block, x, y, w)
    if isinstance(block, Chart):
        return _chart(c, block, x, y, w)
    if isinstance(block, Note):
        for line in c.wrap(block.text, w, "sans", 13, max_lines=3):
            c.text((x, y), line, "sans", 13, MUTED)
            y += 19
        return y
    if isinstance(block, Columns):
        return _columns(c, block, x, y, w)
    raise TypeError(f"unknown block {block!r}")


def _title(c: Canvas, text: str, x: float, y: float) -> float:
    if not text:
        return y
    _eyebrow(c, x, y, text)
    return y + 30


def _person(c: Canvas, person: Person | None, x: float, y: float, size: float) -> None:
    """A round avatar, or the name's initial on a chip."""
    if person is None:
        return
    if person.avatar:
        try:
            c.paste_circle(Image.open(io.BytesIO(person.avatar)), x, y, size)
            return
        except Exception:
            pass
    c.dot(x + size / 2, y + size / 2, size / 2, PANEL)
    initial = (clean(person.name, "serif") or "?")[0].upper()
    c.text((x + size / 2, y + size / 2 + size * 0.04), initial, "serif", size * 0.56, INK_2, anchor="mm")


def _ranking(c: Canvas, block: Ranking, x: float, y: float, w: float) -> float:
    y = _title(c, block.title, x, y)
    with_people = any(row.person is not None for row in block.rows)
    for i, row in enumerate(block.rows):
        nx = x
        if block.numbered:
            c.text((x, y + 34), str(i + 1), "serif", 40, ACCENT_SOFT if i == 0 else MUTED, anchor="ls")
            nx += 44
        if with_people:
            _person(c, row.person, nx, y + 4, 44)
            nx += 58
        value_w = c.measure(row.value, "serif", 36) if row.value else 0
        c.text((x + w, y + 34), row.value, "serif", 36, row.value_color, anchor="rs")
        name_w = x + w - nx - value_w - 24
        c.text((nx, y + 22), c.fit(row.name, name_w, "sans", 20, weight=600), "sans", 20, INK, weight=600, anchor="ls")
        bottom = y + (34 if row.value else 22)
        if row.note:
            c.text((nx, y + 44), c.fit(row.note, name_w, "sans", 14), "sans", 14, MUTED, anchor="ls")
            bottom = y + 44
        if row.share is not None:
            track = x + w - nx
            c.rect((nx, bottom + 12, nx + track, bottom + 17), TRACK, radius=2.5)
            c.bar(nx, bottom + 12, track * min(max(row.share, 0.0), 1.0), 5, ACCENT if i == 0 else ACCENT_DIM)
            bottom += 17
        if row.quote:
            bottom += 10
            for line in c.wrap(row.quote, x + w - nx, "serif-italic", 20, max_lines=2):
                c.text((nx, bottom + 18), line, "serif-italic", 20, INK_2, anchor="ls")
                bottom += 26
        y = max(bottom, y + 48) + 22
    return y - 22


def _pairs(c: Canvas, block: Pairs, x: float, y: float, w: float) -> float:
    y = _title(c, block.title, x, y)
    for i, pair in enumerate(block.pairs):
        value_w = c.measure(pair.value, "serif", 36)
        c.text((x + w, y + 34), pair.value, "serif", 36, INK, anchor="rs")
        room = (w - value_w - 24 - 2 * 52 - 44) / 2
        cx = x
        for k, person in enumerate((pair.a, pair.b)):
            _person(c, person, cx, y + 4, 40)
            cx += 52
            cx += c.text((cx, y + 30), c.fit(person.name, room, "sans", 20, weight=600), "sans", 20, INK, weight=600, anchor="ls")
            if k == 0:
                c.text((cx + 22, y + 30), "↔", "sans", 20, MUTED, anchor="ms")
                cx += 44
        bottom = y + 48
        if pair.note:
            c.text((x, bottom + 14), c.fit(pair.note, w, "sans", 14), "sans", 14, MUTED, anchor="ls")
            bottom += 20
        if pair.share is not None:
            c.rect((x, bottom + 8, x + w, bottom + 13), TRACK, radius=2.5)
            c.bar(x, bottom + 8, w * min(max(pair.share, 0.0), 1.0), 5, ACCENT if i == 0 else ACCENT_DIM)
            bottom += 13
        y = bottom + 26
    return y - 26


def _quotes(c: Canvas, block: Quotes, x: float, y: float, w: float) -> float:
    y = _title(c, block.title, x, y)
    size = block.size
    lead = size * 1.25
    for quote in block.quotes:
        top = y
        tx = x + 22
        value_w = c.measure(quote.value, "mono", 14) + 20 if quote.value else 0
        if quote.value:
            c.text((x + w, y + size * 0.8), quote.value, "mono", 14, ACCENT_SOFT, anchor="rs")
        lines = c.wrap(quote.text, w - 22 - value_w, "serif-italic", size, max_lines=4)
        for line in lines:
            c.text((tx, y), line, "serif-italic", size, INK)
            y += lead
        y += 6
        if quote.who is not None or quote.meta:
            mx = tx
            if quote.who is not None:
                _person(c, quote.who, mx, y, 22)
                mx += 30
                mx += c.text((mx, y + 16), c.fit(quote.who.name, 300, "sans", 14, weight=600), "sans", 14, INK_2, weight=600, anchor="ls")
            if quote.meta:
                # clean() trims leading spaces, so the gap is a move, not text.
                meta = f"· {quote.meta}" if quote.who is not None else quote.meta
                mx += 8 if quote.who is not None else 0
                c.text((mx, y + 16), c.fit(meta, x + w - mx, "sans", 14), "sans", 14, MUTED, anchor="ls")
            y += 26
        c.rect((x, top + 4, x + 3, y - 6), ACCENT_DIM, radius=1.5)
        y += 22
    return y - 22


def _figures(c: Canvas, block: Figures, x: float, y: float, w: float) -> float:
    y = _title(c, block.title, x, y)
    per_row = min(len(block.items), 4) or 1
    col = (w - (per_row - 1) * 32) / per_row
    for start in range(0, len(block.items), per_row):
        row = block.items[start : start + per_row]
        size = 72
        while size > 34 and any(c.measure(v, "serif", size) > col for v, _ in row):
            size -= 4
        for i, (value, label) in enumerate(row):
            fx = x + i * (col + 32)
            c.text((fx - size * 0.03, y + size * 0.78), value, "serif", size, INK, anchor="ls")
            _eyebrow(c, fx, y + size * 0.78 + 14, c.fit(label, col, "sans", 11.5, weight=600), MUTED)
        y += size * 0.78 + 46
    return y - 14


def _facts(c: Canvas, block: Facts, x: float, y: float, w: float) -> float:
    y = _title(c, block.title, x, y)
    label_w = min(220, w * 0.36)
    for label, value in block.items:
        _eyebrow(c, x, y + 4, c.fit(label, label_w - 12, "sans", 11.5, weight=600))
        lines = c.wrap(value, w - label_w, "sans", 18, max_lines=2)
        for line in lines:
            c.text((x + label_w, y), line, "sans", 18, INK, weight=500)
            y += 26
        y += 10
    return y - 10


def _words(c: Canvas, block: Words, x: float, y: float, w: float) -> float:
    y = _title(c, block.title, x, y)
    words = [clean(word, "serif") for word in block.words]
    words = [word for word in words if word]
    if not words:
        return y
    cx, line_y = x, y + 40
    for i, word in enumerate(words):
        size = max(48 - i * 3, 28)
        ww = c.measure(word, "serif", size)
        if cx > x and cx + ww > x + w:
            if line_y > y + 40 + 52 * 2:
                break
            cx, line_y = x, line_y + 52
        c.text((cx, line_y), word, "serif", size, ACCENT_SOFT if i == 0 else INK if i < 5 else INK_2, anchor="ls")
        cx += ww + 22
    return line_y + 12


def _chart(c: Canvas, block: Chart, x: float, y: float, w: float) -> float:
    try:
        image = Image.open(io.BytesIO(block.png)).convert("RGB")
    except Exception:
        return y - GAP
    px = c.s(w)
    if image.width != px:
        image = image.resize((px, round(image.height * px / image.width)), Image.LANCZOS)
    c.image.paste(image, (c.s(x), c.s(y)))
    return y + image.height / 2


def _columns(c: Canvas, block: Columns, x: float, y: float, w: float) -> float:
    columns = [col for col in block.columns if col]
    if not columns:
        return y - GAP
    n = len(columns)
    col_w = (w - (n - 1) * GUTTER) / n
    bottoms = []
    for i, blocks in enumerate(columns):
        cx = x + i * (col_w + GUTTER)
        cy = y
        for inner in blocks:
            cy = _block(c, inner, cx, cy, col_w) + GAP
        bottoms.append(cy - GAP)
    bottom = max(bottoms)
    for i in range(1, n):
        dx = x + i * (col_w + GUTTER) - GUTTER / 2
        c.rect((dx, y, dx + 1, bottom), HAIRLINE)
    return bottom


# ------------------------------------------------------------- content


_USER = re.compile(r"<@!?(\d{15,21})>")
_CHANNEL = re.compile(r"<#(\d{15,21})>")
_ROLE = re.compile(r"<@&\d{15,21}>")
_TIME = re.compile(r"<t:(-?\d{1,13})(?::[tTdDfFR])?>")
_EMOJI = re.compile(r"<a?:(\w{2,32}):\d{15,21}>")
_MARKS = re.compile(r"(\*\*|__|~~|\|\||`+)")


def plain(text: str, guild: Any = None, lang: str = "en") -> str:
    """A message as it reads on screen: mentions as names, timestamps as
    dates, markdown marks dropped, on one line."""

    def user(match: re.Match) -> str:
        member = guild.get_member(int(match.group(1))) if guild is not None else None
        return f"@{member.display_name}" if member is not None else "@user"

    def channel(match: re.Match) -> str:
        found = guild.get_channel(int(match.group(1))) if guild is not None else None
        return f"#{found.name}" if found is not None else "#channel"

    def when(match: re.Match) -> str:
        try:
            return i18n.fmt_date(lang, datetime.fromtimestamp(int(match.group(1)), timezone.utc))
        except (OverflowError, OSError, ValueError):
            return ""

    text = _USER.sub(user, text)
    text = _CHANNEL.sub(channel, text)
    text = _ROLE.sub("@role", text)
    text = _TIME.sub(when, text)
    text = _EMOJI.sub(r":\1:", text)
    text = _MARKS.sub("", text)
    return " ".join(text.split())


def channel_name(guild: Any, channel_id: int) -> str:
    found = guild.get_channel(channel_id) if guild is not None else None
    return f"#{found.name}" if found is not None else "#channel"


async def _avatar_bytes(bot: Any, guild: Any, user_id: int) -> bytes | None:
    """The server avatar for members; otherwise the account's global
    avatar, which Discord serves without a shared server (users who left,
    and every user of a server the bot is not in, such as API servers)."""
    owner = guild.get_member(user_id)
    if owner is None:
        try:
            owner = await guild.fetch_member(user_id)
        except Exception:
            owner = None
    if owner is None:
        owner = bot.get_user(user_id)
    if owner is None:
        try:
            owner = await bot.fetch_user(user_id)
        except Exception:
            return None
    try:
        return await owner.display_avatar.with_size(128).read()
    except Exception:
        return None


async def people(
    bot: "MarkovBot", guild: Any, user_ids, lang: str = "en", *, avatars: bool = True
) -> dict[int, Person]:
    """Display names (and avatars) for the users a poster shows."""
    from ..games import display_name

    ids = list(dict.fromkeys(int(u) for u in user_ids))

    async def one(user_id: int) -> Person:
        name, avatar = await asyncio.gather(
            display_name(bot, guild, user_id, lang),
            _avatar_bytes(bot, guild, user_id) if avatars else asyncio.sleep(0),
        )
        return Person(name, avatar or None)

    found = await asyncio.gather(*(one(u) for u in ids))
    return dict(zip(ids, found))


async def member_person(member: Any) -> Person:
    try:
        avatar = await member.display_avatar.with_size(256).read()
    except Exception:
        avatar = None
    return Person(member.display_name, avatar)


async def send(ctx: Any, poster: Poster, what: str, *, followup: bool = False, ephemeral: bool = False) -> None:
    """Replies with the rendered poster in place of an embed."""
    png = await asyncio.to_thread(render, poster)
    file = discord.File(io.BytesIO(png), filename=f"{poster.command}.png")
    if followup:
        await try_message(ctx.followup.send(file=file, ephemeral=ephemeral), what)
    else:
        await try_message(ctx.edit(content=None, embed=None, file=file), what)
