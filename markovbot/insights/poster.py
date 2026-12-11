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
import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Union

import discord
from PIL import Image, ImageDraw

from .. import i18n
from ..util import try_message
from .card import SCALE as SCALE_PX
from .card import Canvas, _avatar, _eyebrow, clean
from .theme import ACCENT, ACCENT_DIM, ACCENT_SOFT, FAINT, HAIRLINE, INK, INK_2, MUTED, PANEL, SURFACE, TRACK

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
    # The account's username, shown next to the name so people can be
    # told apart (and found) when the name is unreadable or shared.
    handle: str = ""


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
    # The meter's colour, to tie the row to its line in a Race chart.
    color: str | None = None


@dataclass
class Ranking:
    title: str
    rows: list[Row]
    numbered: bool = True
    start: int = 1  # the first row's number, for a ranking split over columns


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
class Series:
    """One person's line in a Race: values at evenly spaced times."""

    person: Person
    values: list[float]
    color: str


@dataclass
class Race:
    """Running totals over time, one line per person, each labelled at
    its end with the person's avatar and name."""

    title: str
    subtitle: str
    series: list[Series]
    # (position 0..1 along the time axis, label)
    ticks: list[tuple[float, str]]
    lang: str = "en"
    height: float = 440


@dataclass
class Note:
    text: str


@dataclass
class Columns:
    columns: list[list["Block"]]


Block = Union[Ranking, Pairs, Quotes, Figures, Facts, Words, Chart, Race, Note, Columns]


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
        handle = p.person.handle if p.person is not None else ""
        title = clean(p.title, "serif") or (f"@{handle}" if handle else "…")
        size, lines = c.fit_lines(title, head_w, "serif", range(84, 39, -4), max_lines=2)
        family = "serif"
    for line in lines:
        c.text((x - size * 0.03, y), line, family, size, INK)
        y += size * 0.92
    # Room for the last line's descenders.
    y += size * 0.24
    subtitle = p.subtitle
    if p.person is not None and p.person.handle and f"@{p.person.handle}" != title:
        subtitle = "  ·  ".join(part for part in (subtitle, f"@{p.person.handle}") if part)
    if subtitle:
        for line in c.wrap(subtitle, head_w, "serif-italic", 28, max_lines=2):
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
    if isinstance(block, Race):
        return _race(c, block, x, y, w)
    if isinstance(block, Note):
        for line in c.wrap(block.text, w, "sans", 13, max_lines=3):
            c.text((x, y), line, "sans", 13, MUTED)
            y += 19
        return y
    if isinstance(block, Columns):
        return _columns(c, block, x, y, w)
    raise TypeError(f"unknown block {block!r}")


def name_line(
    c: Canvas, name: str, handle: str, x: float, y: float, room: float, size: float, fill: str = INK
) -> float:
    """A person's name in bold with their @handle after it in a lighter
    tone, on the baseline ``y`` within ``room``; returns the width used.
    The handle stands in for a name with nothing drawable left, and is
    left out when it repeats the name or there is no room for it."""
    shown = clean(name)
    tag = f"@{handle}" if handle else ""
    if not shown:
        shown, tag = tag or "…", ""
    elif tag and handle.casefold() in (shown.casefold(), shown.casefold().replace(" ", "")):
        tag = ""
    small = size * 0.78
    gap = size * 0.4
    tag_w = c.measure(tag, "sans", small) if tag else 0
    name_w = c.measure(shown, "sans", size, weight=600)
    if tag and name_w + gap + tag_w > room:
        # Shorten the name before dropping the handle, down to half the room.
        if room - gap - tag_w < min(name_w, room * 0.5):
            tag = ""
    if not tag:
        return c.text((x, y), c.fit(shown, room, "sans", size, weight=600), "sans", size, fill, weight=600, anchor="ls")
    fitted = c.fit(shown, room - gap - tag_w, "sans", size, weight=600)
    used = c.text((x, y), fitted, "sans", size, fill, weight=600, anchor="ls") + gap
    return used + c.text((x + used, y), tag, "sans", small, MUTED, anchor="ls")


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
        first = i == 0 and block.start == 1
        if block.numbered:
            number = block.start + i
            c.text((x, y + 34), str(number), "serif", 40, ACCENT_SOFT if first else MUTED, anchor="ls")
            nx += 44 if block.start + len(block.rows) - 1 < 10 else 58
        if with_people:
            _person(c, row.person, nx, y + 4, 44)
            nx += 58
        value_w = c.measure(row.value, "serif", 36) if row.value else 0
        c.text((x + w, y + 34), row.value, "serif", 36, row.value_color, anchor="rs")
        name_w = x + w - nx - value_w - 24
        handle = row.person.handle if row.person is not None else ""
        name_line(c, row.name, handle, nx, y + 22, name_w, 20)
        bottom = y + (34 if row.value else 22)
        if row.note:
            c.text((nx, y + 44), c.fit(row.note, name_w, "sans", 14), "sans", 14, MUTED, anchor="ls")
            bottom = y + 44
        if row.share is not None:
            track = x + w - nx
            c.rect((nx, bottom + 12, nx + track, bottom + 17), TRACK, radius=2.5)
            c.bar(nx, bottom + 12, track * min(max(row.share, 0.0), 1.0), 5, row.color or (ACCENT if first else ACCENT_DIM))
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
            cx += name_line(c, person.name, person.handle, cx, y + 30, room, 20)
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
                mx += name_line(c, quote.who.name, quote.who.handle, mx, y + 16, 360, 14, INK_2)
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


def _nice_step(top: float, ticks: int = 4) -> float:
    raw = max(top, 1) / ticks
    magnitude = 10 ** math.floor(math.log10(raw))
    for factor in (1, 2, 2.5, 5, 10):
        if raw <= factor * magnitude:
            return factor * magnitude
    return 10 * magnitude


def _compact(lang: str, value: float) -> str:
    if value >= 10_000:
        return i18n.num(lang, round(value / 1000)) + ("B" if lang == "tr" else "K")
    return i18n.num(lang, value)


RACE_LABELS = 250  # width of the label column right of the plot
RACE_SUPERSAMPLE = 3  # lines are drawn this much larger, then scaled down


def _race(c: Canvas, block: Race, x: float, y: float, w: float) -> float:
    y = _title(c, block.title, x, y)
    if block.subtitle:
        c.text((x, y - 4), c.fit(block.subtitle, w, "sans", 13), "sans", 13, MUTED)
        y += 26
    series = [s for s in block.series if s.values]
    if not series:
        return y
    left, right = x + 52, x + w - RACE_LABELS
    top, bottom = y + 12, y + 12 + block.height
    peak = max(max(s.values) for s in series)
    step = _nice_step(peak)
    ymax = step * math.ceil(max(peak, 1) / step)
    if ymax - peak < step * 0.15:
        ymax += step  # headroom so the leader's line clears the top gridline

    def px(i: int, n: int) -> float:
        return left + (right - left) * (i / max(n - 1, 1))

    def py(value: float) -> float:
        return bottom - (bottom - top) * (value / ymax)

    value = 0.0
    while value <= ymax + 1e-9:
        gy = py(value)
        c.hairline(left, right, gy, HAIRLINE if value == 0 else TRACK)
        c.text((left - 12, gy), _compact(block.lang, value), "sans", 12, MUTED, anchor="rm")
        value += step
    for position, label in block.ticks:
        tx = left + (right - left) * position
        c.rect((tx, bottom, tx + 1, bottom + 5), HAIRLINE)
        c.text((tx, bottom + 12), label, "sans", 12, MUTED, anchor="ma")

    # Lines on a supersampled layer for smooth, anti-aliased strokes.
    ss = SCALE_PX * RACE_SUPERSAMPLE
    pad = 8
    width_px, height_px = round((right - left + 2 * pad) * ss), round((bottom - top + 2 * pad) * ss)
    layer = Image.new("RGBA", (width_px, height_px), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)

    def lx(value: float) -> float:
        return (value - left + pad) * ss

    def ly(value: float) -> float:
        return (value - top + pad) * ss

    if c.image.height <= 2:
        # The measuring pass only needs the height.
        return bottom + 32
    lead = series[0]
    n = len(lead.values)
    area = [(lx(px(i, n)), ly(py(v))) for i, v in enumerate(lead.values)]
    fill = Image.new("RGBA", layer.size, (0, 0, 0, 0))
    ImageDraw.Draw(fill).polygon(area + [(lx(right), ly(bottom)), (lx(left), ly(bottom))], fill=_rgba(lead.color, 34))
    layer = Image.alpha_composite(layer, fill)
    draw = ImageDraw.Draw(layer)
    for k, line in reversed(list(enumerate(series))):
        n = len(line.values)
        points = [(lx(px(i, n)), ly(py(v))) for i, v in enumerate(line.values)]
        draw.line(points, fill=_rgba(line.color, 255), width=round((3.2 if k == 0 else 2.2) * ss), joint="curve")
    layer = layer.resize((round(width_px / RACE_SUPERSAMPLE), round(height_px / RACE_SUPERSAMPLE)), Image.LANCZOS)
    c.image.paste(layer, (c.s(left - pad), c.s(top - pad)), layer)

    # End labels, spread apart so they never overlap, nearest their line.
    gap, avatar = 32, 24
    wanted = sorted(((py(s.values[-1]), k) for k, s in enumerate(series)), key=lambda item: item[0])
    placed = [want for want, _ in wanted]
    for i in range(1, len(placed)):
        placed[i] = max(placed[i], placed[i - 1] + gap)
    limit = bottom + 10
    if placed and placed[-1] > limit:
        placed[-1] = limit
        for i in range(len(placed) - 2, -1, -1):
            placed[i] = min(placed[i], placed[i + 1] - gap)
    label_x = right + 30
    for (want, k), at in zip(wanted, placed):
        line = series[k]
        end_x = right
        c.line([(end_x + 6, want), (label_x - 10, at)], line.color, 1)
        c.dot(end_x, want, 4.5 if k == 0 else 3.5, line.color, ring=SURFACE, ring_width=2)
        _person(c, line.person, label_x, at - avatar / 2, avatar)
        name_line(c, line.person.name, line.person.handle, label_x + avatar + 8, at + 5,
                  x + w - label_x - avatar - 8, 14, INK if k == 0 else INK_2)
    return bottom + 32


def _rgba(color: str, alpha: int) -> tuple[int, int, int, int]:
    return int(color[1:3], 16), int(color[3:5], 16), int(color[5:7], 16), alpha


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
    from .. import people as lookups

    return await lookups.avatar(await lookups.lookup(bot, guild, user_id))


async def people(
    bot: "MarkovBot", guild: Any, user_ids, lang: str = "en", *, avatars: bool = True
) -> dict[int, Person]:
    """Display names, usernames (and avatars) for the users a poster
    shows, looked up together."""
    from .. import people as lookups
    from ..games import T as GAMES

    ids = list(dict.fromkeys(int(u) for u in user_ids))
    found = await lookups.lookup_many(bot, guild, ids)
    images = await asyncio.gather(
        *(lookups.avatar(found[u]) if avatars else asyncio.sleep(0) for u in ids)
    )
    result: dict[int, Person] = {}
    for user_id, image in zip(ids, images):
        who = found[user_id]
        if who is None:
            result[user_id] = Person(GAMES(lang, "unknown_user", id=user_id))
        else:
            result[user_id] = Person(who.display_name, image or None, handle_of(who))
    return result


async def member_person(member: Any) -> Person:
    try:
        avatar = await member.display_avatar.with_size(256).read()
    except Exception:
        avatar = None
    return Person(member.display_name, avatar, handle_of(member))


def readable(name: str, handle: str) -> str:
    """``name``, or ``@handle`` when no character of the name can be
    drawn on a card."""
    return name if clean(name) or not handle else f"@{handle}"


def handle_of(user: Any) -> str:
    """A member's or user's username, with the old #discriminator where
    the account still has one."""
    name = str(getattr(user, "name", "") or "")
    tag = str(getattr(user, "discriminator", "") or "")
    # "0" is a migrated account; "0000" is Discord's deleted-user placeholder.
    return f"{name}#{tag}" if name and tag not in ("", "0", "0000") else name


async def readable_names(bot: Any, guild: Any, user_ids, lang: str = "en") -> dict[int, str]:
    """Display names, or @usernames for names a card cannot draw, looked
    up together."""
    found = await people(bot, guild, user_ids, lang, avatars=False)
    return {u: readable(p.name, p.handle) for u, p in found.items()}


async def identity(bot: Any, guild: Any, user_id: int, lang: str = "en") -> tuple[str, str]:
    """A user's display name (their server nickname where they have one)
    and username."""
    from .. import people as lookups
    from ..games import T as GAMES

    found = await lookups.lookup(bot, guild, user_id)
    if found is None:
        return GAMES(lang, "unknown_user", id=user_id), ""
    return found.display_name, handle_of(found)


async def send(ctx: Any, poster: Poster, what: str, *, followup: bool = False, ephemeral: bool = False) -> None:
    """Replies with the rendered poster in place of an embed."""
    png = await asyncio.to_thread(render, poster)
    file = discord.File(io.BytesIO(png), filename=f"{poster.command}.png")
    if followup:
        await try_message(ctx.followup.send(file=file, ephemeral=ephemeral), what)
    else:
        await try_message(ctx.edit(content=None, embed=None, file=file), what)
