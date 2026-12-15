"""Renders a /stats profile as a poster-style PNG for Discord: large
type in an asymmetric layout (a serif display face for the name and the
figures, a grotesque for the small labels) on Discord's dark surface,
showing only the few facts that read at a glance."""

from __future__ import annotations

import io
import re
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .. import i18n
from . import glyphs
from ..i18n import Strings
from .profile import Profile

T = Strings({
    "since": ("since {date}", "{date} itibarıyla"),
    "unknown": ("Unknown", "Bilinmeyen"),
    "messages": ("messages", "mesaj"),
    "rank": ("#{rank} of {members}", "{members} kişi arasında {rank}."),
    "share": ("{share} of the server", "sunucu payı {share}"),
    "peak_hour": ("peak hour", "en yoğun saat"),
    "median_reply": ("median reply", "ortanca yanıt"),
    "day_streak": ("day streak", "günlük seri"),
    "top_emojis": ("Top emojis", "En çok kullandığı emojiler"),
    "emoji_times": ("{count} times", "{count} kez"),
    "emoji_messages": ("{count} in messages", "mesajlarda {count}"),
    "emoji_reactions": ("{count} as reactions", "tepki olarak {count}"),
    "footer": ("/stats  ·  {when}  ·  times in {tz}", "/stats  ·  {when}  ·  saatler {tz}"),
    "voice": ("Voice", "Üslup"),
    "what_they_say": ("What they say", "Ne diyor"),
    "signature_words": ("Signature words", "İmza kelimeler"),
    "signature_phrases": ("Signature phrases", "İmza ifadeler"),
    "says_most": ("Says it the most", "En çok söyledikleri"),
    "lately": ("Lately into", "Son zamanlarda"),
    "languages": ("Languages", "Diller"),
    "mind": ("Mind", "Zihin"),
    "what_they_talk_about": ("What they talk about", "Nelerden bahsediyor"),
    "steady": ("steady", "sabit"),
    "topics_note": (
        "Topics from clustered message embeddings; trend = their latest third vs the rest.",
        "Konular, mesaj gömmelerinin kümelenmesiyle bulundu; eğilim = son üçte bir ile öncesi.",
    ),
    "quote_note": ("Most characteristic message · {date}", "En karakteristik mesajı · {date}"),
    "twin": ("Style twin", "Üslup ikizi"),
    "twin_note": ("closest voice on the server · {share} aligned", "sunucudaki en yakın üslup · {share} uyumlu"),
    "distinct": ("Distinctiveness", "Farklılık"),
    "distinct_note": (
        "distance of their average message from the server's",
        "ortalama mesajının sunucu ortalamasına uzaklığı",
    ),
    "range": ("Topic range", "Konu yelpazesi"),
    "range_note": ("how widely their messages spread across subjects", "mesajlarının konulara ne kadar yayıldığı"),
    "percentile": ("{n} percentile", "{n} yüzdelik"),
    "user": ("user …{tail}", "kullanıcı …{tail}"),
})

# The archetype: "<chronotype> <trait>" -> "The Daytime Interrogator".
CHRONOTYPES = {
    "round": ("Round-the-Clock", "Saat Tanımaz"),
    "night": ("Night-Owl", "Gece Kuşu"),
    "early": ("Early-Bird", "Sabahçı"),
    "day": ("Daytime", "Gündüzcü"),
    "evening": ("Evening", "Akşamcı"),
}
ARCHETYPES = {
    "starter": ("Instigator", "Muhabbet Başlatıcı"),
    "closer": ("Last Word", "Son Sözcü"),
    "speed": ("Quick Draw", "Hızlı Tetik"),
    "length": ("Essayist", "Deneme Yazarı"),
    "richness": ("Wordsmith", "Söz Ustası"),
    "questions": ("Interrogator", "Sorgucu"),
    "laugh": ("Laugh Track", "Kahkaha Makinesi"),
    "caps": ("Loudspeaker", "Megafon"),
    "links": ("Curator", "Küratör"),
    "emoji": ("Emoji Poet", "Emoji Şairi"),
    "mentions": ("Summoner", "Çağırıcı"),
    "spice": ("Sailor Mouth", "Ağzı Bozuk"),
    "media": ("Visual Thinker", "Görsel Düşünür"),
    "exclaim": ("Hype Machine", "Gaz Makinesi"),
    "night": ("Insomniac", "Uykusuz"),
    "regular": ("Regular", "Müdavim"),
}
LANGUAGE_NAMES = {
    "en": ("English", "İngilizce"), "tr": ("Turkish", "Türkçe"), "de": ("German", "Almanca"),
    "fr": ("French", "Fransızca"), "es": ("Spanish", "İspanyolca"), "it": ("Italian", "İtalyanca"),
    "nl": ("Dutch", "Felemenkçe"), "pt": ("Portuguese", "Portekizce"), "ru": ("Russian", "Rusça"),
    "pl": ("Polish", "Lehçe"), "sv": ("Swedish", "İsveççe"),
}


def _pick(lang: str, pair: tuple[str, str]) -> str:
    return pair[1] if lang == "tr" else pair[0]


def archetype_title(lang: str, archetype: tuple[str, str]) -> str:
    chrono, noun = archetype
    words = f"{_pick(lang, CHRONOTYPES[chrono])} {_pick(lang, ARCHETYPES[noun])}"
    return words if lang == "tr" else f"The {words}"


def language_name(lang: str, code: str) -> str:
    return _pick(lang, LANGUAGE_NAMES.get(code, (code, code)))


def upper(lang: str, text: str) -> str:
    """Uppercase with Turkish dotted/dotless i."""
    if lang == "tr":
        text = text.replace("i", "İ").replace("ı", "I")
    return text.upper()

FONTS = Path(__file__).resolve().parent.parent / "assets" / "fonts"
SCALE = 2  # render at 2x for crisp text on high-density screens
WIDTH = 1200
MARGIN = 64
GUTTER = 48

from .theme import (  # noqa: E402
    ACCENT,
    ACCENT_DIM,
    ACCENT_MID,
    ACCENT_SOFT,
    FAINT,
    FALL,
    HAIRLINE,
    HEAT,
    INK,
    INK_2,
    MUTED,
    PANEL,
    RISE,
    SURFACE,
    TRACK,
)



# ---------------------------------------------------------------- fonts


@lru_cache(maxsize=64)
def _font(family: str, size: float, weight: int = 400) -> ImageFont.FreeTypeFont:
    px = round(size * SCALE)
    if family == "serif":
        return ImageFont.truetype(str(FONTS / "InstrumentSerif-Regular.ttf"), px)
    if family == "serif-italic":
        return ImageFont.truetype(str(FONTS / "InstrumentSerif-Italic.ttf"), px)
    if family == "mono":
        font = ImageFont.truetype(str(FONTS / "JetBrainsMono.ttf"), px)
        font.set_variation_by_axes([weight])
        return font
    font = ImageFont.truetype(str(FONTS / "Inter.ttf"), px)
    font.set_variation_by_axes([min(max(size, 14), 32), weight])
    return font


def clean(text: str, family: str = "sans") -> str:
    """Drop what no face can draw (controls, private use, glyphs missing
    from every fallback) so no tofu boxes appear; custom emoji become
    :name:."""
    return glyphs.clean(_CUSTOM_EMOJI.sub(r":\1:", text), family)


_CUSTOM_EMOJI = re.compile(r"<a?:(\w+):\d+>")
# Emoji are drawn this much larger than the font size, sitting this far
# below the baseline, with this much space after them (in ems).
EMOJI_SCALE = 1.08
EMOJI_DROP = 0.13
EMOJI_GAP = 0.06


# --------------------------------------------------------------- canvas


class Canvas:
    def __init__(self, height: int, lang: str = "en", width: int = WIDTH) -> None:
        self.lang = lang
        self.width = width
        self.image = Image.new("RGB", (width * SCALE, height * SCALE), SURFACE)
        self.draw = ImageDraw.Draw(self.image)

    def png(self, height: float) -> bytes:
        """The canvas cropped to ``height`` layout px, as PNG bytes."""
        buffer = io.BytesIO()
        self.image.crop((0, 0, self.width * SCALE, self.s(height))).save(buffer, format="PNG", optimize=True)
        return buffer.getvalue()

    @staticmethod
    def s(value: float) -> int:
        return round(value * SCALE)

    def text(
        self,
        xy: tuple[float, float],
        text: str,
        family: str = "sans",
        size: float = 15,
        fill: str = INK,
        *,
        weight: int = 400,
        anchor: str = "la",
        tracking: float = 0.0,
    ) -> float:
        """Draw text; returns its width in layout px."""
        font = _font(family, size, weight)
        text = clean(text, family)
        x, y = xy
        if not glyphs.only_primary(text, family):
            return self._mixed(x, y, text, family, size, fill, weight, anchor, tracking)
        if tracking:
            width = self.measure(text, family, size, weight=weight, tracking=tracking)
            if anchor[0] == "r":
                x -= width
            elif anchor[0] == "m":
                x -= width / 2
            cursor = x
            for ch in text:
                self.draw.text((self.s(cursor), self.s(y)), ch, font=font, fill=fill, anchor="l" + anchor[1])
                cursor += font.getlength(ch) / SCALE + tracking
            return width
        self.draw.text((self.s(x), self.s(y)), text, font=font, fill=fill, anchor=anchor)
        return font.getlength(text) / SCALE

    def _pieces(self, text: str, family: str, size: float, weight: int, tracking: float):
        """(face file or "" for an emoji, text or emoji file, width) per
        piece; with tracking every character is its own piece."""
        pieces = []
        for face, value in glyphs.runs(text, family):
            parts = [value] if not tracking or not face else list(value)
            for part in parts:
                pieces.append((face, part, self._piece_width(face, part, family, size, weight)))
        return pieces

    def _piece_width(self, face: str, value: str, family: str, size: float, weight: int) -> float:
        if not face:
            return size * (EMOJI_SCALE + EMOJI_GAP)
        return self._face(face, family, size, weight).getlength(value) / SCALE

    def _face(self, face: str, family: str, size: float, weight: int) -> ImageFont.FreeTypeFont:
        if face == glyphs.chain(family)[0]:
            return _font(family, size, weight)
        return glyphs.fallback_font(face, round(size * SCALE))

    def _mixed(self, x, y, text, family, size, fill, weight, anchor, tracking) -> float:
        """Text that needs fallback faces or emoji, drawn piece by piece on
        the family's baseline."""
        pieces = self._pieces(text, family, size, weight, tracking)
        width = sum(w for _, _, w in pieces) + tracking * max(len(pieces) - 1, 0)
        if anchor[0] == "r":
            x -= width
        elif anchor[0] == "m":
            x -= width / 2
        ascent, descent = (v / SCALE for v in _font(family, size, weight).getmetrics())
        baseline = {
            "a": y + ascent,
            "t": y + ascent,
            "m": y + (ascent - descent) / 2,
            "d": y - descent,
            "b": y - descent,
        }.get(anchor[1], y)
        cursor = x
        for face, value, w in pieces:
            if face:
                font = self._face(face, family, size, weight)
                self.draw.text((self.s(cursor), self.s(baseline)), value, font=font, fill=fill, anchor="ls")
            else:
                self._emoji(value, cursor, baseline, size)
            cursor += w + tracking
        return width

    def _emoji(self, name: str, x: float, baseline: float, size: float) -> None:
        px = max(1, self.s(size * EMOJI_SCALE))
        try:
            image = glyphs.emoji_image(name).resize((px, px), Image.LANCZOS)
        except Exception:
            return
        top = baseline + size * EMOJI_DROP - size * EMOJI_SCALE
        self.image.paste(image, (self.s(x + size * EMOJI_GAP / 2), self.s(top)), image)

    def measure(self, text: str, family: str = "sans", size: float = 15, *, weight: int = 400, tracking: float = 0.0) -> float:
        font = _font(family, size, weight)
        text = clean(text, family)
        if not glyphs.only_primary(text, family):
            pieces = self._pieces(text, family, size, weight, tracking)
            return sum(w for _, _, w in pieces) + tracking * max(len(pieces) - 1, 0)
        return font.getlength(text) / SCALE + tracking * max(len(text) - 1, 0)

    def fit(self, text: str, width: float, family: str = "sans", size: float = 15, *, weight: int = 400) -> str:
        text = clean(text, family)
        if self.measure(text, family, size, weight=weight) <= width:
            return text
        while text and self.measure(text + "…", family, size, weight=weight) > width:
            text = text[:-1]
        return text.rstrip() + "…"

    def fit_lines(self, text: str, width: float, family: str, sizes: range, max_lines: int = 2) -> tuple[float, list[str]]:
        """The largest size (from ``sizes``, largest first) at which the text
        wraps into at most ``max_lines`` lines without truncation."""
        lines: list[str] = [text]
        size = sizes[-1]
        for size in sizes:
            lines = self.wrap(text, width, family, size, max_lines=99)
            if len(lines) <= max_lines and all(self.measure(line, family, size) <= width for line in lines):
                return size, lines
        return size, self.wrap(text, width, family, size, max_lines=max_lines)

    def wrap(self, text: str, width: float, family: str, size: float, *, max_lines: int = 4) -> list[str]:
        words = clean(text, family).split()
        lines: list[str] = []
        line = ""
        for word in words:
            trial = f"{line} {word}".strip()
            if self.measure(trial, family, size) <= width or not line:
                line = trial
            else:
                lines.append(line)
                line = word
        if line:
            lines.append(line)
        if len(lines) > max_lines:
            lines = lines[:max_lines]
            lines[-1] = self.fit(lines[-1] + " …", width, family, size)
        return lines

    def rect(self, box, fill: str, radius: float = 0) -> None:
        x0, y0, x1, y1 = (self.s(v) for v in box)
        if x1 <= x0 or y1 <= y0:
            return
        if radius:
            r = min(self.s(radius), (x1 - x0) // 2, (y1 - y0) // 2)
            self.draw.rounded_rectangle((x0, y0, x1, y1), radius=r, fill=fill)
        else:
            self.draw.rectangle((x0, y0, x1, y1), fill=fill)

    def bar(self, x: float, y: float, width: float, height: float, fill: str) -> None:
        """Horizontal bar: 4px rounded data end, square at the baseline."""
        if width <= 0:
            return
        r = min(4, width / 2, height / 2)
        self.rect((x, y, x + width, y + height), fill, radius=r)
        self.rect((x, y, x + min(width, r), y + height), fill)

    def column(self, x: float, base: float, width: float, height: float, fill: str) -> None:
        """Vertical column: rounded top, square at the baseline."""
        if height <= 0:
            return
        r = min(2, width / 2, height / 2)
        self.rect((x, base - height, x + width, base), fill, radius=r)
        self.rect((x, base - min(height, r), x + width, base), fill)

    def line(self, points, fill: str, width: float = 1) -> None:
        self.draw.line([(self.s(x), self.s(y)) for x, y in points], fill=fill, width=max(1, self.s(width)), joint="curve")

    def hairline(self, x0: float, x1: float, y: float, fill: str = HAIRLINE) -> None:
        self.rect((x0, y, x1, y + 1), fill)

    def dot(self, x: float, y: float, r: float, fill: str, ring: str | None = None, ring_width: float = 2) -> None:
        if ring:
            rr = r + ring_width
            self.draw.ellipse((self.s(x - rr), self.s(y - rr), self.s(x + rr), self.s(y + rr)), fill=ring)
        self.draw.ellipse((self.s(x - r), self.s(y - r), self.s(x + r), self.s(y + r)), fill=fill)

    def paste_circle(self, image: Image.Image, x: float, y: float, size: float) -> None:
        px = self.s(size)
        image = image.convert("RGB").resize((px, px), Image.LANCZOS)
        mask = Image.new("L", (px * 4, px * 4), 0)
        ImageDraw.Draw(mask).ellipse((0, 0, px * 4 - 1, px * 4 - 1), fill=255)
        mask = mask.resize((px, px), Image.LANCZOS)
        self.image.paste(image, (self.s(x), self.s(y)), mask)

    def picture(self, data: bytes | None, x: float, y: float, size: float) -> bool:
        """An image fitted into a ``size`` square; False when there is none
        to draw."""
        if not data:
            return False
        px = self.s(size)
        try:
            image = Image.open(io.BytesIO(data)).convert("RGBA")
            scale = px / max(image.size)
            image = image.resize(tuple(max(1, round(side * scale)) for side in image.size), Image.LANCZOS)
        except Exception:
            return False
        left = self.s(x) + (px - image.width) // 2
        top = self.s(y) + (px - image.height) // 2
        self.image.paste(image, (left, top), image)
        return True


def _mix(a: str, b: str, t: float) -> tuple[int, int, int]:
    ca = tuple(int(a[i : i + 2], 16) for i in (1, 3, 5))
    cb = tuple(int(b[i : i + 2], 16) for i in (1, 3, 5))
    return tuple(round(x + (y - x) * t) for x, y in zip(ca, cb))


def _heat(t: float) -> tuple[int, int, int]:
    t = min(max(t, 0.0), 1.0) * (len(HEAT) - 1)
    i = min(int(t), len(HEAT) - 2)
    return _mix(HEAT[i], HEAT[i + 1], t - i)




# --------------------------------------------------------------- render


CARD_WIDTH = 1920
COL_A = (MARGIN, 520)  # who: name, archetype, the big figures
COL_B = (MARGIN + 520 + 56, 584)  # voice
COL_C = (MARGIN + 520 + 56 + 584 + 56, 1920 - MARGIN - (MARGIN + 520 + 56 + 584 + 56))  # mind


def render(
    profile: Profile,
    *,
    display_name: str,
    guild_name: str,
    names: dict[int, str] | None = None,
    channel_names: dict[int, str] | None = None,
    avatar: bytes | None = None,
    emoji_images: dict[str, bytes] | None = None,
    generated: datetime | None = None,
    lang: str = "en",
) -> bytes:
    """Landscape card in three columns, so Discord's preview shows it
    large: identity and figures, voice, mind."""
    p = profile
    lang = i18n.normalize(lang)
    c = Canvas(1800, lang, CARD_WIDTH)
    names = names or {}

    def name_of(uid: int) -> str:
        return clean(names.get(uid) or "") or T(lang, "user", tail=str(uid)[-4:])

    left = _identity(c, p, display_name, guild_name, avatar)
    left = _emojis(c, p, left, emoji_images or {})
    middle = _voice(c, p, COL_B[0], 50, COL_B[1])
    right = 50
    if p.topics or p.quote or p.twin:
        right = _mind(c, p, COL_C[0], 50, COL_C[1], name_of)
    bottom = max(left, middle, right) + 10
    for x, _ in (COL_B, COL_C):
        c.rect((x - 28, 50, x - 27, bottom), HAIRLINE)
    when = i18n.fmt_date(lang, generated or datetime.now())
    c.text((MARGIN, bottom + 16), T(lang, "footer", when=when, tz=p.tz), "sans", 11.5, FAINT)
    return c.png(bottom + 44)


def _identity(c: Canvas, p: Profile, display_name: str, guild_name: str, avatar: bytes | None) -> float:
    lang = c.lang
    x, w = COL_A
    _avatar(c, avatar, display_name, x + w - 72, 34, 72)
    since = T(lang, "since", date=i18n.fmt_date(lang, p.first, "month_long"))
    _eyebrow(c, x, 50, c.fit(f"{c.fit(guild_name, 220, 'sans', 12, weight=600)}  ·  {since}", w - 100, "sans", 12, weight=600), size=12)
    name = clean(display_name, "serif") or T(lang, "unknown")
    size, lines = c.fit_lines(name, w - 90, "serif", range(110, 51, -4))
    y = 76
    for line in lines:
        c.text((x - size * 0.03, y), line, "serif", size, INK)
        y += size * 0.9
    y += size * 0.16
    title_size, title_lines = c.fit_lines(archetype_title(lang, p.archetype), w, "serif-italic", range(42, 27, -2))
    for line in title_lines:
        c.text((x, y), line, "serif-italic", title_size, ACCENT_SOFT)
        y += title_size * 1.05
    y += 30

    number = i18n.num(lang, p.count)
    size = 170
    while c.measure(number, "serif", size) > w and size > 90:
        size -= 8
    baseline = y + size * 0.74
    c.text((x - size * 0.03, baseline), number, "serif", size, INK, anchor="ls")
    y = baseline + size * 0.2
    _eyebrow(c, x, y, T(lang, "messages"), INK_2, size=12)
    rank = T(lang, "rank", rank=p.rank, members=p.members)
    c.text((x, y + 52), rank, "serif", 36, INK, anchor="ls")
    c.text((x + c.measure(rank, "serif", 36) + 14, y + 49), T(lang, "share", share=i18n.pct(lang, p.server_share, 1)),
           "sans", 13.5, MUTED, anchor="ls")
    y += 80
    stats = [(f"{int(np.argmax(p.hours)):02d}:00", T(lang, "peak_hour"))]
    if p.reply_latency_s is not None:
        stats.append((i18n.duration(lang, p.reply_latency_s), T(lang, "median_reply")))
    stats.append((i18n.num(lang, p.streak), T(lang, "day_streak")))
    for value, label in stats:
        c.text((x, y + 50), value, "serif", 54, INK, anchor="ls")
        _eyebrow(c, x + c.measure(value, "serif", 54) + 14, y + 44, label, MUTED, anchor="ls", size=11.5)
        y += 64
    return y


def _emojis(c: Canvas, p: Profile, y: float, images: dict[str, bytes]) -> float:
    """The most used emojis: how often, and how that splits between
    messages and reactions."""
    if not p.emojis:
        return y
    lang = c.lang
    x, w = COL_A
    y += 24
    _eyebrow(c, x, y, T(lang, "top_emojis"))
    y += 28
    for use in p.emojis:
        offset = 58
        if not c.picture(images.get(use.key), x, y + 2, 40):
            label = c.fit(f":{use.name}:" if use.custom else use.name, 150, "sans", 18 if use.custom else 36, weight=500)
            size = 18 if use.custom else 36
            c.text((x, y + 34), label, "sans", size, INK, weight=500, anchor="ls")
            offset = max(offset, c.measure(label, "sans", size, weight=500) + 18)
        times = T(lang, "emoji_times", count=i18n.num(lang, use.total))
        c.text((x + offset, y + 34), times, "serif", 34, INK, anchor="ls")
        parts = [
            T(lang, key, count=i18n.num(lang, n))
            for key, n in (("emoji_messages", use.in_messages), ("emoji_reactions", use.as_reactions))
            if n
        ]
        room = w - offset - c.measure(times, "serif", 34) - 16
        c.text((x + w, y + 32), c.fit("  ·  ".join(parts), room, "sans", 13.5), "sans", 13.5, MUTED, anchor="rs")
        y += 52
    return y


def _eyebrow(c: Canvas, x: float, y: float, text: str, fill: str = MUTED, anchor: str = "la", size: float = 11.5) -> float:
    return c.text((x, y), upper(c.lang, text), "sans", size, fill, weight=600, tracking=size * 0.16, anchor=anchor)


def _avatar(c: Canvas, avatar: bytes | None, display_name: str, x: float, y: float, size: float) -> None:
    c.dot(x + size / 2, y + size / 2, size / 2 + 4, SURFACE, ring=ACCENT, ring_width=2)
    if avatar:
        try:
            c.paste_circle(Image.open(io.BytesIO(avatar)), x, y, size)
            return
        except Exception:
            pass
    c.dot(x + size / 2, y + size / 2, size / 2, PANEL)
    initial = (clean(display_name, "serif") or "?")[0].upper()
    c.text((x + size / 2, y + size / 2 + 3), initial, "serif", size * 0.56, INK_2, anchor="mm")


def _voice(c: Canvas, p: Profile, x: float, y: float, w: float) -> float:
    """Signature words and phrases, catchphrases, recent words and the
    language mix."""
    lang = c.lang
    _eyebrow(c, x, y, T(lang, "voice"), ACCENT_SOFT, size=12)
    c.text((x, y + 18), T(lang, "what_they_say"), "serif", 40, INK)
    y += 84
    if p.words:
        _eyebrow(c, x, y, T(lang, "signature_words"))
        y += 16
        top, bottom = p.words[0][1], p.words[-1][1]
        cx, line_y = x, y + 62
        for i, (word, z, _) in enumerate(p.words[:14]):
            weight = (z - bottom) / (top - bottom) if top > bottom else 1.0
            size = 34 + 34 * weight
            ww = c.measure(word, "serif", size)
            if cx > x and cx + ww > x + w:
                if line_y > y + 62 + 70 * (1 if w >= 900 else 2):  # two or three lines
                    break
                cx, line_y = x, line_y + 70
            color = ACCENT_SOFT if i == 0 else INK if i < 5 else INK_2
            c.text((cx, line_y), word, "serif", size, color, anchor="ls")
            cx += ww + 26
        y = line_y + 40
    if p.phrases:
        _eyebrow(c, x, y, T(lang, "signature_phrases"))
        y += 30
        cols = 3 if w >= 900 else 2
        col_w = (w - (cols - 1) * 32) / cols
        shown = p.phrases[:6]
        for i, (phrase, _, n) in enumerate(shown):
            cx = x + (i % cols) * (col_w + 32)
            cy = y + (i // cols) * 44
            c.text((cx, cy + 30), c.fit(f"“{phrase}”", col_w - 54, "serif-italic", 30), "serif-italic", 30, INK, anchor="ls")
            c.text((cx + col_w, cy + 28), i18n.times(lang, n), "mono", 13, MUTED, anchor="rs")
        y += ((len(shown) + cols - 1) // cols) * 44 + 26
    # Catchphrases, lately and languages: three columns when wide, else
    # two with the languages beneath.
    wide = w >= 900
    col_w = (w - 2 * 40) / 3 if wide else (w - 40) / 2
    cols_y = y
    bottoms = [y]
    if p.catchphrases:
        cx, cy = x, cols_y
        _eyebrow(c, cx, cy, T(lang, "says_most"))
        cy += 28
        for text, n in p.catchphrases[:4]:
            c.text((cx, cy + 20), c.fit(text, col_w - 70, "sans", 18, weight=500), "sans", 18, INK, weight=500, anchor="ls")
            c.text((cx + col_w, cy + 20), i18n.times(lang, n), "mono", 13, MUTED, anchor="rs")
            cy += 30
        bottoms.append(cy)
    if p.lately:
        cx, cy = x + col_w + 40, cols_y
        _eyebrow(c, cx, cy, T(lang, "lately"))
        cy += 28
        chip_x = cx
        for word, _ in p.lately:
            tw = c.measure(word, "sans", 15, weight=500)
            if chip_x + tw + 24 > cx + col_w:
                chip_x, cy = cx, cy + 38
            c.rect((chip_x, cy, chip_x + tw + 24, cy + 28), PANEL, radius=14)
            c.text((chip_x + 12, cy + 14), word, "sans", 15, INK, weight=500, anchor="lm")
            chip_x += tw + 32
        bottoms.append(cy + 38)
    if p.languages:
        cx, cy = (x + 2 * (col_w + 40), cols_y) if wide else (x, max(bottoms) + 24)
        if not wide:
            col_w = w
        _eyebrow(c, cx, cy, T(lang, "languages"))
        cy += 30
        shades = (ACCENT, ACCENT_MID, ACCENT_DIM, TRACK)
        bx = cx
        shown = [(n, sh) for n, sh in p.languages[:4]]
        for i, (_, share) in enumerate(shown):
            seg = col_w * share
            if seg >= 1:
                c.rect((bx, cy, bx + seg - (2 if i < len(shown) - 1 else 0), cy + 12), shades[i], radius=3)
            bx += seg
        cy += 26
        for i, (name, share) in enumerate(shown):
            if share < 0.005:
                continue
            c.dot(cx + 5, cy + 9, 5, shades[i])
            c.text((cx + 18, cy + 15), language_name(lang, name), "sans", 16, INK, anchor="ls")
            c.text((cx + col_w, cy + 15), i18n.pct(lang, share), "mono", 13, INK_2, anchor="rs")
            cy += 26
        bottoms.append(cy)
    return max(bottoms)


def _mind(c: Canvas, p: Profile, x: float, y: float, w: float, name_of) -> float:
    """Embedding topics with their momentum (left); the most
    characteristic message and the style comparisons (right)."""
    lang = c.lang
    _eyebrow(c, x, y, T(lang, "mind"), ACCENT_SOFT, size=12)
    c.text((x, y + 18), T(lang, "what_they_talk_about"), "serif", 40, INK)
    y += 84
    narrow = w < 900  # stack topics above the quote
    left_w = w if narrow else 500
    right_x = x if narrow else x + left_w + 56
    right_w = x + w - right_x
    yl = y
    if p.topics:
        biggest = max(t.share for t in p.topics)
        track_w = left_w - 76
        for t in p.topics[:6]:
            c.text((x, yl + 18), c.fit(t.label, track_w - 50, "sans", 17, weight=500), "sans", 17, INK, weight=500, anchor="ls")
            c.text((x + track_w, yl + 18), i18n.pct(lang, t.share), "mono", 13, INK_2, anchor="rs")
            if t.change >= 0.25:
                trend, color = "↑" + i18n.pct(lang, min(t.change, 9.99)), RISE
            elif t.change <= -0.2:
                trend, color = "↓" + i18n.pct(lang, abs(t.change)), FALL
            else:
                trend, color = T(lang, "steady"), MUTED
            c.text((x + left_w, yl + 18), trend, "mono", 12.5, color, anchor="rs")
            c.rect((x, yl + 28, x + track_w, yl + 34), TRACK, radius=3)
            c.bar(x, yl + 28, track_w * t.share / biggest, 6, ACCENT)
            yl += 52
        c.text((x, yl + 6), c.fit(T(lang, "topics_note"), left_w, "sans", 11.5), "sans", 11.5, FAINT)
        yl += 24
    yr = yl + 40 if narrow else y - 10
    if p.quote:
        c.text((right_x - 4, yr - 14), "“", "serif", 110, ACCENT)
        yr += 52
        for line in c.wrap(p.quote, right_w, "serif-italic", 32, max_lines=5):
            c.text((right_x, yr), line, "serif-italic", 32, INK)
            yr += 40
        if p.quote_time:
            c.text((right_x, yr + 6), T(lang, "quote_note", date=i18n.fmt_date(lang, p.quote_time)), "sans", 13, MUTED)
        yr += 48
    facts = []
    if p.twin:
        facts.append((T(lang, "twin"), name_of(p.twin[0]), T(lang, "twin_note", share=i18n.pct(lang, max(p.twin[1], 0)))))
    if p.distinctiveness is not None:
        facts.append((T(lang, "distinct"), T(lang, "percentile", n=i18n.ordinal(lang, round(p.distinctiveness))), T(lang, "distinct_note")))
    if p.semantic_range is not None:
        facts.append((T(lang, "range"), T(lang, "percentile", n=i18n.ordinal(lang, round(p.semantic_range))), T(lang, "range_note")))
    for label, value, note in facts:
        _eyebrow(c, right_x, yr + 4, label)
        c.text((right_x + 170, yr - 2), c.fit(value, right_w - 170, "sans", 18, weight=600), "sans", 18, INK, weight=600)
        c.text((right_x + 170, yr + 24), c.fit(note, right_w - 170, "sans", 13), "sans", 13, MUTED)
        yr += 56
    return max(yl, yr)
