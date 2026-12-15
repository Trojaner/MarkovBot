"""Font fallback for the text on cards. Inter and Instrument Serif only
cover Latin, so names written in other scripts, in math letters
(𝓷𝓪𝓶𝓮), with symbols (★ ♡ ꧁) or with emoji used to lose those
characters. Text is split into runs: each character goes to the first
face in the family's chain that has it (Noto Serif first for the serif
faces, then Noto Sans, its math and symbol faces and the other scripts),
and emoji become Twemoji images, the set Discord shows, matched as whole
sequences (skin tones, ZWJ families, flags, keycaps). Characters that no
face has, and invisible ones (controls, private use), are dropped."""

from __future__ import annotations

import io
import re
import unicodedata
import zipfile
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageFont

ASSETS = Path(__file__).resolve().parent.parent / "assets"
FONTS = ASSETS / "fonts"
FALLBACK_DIR = FONTS / "fallback"
EMOJI_ZIP = ASSETS / "emoji" / "twemoji-72.zip"

PRIMARY = {
    "serif": "InstrumentSerif-Regular.ttf",
    "serif-italic": "InstrumentSerif-Italic.ttf",
    "mono": "JetBrainsMono.ttf",
    "sans": "Inter.ttf",
}
SERIF_FALLBACK = {
    "serif": "NotoSerif-Regular.ttf",
    "serif-italic": "NotoSerif-Italic.ttf",
}
# Searched in this order after the family's own faces; the broad ones
# first so a character both have takes the more common design.
FALLBACK = (
    "NotoSans-Regular.ttf",
    "NotoSansMath-Regular.ttf",
    "NotoSansSymbols-Regular.ttf",
    "NotoSansSymbols2-Regular.ttf",
    "NotoSansJP-Regular.ttf",
    "NotoSansKR-Hangul.ttf",
    "NotoSansArabic-Regular.ttf",
    "NotoSansHebrew-Regular.ttf",
    "NotoSansThai-Regular.ttf",
    "NotoSansDevanagari-Regular.ttf",
    "NotoSansBengali-Regular.ttf",
    "NotoSansTamil-Regular.ttf",
    "NotoSansTelugu-Regular.ttf",
    "NotoSansKannada-Regular.ttf",
    "NotoSansMalayalam-Regular.ttf",
    "NotoSansGujarati-Regular.ttf",
    "NotoSansGurmukhi-Regular.ttf",
    "NotoSansOriya-Regular.ttf",
    "NotoSansSinhala-Regular.ttf",
    "NotoSansArmenian-Regular.ttf",
    "NotoSansGeorgian-Regular.ttf",
    "NotoSansEthiopic-Regular.ttf",
    "NotoSansKhmer-Regular.ttf",
    "NotoSansLao-Regular.ttf",
    "NotoSansMyanmar-Regular.ttf",
    "NotoSansMongolian-Regular.ttf",
    "NotoSansSyriac-Regular.ttf",
    "NotoSansThaana-Regular.ttf",
    "NotoSansNKo-Regular.ttf",
    "NotoSansJavanese-Regular.ttf",
    "NotoSansCanadianAboriginal-Regular.ttf",
    "NotoSansCherokee-Regular.ttf",
    "NotoSansTifinagh-Regular.ttf",
    "NotoSansYi-Regular.ttf",
    "NotoSansVai-Regular.ttf",
    "NotoSansBamum-Regular.ttf",
    "NotoSansLisu-Regular.ttf",
    "NotoSansOlChiki-Regular.ttf",
    "NotoSansCoptic-Regular.ttf",
    "NotoSansGlagolitic-Regular.ttf",
    "NotoSansGothic-Regular.ttf",
    "NotoSansRunic-Regular.ttf",
    "NotoSansOgham-Regular.ttf",
    "NotoSansOldItalic-Regular.ttf",
    "NotoSansOldTurkic-Regular.ttf",
    "NotoSansPhoenician-Regular.ttf",
    "NotoSansLinearB-Regular.ttf",
    "NotoSansEgyptianHieroglyphs-Regular.ttf",
    "NotoSansCuneiform-Regular.ttf",
    "NotoMusic-Regular.ttf",
)

RTL = frozenset({
    "NotoSansArabic-Regular.ttf",
    "NotoSansHebrew-Regular.ttf",
    "NotoSansSyriac-Regular.ttf",
    "NotoSansThaana-Regular.ttf",
    "NotoSansNKo-Regular.ttf",
})
ZWJ = 0x200D
VS15, VS16 = 0xFE0E, 0xFE0F
# Unicode categories that draw nothing: controls, format characters,
# surrogates, private use, unassigned, line and paragraph separators.
INVISIBLE = {"Cc", "Cf", "Cs", "Co", "Cn", "Zl", "Zp"}


def path(name: str) -> Path:
    return FONTS / name if (FONTS / name).exists() else FALLBACK_DIR / name


@lru_cache(maxsize=8)
def chain(family: str) -> tuple[str, ...]:
    """The faces searched for a family's characters, its own first."""
    names = [PRIMARY.get(family, PRIMARY["sans"])]
    if family in SERIF_FALLBACK:
        names.append(SERIF_FALLBACK[family])
    names += [name for name in FALLBACK if (FALLBACK_DIR / name).exists()]
    return tuple(names)


@lru_cache(maxsize=None)
def coverage(name: str) -> frozenset[int]:
    from fontTools.ttLib import TTFont

    return frozenset(TTFont(str(path(name)), lazy=True).getBestCmap())


@lru_cache(maxsize=4096)
def face_for(family: str, codepoint: int) -> str | None:
    for name in chain(family):
        if codepoint in coverage(name):
            return name
    return None


@lru_cache(maxsize=1)
def _emoji() -> tuple[dict[tuple[int, ...], str], frozenset[int], int]:
    """Twemoji's sequences (without VS16, which its file names leave out)
    -> file name, the code points a sequence can start with, and the
    longest sequence."""
    index: dict[tuple[int, ...], str] = {}
    if EMOJI_ZIP.exists():
        with zipfile.ZipFile(EMOJI_ZIP) as archive:
            for name in archive.namelist():
                stem = name.rsplit("/", 1)[-1].removesuffix(".png")
                if not stem or stem == name.rsplit("/", 1)[-1]:
                    continue
                try:
                    key = tuple(int(part, 16) for part in stem.split("-") if int(part, 16) != VS16)
                except ValueError:
                    continue
                if key:
                    index[key] = name
    starts = frozenset(key[0] for key in index)
    return index, starts, max((len(k) for k in index), default=0)


def _emoji_at(text: str, i: int) -> tuple[str, int] | None:
    """The longest Twemoji sequence starting at ``i``: (file, end)."""
    index, starts, longest = _emoji()
    if ord(text[i]) not in starts:
        return None
    key: list[int] = []
    best: tuple[str, int] | None = None
    j = i
    while j < len(text) and len(key) < longest:
        cp = ord(text[j])
        j += 1
        if cp == VS16:
            if best is not None and best[1] == j - 1:
                best = (best[0], j)
            continue
        key.append(cp)
        found = index.get(tuple(key))
        if found is not None:
            best = (found, j)
    if best is None:
        return None
    # Still take a trailing VS16 (emoji presentation) with the match.
    end = best[1]
    if end < len(text) and ord(text[end]) == VS16:
        end += 1
    return best[0], end


def _shown_emoji_at(text: str, i: int, primary: str) -> tuple[str, int] | None:
    """``_emoji_at``, without what reads as text: a lone character the
    face itself has (an arrow, ©, a digit) stays text unless it asks for
    emoji presentation with VS16."""
    emoji = _emoji_at(text, i)
    if emoji is None:
        return None
    end = emoji[1]
    text_style = end < len(text) and ord(text[end]) == VS15
    if end - i == 1 and (ord(text[i]) in coverage(primary) or text_style):
        return None
    return emoji


@lru_cache(maxsize=1)
def _emoji_start() -> re.Pattern:
    """Where an emoji can begin; digits, # and * only as keycaps."""
    starts = "".join(re.escape(chr(cp)) for cp in sorted(_emoji()[1]) if cp > 0x7F)
    return re.compile(f"[{starts}]|[0-9#*](?=\ufe0f?\u20e3)")


def find_emoji(text: str) -> list[str]:
    """The emoji file of every emoji in ``text``, in order."""
    if text.isascii() or not _emoji()[0]:
        return []
    primary = chain("sans")[0]
    found = []
    match = _emoji_start().search(text)
    while match:
        emoji = _shown_emoji_at(text, match.start(), primary)
        if emoji is not None:
            found.append(emoji[0])
        match = _emoji_start().search(text, emoji[1] if emoji else match.end())
    return found


def emoji_file(emoji: str) -> str | None:
    """The emoji file for a single emoji, None when Twemoji has none."""
    found = _emoji_at(emoji, 0) if emoji else None
    return found[0] if found and found[1] == len(emoji) else None


@lru_cache(maxsize=512)
def emoji_image(name: str) -> Image.Image:
    with zipfile.ZipFile(EMOJI_ZIP) as archive:
        return Image.open(io.BytesIO(archive.read(name))).convert("RGBA")


def _visible(ch: str) -> bool:
    return ch in " \n" or unicodedata.category(ch) not in INVISIBLE


@lru_cache(maxsize=2048)
def runs(text: str, family: str) -> tuple[tuple[str, str], ...]:
    """``text`` as (face file, text) runs in drawing order and ("", emoji
    file) runs; what nothing can draw is left out."""
    return tuple((face, _visual(value) if face in RTL else value) for face, value in _logical(text, family))


@lru_cache(maxsize=2048)
def _logical(text: str, family: str) -> tuple[tuple[str, str], ...]:
    out: list[list[str]] = []
    primary = chain(family)[0]
    i = 0
    while i < len(text):
        ch = text[i]
        cp = ord(ch)
        emoji = _shown_emoji_at(text, i, primary)
        if emoji is not None:
            name, i = emoji
            out.append(["", name])
            continue
        i += 1
        if cp in (ZWJ, VS15, VS16) or not _visible(ch):
            continue
        if ch in " \n":
            # A space between right-to-left words stays in their run, so
            # the words keep their order when the run is reversed.
            face = out[-1][0] if out and out[-1][0] in RTL else primary
        else:
            face = face_for(family, cp)
        if face is None:
            continue
        if out and out[-1][0] == face:
            out[-1][1] += ch
        else:
            out.append([face, ch])
    return tuple((face, value) for face, value in out)


def _visual(value: str) -> str:
    """A right-to-left run in drawing order (Pillow lays text out left to
    right here); spaces at its ends stay where they were."""
    core = value.strip(" ")
    lead = value[: len(value) - len(value.lstrip(" "))]
    trail = value[len(value.rstrip(" ")):]
    return lead + core[::-1] + trail


def clean(text: str, family: str = "sans") -> str:
    """The characters of ``text`` that can be drawn, on one line with
    single spaces; empty when nothing can be."""
    kept = "".join(value if face else emoji_text(value) for face, value in _logical(text, family))
    return " ".join(kept.split())


@lru_cache(maxsize=4096)
def emoji_text(name: str) -> str:
    """An emoji file name back to its characters (with VS16 where it
    stood alone, so it reads as an emoji again)."""
    stem = name.rsplit("/", 1)[-1].removesuffix(".png")
    chars = "".join(chr(int(part, 16)) for part in stem.split("-"))
    return chars + chr(VS16) if len(chars) == 1 else chars


def only_primary(text: str, family: str) -> bool:
    found = runs(text, family)
    return not found or (len(found) == 1 and found[0][0] == chain(family)[0])


@lru_cache(maxsize=256)
def fallback_font(name: str, px: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(path(name)), px)


def matplotlib_families() -> list[str]:
    """Registers the fallback faces with matplotlib and returns their
    family names in search order, for ``font.family``."""
    from matplotlib import font_manager

    families: list[str] = []
    for name in chain("sans")[1:]:
        file = str(path(name))
        font_manager.fontManager.addfont(file)
        family = font_manager.FontProperties(fname=file).get_name()
        if family not in families:
            families.append(family)
    return families
