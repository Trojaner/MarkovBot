"""Per-server output language (English by default, Turkish optional).

Each module keeps its own catalog next to the code that uses it::

    T = Strings({
        "no_messages": ("No messages from {name}.", "{name} için mesaj yok."),
    })
    T(lang, "no_messages", name=member.display_name)

and formats numbers, percentages, dates and durations through the
helpers here, so Turkish output also follows Turkish conventions
(``53.948``, ``%15,3``, ``1 Ara 2026``, ``12.``)."""

from __future__ import annotations

from contextvars import ContextVar
from datetime import date, datetime
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import discord

    from .bot import MarkovBot

DEFAULT = "en"
LANGUAGES = {"en": "English", "tr": "Türkçe"}

MONTHS = {
    "en": ("January", "February", "March", "April", "May", "June", "July",
           "August", "September", "October", "November", "December"),
    "tr": ("Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran", "Temmuz",
           "Ağustos", "Eylül", "Ekim", "Kasım", "Aralık"),
}
MONTHS_SHORT = {
    "en": ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"),
    "tr": ("Oca", "Şub", "Mar", "Nis", "May", "Haz", "Tem", "Ağu", "Eyl", "Eki", "Kas", "Ara"),
}
WEEKDAYS = {
    "en": ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"),
    "tr": ("Pazartesi", "Salı", "Çarşamba", "Perşembe", "Cuma", "Cumartesi", "Pazar"),
}
WEEKDAYS_SHORT = {
    "en": ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"),
    "tr": ("Pzt", "Sal", "Çar", "Per", "Cum", "Cmt", "Paz"),
}


def normalize(lang: str | None) -> str:
    return lang if lang in LANGUAGES else DEFAULT


class Strings:
    """A catalog of (English, Turkish) pairs; a missing Turkish text falls
    back to English."""

    def __init__(self, table: dict[str, tuple[str, str]]) -> None:
        self.table = table

    def __call__(self, lang: str, key: str, **values) -> str:
        en, tr = self.table[key]
        text = tr if lang == "tr" and tr else en
        return text.format(**values) if values else text


# A language chosen by an API client for its own requests; it wins over the
# server's language while that request's command runs.
REQUESTED: ContextVar[str | None] = ContextVar("markov_requested_language", default=None)


def language(bot: "MarkovBot", guild: "discord.Guild | int | None") -> str:
    """The configured language of a server (English when unset), or the
    language an API request asked for."""
    requested = REQUESTED.get()
    if requested is not None:
        return requested
    if guild is None:
        return DEFAULT
    guild_id = guild if isinstance(guild, int) else guild.id
    return normalize(bot.languages.get(guild_id))


def of(bot: "MarkovBot", ctx) -> str:
    return language(bot, getattr(ctx, "guild_id", None) or getattr(ctx, "guild", None))


# ------------------------------------------------------------- numbers


def num(lang: str, value: float, decimals: int = 0) -> str:
    text = f"{value:,.{decimals}f}"
    if lang == "tr":
        text = text.replace(",", "\0").replace(".", ",").replace("\0", ".")
    return text


def pct(lang: str, share: float, decimals: int = 0) -> str:
    """A share (0..1) as a percentage: 15.3% / %15,3."""
    body = num(lang, share * 100, decimals)
    return f"%{body}" if lang == "tr" else f"{body}%"


def compact(lang: str, value: float) -> str:
    """Short counts for tight labels: 19.4K / 19,4B."""
    suffix = "B" if lang == "tr" else "K"
    if value >= 100_000:
        return num(lang, value / 1000) + suffix
    if value >= 10_000:
        return num(lang, value / 1000, 1) + suffix
    return num(lang, value)


def signed(lang: str, value: float, decimals: int = 2) -> str:
    sign = "+" if value >= 0 else "−"
    return sign + num(lang, abs(value), decimals)


def ordinal(lang: str, n: int) -> str:
    if lang == "tr":
        return f"{n}."
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def times(lang: str, n: int) -> str:
    """×154"""
    return f"×{num(lang, n)}"


# --------------------------------------------------------------- dates


def month_name(lang: str, month: int, short: bool = False) -> str:
    return (MONTHS_SHORT if short else MONTHS)[normalize(lang)][month - 1]


def weekday_name(lang: str, index: int, short: bool = False) -> str:
    return (WEEKDAYS_SHORT if short else WEEKDAYS)[normalize(lang)][index]


def fmt_date(lang: str, day: date | datetime, style: str = "day") -> str:
    """``day``: 01 Dec 2026 · ``month``: Dec 2026 · ``month_long``:
    December 2026 · ``day_month``: 01 Dec · ``year``: 2026."""
    if style == "year":
        return str(day.year)
    if style == "month":
        return f"{month_name(lang, day.month, True)} {day.year}"
    if style == "month_long":
        return f"{month_name(lang, day.month)} {day.year}"
    if style == "day_month":
        return f"{day.day:02d} {month_name(lang, day.month, True)}"
    if style == "month_short_year":
        return f"{month_name(lang, day.month, True)} {day.year % 100:02d}"
    return f"{day.day:02d} {month_name(lang, day.month, True)} {day.year}"


def duration(lang: str, seconds: float) -> str:
    if seconds < 90:
        return num(lang, seconds) + (" sn" if lang == "tr" else "s")
    if seconds < 5400:
        return num(lang, seconds / 60) + (" dk" if lang == "tr" else " min")
    return num(lang, seconds / 3600, 1) + (" sa" if lang == "tr" else " h")
