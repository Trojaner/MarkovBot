"""Human-friendly date ranges for the insight commands.

Accepted forms (case-insensitive; English, plus Turkish month names):

* presets: ``all``, ``today``, ``yesterday``, ``this week``,
  ``this month``, ``this year``, ``last week``, ``last month``,
  ``last year``
* relative: ``7d``, ``2w``, ``6m``, ``1y``, ``30 days``,
  ``last 30 days``, ``past 6 months``
* calendar: ``2024``, ``2024-03``, ``2024-03-15``, ``march 2024``,
  ``mar 2024``, ``march`` (its latest occurrence), ``q1 2024``,
  ``2024 q1``
* open-ended: ``since march 2024`` / ``after 2023`` /
  ``from 2024-02``, ``until 2023`` / ``before june``
* ranges: ``2023..2024``, ``jan 2024 to mar 2024``,
  ``2024-01 - 2024-06`` (dash with spaces); both ends inclusive.

Turkish phrasings work too: ``bu yıl``, ``geçen ay``, ``son 30 gün``,
``tüm zamanlar``, ``2023'ten beri``, ``2024'e kadar``.

Times are interpreted in the configured display time zone and returned
as naive UTC datetimes (the storage convention), end exclusive. Labels
are written in the server's language.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from ..i18n import Strings, fmt_date

MONTHS = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
    "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6, "july": 7,
    "jul": 7, "august": 8, "aug": 8, "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12,
    "dec": 12,
    # Turkish
    "ocak": 1, "şubat": 2, "subat": 2, "mart": 3, "nisan": 4, "mayıs": 5,
    "mayis": 5, "haziran": 6, "temmuz": 7, "ağustos": 8, "agustos": 8,
    "eylül": 9, "eylul": 9, "ekim": 10, "kasım": 11, "kasim": 11,
    "aralık": 12, "aralik": 12,
}
DISCORD_EPOCH = datetime(2015, 1, 1)
UNITS = {
    "d": "day", "day": "day", "days": "day",
    "w": "week", "wk": "week", "week": "week", "weeks": "week",
    "m": "month", "mo": "month", "month": "month", "months": "month",
    "y": "year", "yr": "year", "year": "year", "years": "year",
}


T = Strings({
    "today": ("today", "bugün"),
    "yesterday": ("yesterday", "dün"),
    "this week": ("this week", "bu hafta"),
    "last week": ("last week", "geçen hafta"),
    "previous week": ("previous week", "geçen hafta"),
    "last_n": ("last {count} {unit}", "son {count} {unit}"),
    "day": ("day", "gün"), "days": ("days", "gün"),
    "week": ("week", "hafta"), "weeks": ("weeks", "hafta"),
    "month": ("month", "ay"), "months": ("months", "ay"),
    "year": ("year", "yıl"), "years": ("years", "yıl"),
    "quarter": ("Q{q} {year}", "{year} {q}. çeyrek"),
    "all": ("all time", "tüm zamanlar"),
    "since": ("since {label}", "{label} itibarıyla"),
    "from": ("from {label}", "{label} itibarıyla"),
    "after": ("after {label}", "{label} sonrası"),
    "until": ("until {label}", "{label} sonuna kadar"),
    "till": ("till {label}", "{label} sonuna kadar"),
    "before": ("before {label}", "{label} öncesi"),
    "bad_date": ("Not a real date: {text!r}", "Geçerli bir tarih değil: {text!r}"),
    "bad_month": ("Not a real month: {text!r}", "Geçerli bir ay değil: {text!r}"),
    "backwards": ("The range ends before it starts.", "Aralık, başlamadan bitiyor."),
    "unknown": (
        "Could not understand {text!r}. Try e.g. `2024`, `march 2024`, `last 30 days`,"
        " `this year`, `since 2023-06` or `2023..2024`.",
        "{text!r} anlaşılamadı. Örneğin `2024`, `mart 2024`, `son 30 gün`, `bu yıl`,"
        " `2023-06'dan beri` veya `2023..2024` deneyin.",
    ),
})

# Turkish words mapped onto the English grammar below.
_TURKISH_WORDS = {
    "bu": "this", "geçen": "last", "gecen": "last", "önceki": "previous",
    "onceki": "previous", "son": "last", "gün": "days", "gun": "days",
    "hafta": "weeks", "ay": "months", "yıl": "years", "yil": "years",
    "sene": "years",
}
_TURKISH_SINCE = re.compile(r"(.+?)(?:'?\s*(?:den|dan|ten|tan))?\s+(?:beri|itibaren|itibarıyla)")
_TURKISH_UNTIL = re.compile(r"(.+?)(?:'?\s*(?:e|a|ye|ya))?\s+kadar")
_TURKISH_ALL = ("tüm zamanlar", "tum zamanlar", "tümü", "tumu")


def _from_turkish(t: str) -> str:
    if t in _TURKISH_ALL:
        return "all"
    match = _TURKISH_SINCE.fullmatch(t)
    if match:
        return "since " + _from_turkish(match.group(1))
    match = _TURKISH_UNTIL.fullmatch(t)
    if match:
        return "until " + _from_turkish(match.group(1))
    words = t.split(" ")
    if any(w in _TURKISH_WORDS for w in words):
        mapped = [_TURKISH_WORDS.get(w, w) for w in words]
        # "bu ay" -> "this month": the unit is singular after this/last.
        if len(mapped) == 2 and mapped[0] in ("this", "last", "previous"):
            mapped[1] = mapped[1].rstrip("s")
        return " ".join(mapped)
    return t


class PeriodError(ValueError):
    pass


@dataclass(frozen=True)
class Period:
    start: datetime | None  # naive UTC, inclusive
    end: datetime | None  # naive UTC, exclusive
    label: str

    def contains_all(self) -> bool:
        return self.start is None and self.end is None

    def message_ids(self) -> tuple[int | None, int | None]:
        """The first message id of the period and the first one after it,
        None where the period is open."""
        return tuple(None if at is None else _snowflake(at) for at in (self.start, self.end))


def _snowflake(at: datetime) -> int:
    """The lowest message id Discord can give out at ``at``."""
    return max((at - DISCORD_EPOCH) // timedelta(milliseconds=1), 0) << 22


def _add_months(day: date, months: int) -> date:
    total = day.year * 12 + day.month - 1 + months
    return date(total // 12, total % 12 + 1, 1)


def _span(text: str, today: date, lang: str = "en") -> tuple[date, date, str]:
    """A single expression as [first day, day after last), label."""
    t = _from_turkish(text.strip().lower())
    if t in ("today", "bugün", "bugun"):
        return today, today + timedelta(days=1), T(lang, "today")
    if t in ("yesterday", "dün", "dun"):
        return today - timedelta(days=1), today, T(lang, "yesterday")
    match = re.fullmatch(r"(this|last|past|previous) (week|month|year)", t)
    if match and match.group(1) in ("this", "last", "previous") and not (
        match.group(1) == "past"
    ):
        which, unit = match.groups()
        if unit == "week":
            start = today - timedelta(days=today.weekday())
            if which != "this":
                start -= timedelta(days=7)
            return start, start + timedelta(days=7), T(lang, f"{which} week")
        if unit == "month":
            start = today.replace(day=1)
            if which != "this":
                start = _add_months(start, -1)
            return start, _add_months(start, 1), fmt_date(lang, start, "month_long")
        start = date(today.year - (which != "this"), 1, 1)
        return start, date(start.year + 1, 1, 1), str(start.year)
    match = re.fullmatch(
        r"(?:(?:last|past)\s+)?(\d+)\s*([a-z]+)", t
    ) or re.fullmatch(r"(?:last|past)\s+([a-z]+)", t)
    if match:
        if len(match.groups()) == 2 and match.group(1).isdigit():
            count, unit_word = int(match.group(1)), match.group(2)
        else:
            count, unit_word = 1, match.group(1)
        unit = UNITS.get(unit_word)
        if unit is not None and count > 0:
            end = today + timedelta(days=1)
            if unit == "day":
                start = end - timedelta(days=count)
            elif unit == "week":
                start = end - timedelta(weeks=count)
            elif unit == "month":
                start = end - timedelta(days=round(30.44 * count))
            else:
                start = end - timedelta(days=round(365.25 * count))
            unit_label = T(lang, unit + ("s" if count != 1 else ""))
            return start, end, T(lang, "last_n", count=count, unit=unit_label)
    match = re.fullmatch(r"(\d{4})-(\d{1,2})-(\d{1,2})", t)
    if match:
        try:
            day = date(*map(int, match.groups()))
        except ValueError as exc:
            raise PeriodError(T(lang, "bad_date", text=text)) from exc
        return day, day + timedelta(days=1), fmt_date(lang, day)
    match = re.fullmatch(r"(\d{4})[-/](\d{1,2})", t)
    if match:
        year, month = map(int, match.groups())
        if not 1 <= month <= 12:
            raise PeriodError(T(lang, "bad_month", text=text))
        start = date(year, month, 1)
        return start, _add_months(start, 1), fmt_date(lang, start, "month_long")
    match = re.fullmatch(r"(\d{4})", t)
    if match:
        year = int(t)
        return date(year, 1, 1), date(year + 1, 1, 1), t
    match = re.fullmatch(r"q([1-4])\s*(\d{4})|(\d{4})\s*q([1-4])", t)
    if match:
        quarter = int(match.group(1) or match.group(4))
        year = int(match.group(2) or match.group(3))
        start = date(year, 3 * quarter - 2, 1)
        return start, _add_months(start, 3), T(lang, "quarter", q=quarter, year=year)
    match = re.fullmatch(r"([^\W\d_]+)\.?(?:\s+(\d{4}))?", t)
    if match and match.group(1) in MONTHS:
        month = MONTHS[match.group(1)]
        if match.group(2):
            year = int(match.group(2))
        else:
            year = today.year if month <= today.month else today.year - 1
        start = date(year, month, 1)
        return start, _add_months(start, 1), fmt_date(lang, start, "month_long")
    raise PeriodError(T(lang, "unknown", text=text))


def parse_period(
    text: str | None,
    tz: str = "UTC",
    *,
    default: str = "all",
    now: datetime | None = None,
    lang: str = "en",
) -> Period:
    zone = ZoneInfo(tz)
    local_now = (now or datetime.now(timezone.utc)).astimezone(zone)
    today = local_now.date()
    raw = (text or "").strip() or default
    t = _from_turkish(re.sub(r"\s+", " ", raw.lower()))

    def to_utc(day: date) -> datetime:
        local = datetime(day.year, day.month, day.day, tzinfo=zone)
        return local.astimezone(timezone.utc).replace(tzinfo=None)

    if t in ("all", "all time", "ever", "everything", "tüm", "hepsi"):
        return Period(None, None, T(lang, "all"))

    match = re.fullmatch(r"(since|after|from) (.+)", t)
    if match:
        word, rest = match.groups()
        start, end, label = _span(rest, today, lang)
        begin = end if word == "after" else start
        return Period(to_utc(begin), None, T(lang, word, label=label))
    match = re.fullmatch(r"(until|before|till) (.+)", t)
    if match:
        word, rest = match.groups()
        start, end, label = _span(rest, today, lang)
        finish = start if word == "before" else end
        return Period(None, to_utc(finish), T(lang, word, label=label))

    for separator in (r"\.\.", r"\s+to\s+", r"\s+[-–—]\s+", r"–", r"—"):
        parts = re.split(separator, t)
        if len(parts) == 2 and all(p.strip() for p in parts):
            first_start, _, first_label = _span(parts[0], today, lang)
            _, second_end, second_label = _span(parts[1], today, lang)
            if second_end <= first_start:
                raise PeriodError(T(lang, "backwards"))
            return Period(
                to_utc(first_start),
                to_utc(second_end),
                f"{first_label} – {second_label}",
            )

    start, end, label = _span(t, today, lang)
    return Period(to_utc(start), to_utc(end), label)
