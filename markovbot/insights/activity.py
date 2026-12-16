"""/activity: when a member talks over a date range. Volume over time
split into eras (change-point detection), a weekday x hour matrix, and a
24-hour clock of their day against the server's, rendered in the same
type-led style as the /stats card."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

import numpy as np

from .. import i18n
from ..i18n import Strings
from ..mirror import Snapshot
from .theme import ACCENT_DIM, ACCENT_MID
from .card import (
    ACCENT,
    ACCENT_SOFT,
    FAINT,
    HAIRLINE,
    INK,
    INK_2,
    MARGIN,
    MUTED,
    SURFACE,
    TRACK,
    Canvas,
    _avatar,
    _eyebrow,
    _heat,
    clean,
)
from .data import (
    EPOCH,
    MICROS_PER_DAY,
    MICROS_PER_HOUR,
    bucket_counts,
    local_day,
    local_micros,
    make_buckets,
    scope_mask,
)
from .periods import Period
from .profile import MICROS_PER_SECOND, MIN_POPULATION_MESSAGES, SESSION_GAP_S, Partner, _conversation, segments

DAYPARTS = (("night", 0, 6), ("morning", 6, 12), ("afternoon", 12, 18), ("evening", 18, 24))

T = Strings({
    "header": ("{guild}  ·  {period}  ·  times in {tz}", "{guild}  ·  {period}  ·  saatler {tz}"),
    "unknown": ("Unknown", "Bilinmeyen"),
    "activity": ("Activity", "Aktivite"),
    "footer": ("/activity  ·  {when}", "/activity  ·  {when}"),
    "user": ("user …{tail}", "kullanıcı …{tail}"),
    "messages": ("messages", "mesaj"),
    "per_day": ("{n} a day", "günde {n}"),
    "per_day_note": ("on days they were active", "aktif olduğu günlerde"),
    "active_days": ("active days of {n}", "aktif gün · {n} günde"),
    "day_streak": ("day streak", "günlük seri"),
    "busiest_day": ("busiest day · {date}", "en yoğun gün · {date}"),
    "quarter": ("Q{q} {year}", "{year} Ç{q}"),
    "latest_third": ("{arrow} {pct} in the latest third", "{arrow} son üçte birde {pct}"),
    "steady_lately": ("→ steady lately", "→ son zamanlarda sabit"),
    "timeline": ("Timeline", "Zaman çizelgesi"),
    "per_unit": ("Messages per {unit}", "{unit} başına mesaj"),
    "unit_day": ("day", "Gün"), "unit_week": ("week", "Hafta"),
    "unit_month": ("month", "Ay"), "unit_quarter": ("quarter", "Çeyrek"),
    "per_unit_short": ("{n}/{unit}", "{n}/{unit}"),
    "short_day": ("day", "gün"), "short_week": ("week", "hf"),
    "short_month": ("mo", "ay"), "short_quarter": ("quarter", "çyr"),
    "eras_note": (
        "Lines mark eras: stretches of steady volume, found by change-point detection.",
        "Çizgiler dönemleri gösterir: değişim noktası tespitiyle bulunan sabit hacimli aralıklar.",
    ),
    "rhythm": ("Rhythm", "Ritim"),
    "when_they_talk": ("When they talk", "Ne zaman konuşuyor"),
    "busiest_slot": ("busiest: {day}s at {hour}:00", "en yoğun: {day} {hour}:00"),
    "hour": ("Hour", "Saat"),
    "their_day": ("Their day", "Gün içinde"),
    "around_the_clock": ("Around the clock", "Saat saat"),
    "peak": ("PEAK", "ZİRVE"),
    "night": ("Night", "Gece"), "morning": ("Morning", "Sabah"),
    "afternoon": ("Afternoon", "Öğleden sonra"), "evening": ("Evening", "Akşam"),
    "vs_server": ("{ratio}× the server", "sunucunun {ratio} katı"),
    "same_as_server": ("same as the server", "sunucuyla aynı"),
    "their_hours": ("their messages by hour", "saate göre mesajları"),
    "rest_of_server": ("rest of the server", "sunucunun geri kalanı"),
    "conversation": ("Conversation", "Sohbet"),
    "how_they_talk": ("How they talk", "Nasıl konuşuyor"),
    "median_reply": ("median reply", "ortanca yanıt"),
    "starts": ("start a conversation", "sohbeti başlatır"),
    "last_word": ("get the last word", "son sözü söyler"),
    "per_turn": ("messages per turn", "sıra başına mesaj"),
    "burstiness": ("burstiness", "patlamalılık"),
    "session_msgs": ("{n} msgs", "{n} mesaj"),
    "session": ("typical session, {d}", "tipik oturum, {d}"),
    "longest": (
        "Longest session: {n} messages over {d} on {date}.",
        "En uzun oturum: {date} günü {d} boyunca {n} mesaj.",
    ),
    "burst_note": (
        "Burstiness runs from -1 (clockwork) to +1 (all in bursts).",
        "Patlamalılık -1 (saat gibi düzenli) ile +1 (tamamen dalgalar hâlinde) arasındadır.",
    ),
    "talks_with": ("Talks most with", "En çok konuştukları"),
    "lift": ("lift", "kaldıraç"),
    "lift_note": (
        "Exchanges within 5 min; lift = vs. their share of all exchanges.",
        "5 dk içindeki karşılıklı mesajlar; kaldıraç = tüm konuşmalardaki payına göre.",
    ),
})
BAR_DIM = ACCENT_DIM


@dataclass
class Activity:
    period: Period
    tz: str
    count: int
    active_days: int
    span_days: int
    streak: int
    busiest_day: tuple[date, int]
    starts: list[datetime]
    unit: str
    per_bucket: np.ndarray
    eras: list[tuple[int, int, float]]  # bucket a..b, mean per bucket
    heat: np.ndarray  # 7 x 24
    hours: np.ndarray  # 24
    server_hours: np.ndarray  # 24, the rest of the server
    first: datetime
    last: datetime
    reply_latency_s: float | None = None
    starter_rate: float = 0.0
    closer_rate: float = 0.0
    run_length: float = 0.0
    burstiness: float = 0.0
    session_median_msgs: float = 0.0
    session_median_minutes: float = 0.0
    longest_session: tuple[datetime, int, float] | None = None
    partners: list[Partner] = field(default_factory=list)


def compute(
    snap: Snapshot, guild_id: int, user_id: int, period: Period, tz: str, ignored: frozenset[int] = frozenset()
) -> Activity | None:
    mask = scope_mask(snap, guild_id, period, subject=user_id)
    rows = np.flatnonzero(mask & (snap.user_id == user_id))
    if len(rows) == 0:
        return None
    others = np.flatnonzero(mask & (snap.user_id != user_id))
    local = local_micros(snap.time[rows], tz)
    days = local // MICROS_PER_DAY
    hour = ((local % MICROS_PER_DAY) // MICROS_PER_HOUR).astype(np.int64)
    weekday = ((days + 3) % 7).astype(np.int64)
    heat = np.bincount(weekday * 24 + hour, minlength=168).reshape(7, 24)
    other_local = local_micros(snap.time[others], tz)
    server_hours = np.bincount(((other_local % MICROS_PER_DAY) // MICROS_PER_HOUR).astype(np.int64), minlength=24)

    buckets = make_buckets(local, period, tz)
    per_bucket = bucket_counts(local, buckets)
    eras = [
        (a, b, float(per_bucket[a:b].mean()))
        for a, b in segments(per_bucket, min_len=3 if len(per_bucket) >= 12 else 2)
    ]
    unique_days, per_day = np.unique(days, return_counts=True)
    best = int(np.argmax(per_day))
    runs = np.flatnonzero(np.diff(unique_days) != 1)
    bounds = np.concatenate(([-1], runs, [len(unique_days) - 1]))
    result = Activity(
        period=period,
        tz=tz,
        count=len(rows),
        active_days=len(unique_days),
        span_days=int(unique_days[-1] - unique_days[0]) + 1,
        streak=int(np.diff(bounds).max()),
        busiest_day=(local_day(int(unique_days[best]) * MICROS_PER_DAY), int(per_day[best])),
        starts=buckets.starts,
        unit=buckets.unit,
        per_bucket=per_bucket,
        eras=eras,
        heat=heat,
        hours=heat.sum(axis=0),
        server_hours=server_hours,
        first=EPOCH + timedelta(microseconds=int(local.min())),
        last=EPOCH + timedelta(microseconds=int(local.max())),
    )
    _conversation_stats(result, snap, np.flatnonzero(mask), user_id, tz, ignored)
    return result


def _conversation_stats(a: Activity, snap: Snapshot, rows_g: np.ndarray, user_id: int, tz: str, ignored) -> None:
    """Reply speed, openers and closers, turns and partners within the
    period, plus sessions and burstiness of the member's own stream."""
    authors = snap.user_id[rows_g]
    user_ids, user_index = np.unique(authors, return_inverse=True)
    per_user = np.bincount(user_index, minlength=len(user_ids))
    me = int(np.searchsorted(user_ids, user_id))
    population = (per_user >= MIN_POPULATION_MESSAGES) & ~np.isin(user_ids, list(ignored))
    conv = _conversation(snap, rows_g, authors, user_ids, user_index, per_user, me, population, ignored)
    latency = conv["latency"][me]
    a.reply_latency_s = float(latency) if np.isfinite(latency) else None
    a.starter_rate = float(conv["starter"][me])
    a.closer_rate = float(conv["closer"][me])
    a.run_length = conv["run"]
    a.partners = conv["partners"]
    ordered = np.sort(snap.time[rows_g[authors == user_id]])
    gaps = np.diff(ordered) / MICROS_PER_SECOND
    breaks = np.flatnonzero(gaps > SESSION_GAP_S)
    bounds = np.concatenate(([0], breaks + 1, [len(ordered)]))
    sizes = np.diff(bounds)
    minutes = (ordered[bounds[1:] - 1] - ordered[bounds[:-1]]) / (60 * MICROS_PER_SECOND)
    a.session_median_msgs = float(np.median(sizes))
    a.session_median_minutes = float(np.median(minutes))
    best = int(np.argmax(minutes))
    start = int(local_micros(np.array([ordered[bounds[best]]]), tz)[0])
    a.longest_session = (EPOCH + timedelta(microseconds=start), int(sizes[best]), float(minutes[best]))
    if len(gaps) >= 10:
        mu, sigma = float(gaps.mean()), float(gaps.std())
        a.burstiness = (sigma - mu) / (sigma + mu) if sigma + mu else 0.0


# --------------------------------------------------------------- render
#
# Landscape, so Discord's preview shows it large: a narrow left column
# (who, how much, how they talk) beside a wide area with the timeline on
# top and the weekly rhythm, partners and 24-hour clock below.

CARD_WIDTH = 1920
LEFT_W = 540
GAP = 56
RIGHT_X = MARGIN + LEFT_W + GAP
RIGHT_W = CARD_WIDTH - MARGIN - RIGHT_X
SPLIT_W = 700  # rhythm and partners; the clock takes the rest
CLOCK_X = RIGHT_X + SPLIT_W + GAP
CLOCK_W = CARD_WIDTH - MARGIN - CLOCK_X


def render(
    a: Activity,
    *,
    display_name: str,
    guild_name: str,
    names: dict[int, str] | None = None,
    avatar: bytes | None = None,
    generated: datetime | None = None,
    lang: str = "en",
) -> bytes:
    lang = i18n.normalize(lang)
    c = Canvas(1800, lang, CARD_WIDTH)
    names = names or {}

    def name_of(uid: int) -> str:
        return clean(names.get(uid) or "") or T(lang, "user", tail=str(uid)[-4:])

    left = _identity(c, a, display_name, guild_name, avatar)
    left = _talk(c, a, MARGIN, left + 34, LEFT_W)
    when = i18n.fmt_date(lang, generated or datetime.now())

    right = _timeline(c, a, RIGHT_X, 50, RIGHT_W)
    c.hairline(RIGHT_X, RIGHT_X + RIGHT_W, right)
    y = right + 34
    rhythm = _rhythm(c, a, RIGHT_X, y, SPLIT_W)
    rhythm = _partners(c, a, RIGHT_X, rhythm + 18, SPLIT_W, name_of)
    clock = _day(c, a, CLOCK_X, y, CLOCK_W)
    # Column rules between the three areas.
    bottom = max(left, rhythm, clock) + 10
    c.rect((RIGHT_X - GAP / 2, 50, RIGHT_X - GAP / 2 + 1, bottom), HAIRLINE)
    c.rect((CLOCK_X - GAP / 2, y, CLOCK_X - GAP / 2 + 1, bottom), HAIRLINE)
    c.text((MARGIN, bottom + 16), T(lang, "footer", when=when), "sans", 11.5, FAINT)
    return c.png(bottom + 44)


def _heading(c: Canvas, x: float, y: float, w: float, kicker: str, title: str, note: str | None = None) -> float:
    _eyebrow(c, x, y, kicker, ACCENT_SOFT, size=12)
    c.text((x, y + 18), title, "serif", 38, INK)
    if note:
        c.text((x + w, y + 48), c.fit(note, w * 0.45, "sans", 14, weight=500), "sans", 14, INK_2, weight=500, anchor="rs")
    return y + 78


def _identity(c: Canvas, a: Activity, display_name: str, guild_name: str, avatar: bytes | None) -> float:
    """Left column top: server and period, name, the big number and the
    three supporting figures."""
    lang = c.lang
    x, w = MARGIN, LEFT_W
    _avatar(c, avatar, display_name, x + w - 72, 34, 72)
    header = T(lang, "header", guild=c.fit(guild_name, 220, "sans", 12, weight=600), period=a.period.label, tz=a.tz)
    _eyebrow(c, x, 50, c.fit(header, w - 100, "sans", 12, weight=600), size=12)
    name = clean(display_name, "serif") or T(lang, "unknown")
    width = w - 90
    size, lines = c.fit_lines(name, width, "serif", range(96, 47, -4))
    y = 76
    for line in lines:
        c.text((x - size * 0.03, y), line, "serif", size, INK)
        y += size * 0.9
    y += size * 0.16
    c.text((x, y), T(lang, "activity"), "serif-italic", 40, ACCENT_SOFT)
    y += 78

    number = i18n.num(lang, a.count)
    size = 150
    while c.measure(number, "serif", size) > w and size > 90:
        size -= 8
    baseline = y + size * 0.74
    c.text((x - size * 0.03, baseline), number, "serif", size, INK, anchor="ls")
    per_day = a.count / max(a.active_days, 1)
    y = baseline + size * 0.2
    _eyebrow(c, x, y, T(lang, "messages"), INK_2, size=12)
    c.text((x, y + 50), T(lang, "per_day", n=i18n.num(lang, per_day, 1)), "serif", 34, INK, anchor="ls")
    c.text((x + c.measure(T(lang, "per_day", n=i18n.num(lang, per_day, 1)), "serif", 34) + 14, y + 47),
           T(lang, "per_day_note"), "sans", 13.5, MUTED, anchor="ls")
    y += 76
    day, count = a.busiest_day
    stats = [
        (i18n.num(lang, a.active_days), T(lang, "active_days", n=i18n.num(lang, a.span_days))),
        (i18n.num(lang, a.streak), T(lang, "day_streak")),
        (i18n.num(lang, count), T(lang, "busiest_day", date=i18n.fmt_date(lang, day))),
    ]
    for value, label in stats:
        c.text((x, y + 44), value, "serif", 46, INK, anchor="ls")
        _eyebrow(c, x + c.measure(value, "serif", 46) + 14, y + 38, label, MUTED, anchor="ls", size=11.5)
        y += 56
    return y


def _bucket_label(lang: str, start: datetime, unit: str) -> str:
    if unit == "quarter":
        return T(lang, "quarter", q=(start.month - 1) // 3 + 1, year=start.year)
    if unit == "month":
        return i18n.fmt_date(lang, start, "month")
    return i18n.fmt_date(lang, start, "day_month")


def _timeline(c: Canvas, a: Activity, x0: float, y: float, w: float) -> float:
    lang = c.lang
    x1 = x0 + w
    values = a.per_bucket
    n = len(values)
    note = None
    if n >= 6:
        third = max(n // 3, 1)
        recent, before = values[-third:].mean(), values[:-third].mean()
        if before > 0:
            change = (recent - before) / before
            arrow = "↑" if change > 0.05 else "↓" if change < -0.05 else "→"
            note = (
                T(lang, "latest_third", arrow=arrow, pct=i18n.pct(lang, abs(change)))
                if arrow != "→" else T(lang, "steady_lately")
            )
    y = _heading(c, x0, y, w, T(lang, "timeline"), T(lang, "per_unit", unit=T(lang, f"unit_{a.unit}")), note)
    height = 180
    base = y + 22 + height
    top = max(int(values.max()), 1)
    slot = w / max(n, 1)
    gap = 2 if slot > 6 else 1
    peak = int(np.argmax(values))
    for i, v in enumerate(values):
        c.column(x0 + i * slot, base, max(slot - gap, 1), v / top * height, ACCENT if i == peak else BAR_DIM)
    peak_x = x0 + peak * slot + (slot - gap) / 2
    label = f"{i18n.compact(lang, values[peak])} · {_bucket_label(lang, a.starts[peak], a.unit)}"
    anchor = "ms" if x0 + 80 < peak_x < x1 - 80 else ("ls" if peak_x <= x0 + 80 else "rs")
    c.text((peak_x, base - height - 8), label, "mono", 12, INK, anchor=anchor)
    for k, (s, e, mean) in enumerate(a.eras if len(a.eras) > 1 else []):
        ey = base - min(mean / top, 1) * height
        xa, xb = x0 + s * slot, x0 + e * slot - gap
        c.rect((xa, ey - 1.5, xb, ey + 1.5), ACCENT_SOFT, radius=1.5)
        if k:
            c.rect((xa - 1, base - height, xa, base), FAINT)
        text = T(lang, "per_unit_short", n=i18n.compact(lang, mean), unit=T(lang, f"short_{a.unit}"))
        tw = c.measure(text, "mono", 11.5)
        if xb - xa > tw + 16:
            # Label sits on a chip of the surface so bars never show through.
            lx = xa + 6
            c.rect((lx - 4, ey - 22, lx + tw + 4, ey - 5), SURFACE, radius=3)
            c.text((lx, ey - 8), text, "mono", 11.5, ACCENT_SOFT, anchor="ls")
    c.hairline(x0, x1, base)
    if a.unit in ("month", "quarter"):
        last = None
        for i, start in enumerate(a.starts):
            if start.year != last:
                c.text((x0 + i * slot, base + 8), str(start.year), "mono", 11, MUTED)
                last = start.year
    else:
        every = max(1, n // 10)
        for i in range(0, n, every):
            c.text((x0 + i * slot, base + 8), _bucket_label(lang, a.starts[i], a.unit), "mono", 11, MUTED)
    y = base + 32
    if len(a.eras) > 1:
        c.text((x0, y), T(lang, "eras_note"), "sans", 11.5, FAINT)
        y += 20
    return y + 14


def _rhythm(c: Canvas, a: Activity, x: float, y: float, w: float) -> float:
    lang = c.lang
    best = np.unravel_index(int(np.argmax(a.heat)), a.heat.shape)
    note = T(lang, "busiest_slot", day=i18n.weekday_name(lang, int(best[0])), hour=f"{best[1]:02d}")
    y = _heading(c, x, y, w, T(lang, "rhythm"), T(lang, "when_they_talk"), note)
    label_w = 44
    cell = (w - label_w) / 24
    gap = 3
    peak = max(int(a.heat.max()), 1)
    row_h = cell * 0.82
    for d in range(7):
        cy = y + d * row_h
        c.text((x, cy + row_h / 2), i18n.weekday_name(lang, d, True), "sans", 13, MUTED, anchor="lm")
        for h in range(24):
            value = a.heat[d, h] / peak
            color = _heat(math.sqrt(value)) if a.heat[d, h] else _heat(0.0)
            cx = x + label_w + h * cell
            c.rect((cx, cy, cx + cell - gap, cy + row_h - gap), "#%02x%02x%02x" % color, radius=3)
    grid_bottom = y + 7 * row_h
    for h in range(0, 24, 3):
        c.text((x + label_w + h * cell, grid_bottom + 6), f"{h:02d}", "mono", 11.5, MUTED)
    y2 = grid_bottom + 32
    height = 52
    top = max(int(a.hours.max()), 1)
    peak_hour = int(np.argmax(a.hours))
    for h in range(24):
        cx = x + label_w + h * cell
        c.column(cx, y2 + height, cell - gap, a.hours[h] / top * height, ACCENT if h == peak_hour else BAR_DIM)
    c.text((x, y2 + height), T(lang, "hour"), "sans", 13, MUTED, anchor="ls")
    weekday_totals = a.heat.sum(axis=1)
    share = weekday_totals / max(weekday_totals.sum(), 1)
    y = y2 + height + 26
    parts = [f"{i18n.weekday_name(lang, d, True)} {i18n.pct(lang, share[d])}" for d in range(7)]
    c.text((x + label_w, y), "   ".join(parts), "mono", 12, INK_2)
    return y + 22


def _day(c: Canvas, a: Activity, x: float, y: float, w: float) -> float:
    """A 24-hour clock of their day (bars) against the rest of the server
    (outline), with the parts of the day beneath it."""
    lang = c.lang
    y = _heading(c, x, y, w, T(lang, "their_day"), T(lang, "around_the_clock"))
    radius_out = min(150.0, (w - 60) / 2)
    radius_in = radius_out * 0.36
    cx, cy = x + w / 2, y + radius_out + 22
    mine = a.hours / max(a.hours.sum(), 1)
    server = a.server_hours / max(a.server_hours.sum(), 1)
    top = max(float(mine.max()), float(server.max()), 1e-9)
    draw = c.draw
    s = Canvas.s

    def ring(r: float, fill) -> None:
        draw.ellipse((s(cx - r), s(cy - r), s(cx + r), s(cy + r)), fill=fill)

    ring(radius_out, TRACK)
    peak = int(np.argmax(mine))
    for h in range(24):
        r = radius_in + (radius_out - radius_in) * mine[h] / top
        start = -90 + h * 15
        draw.pieslice((s(cx - r), s(cy - r), s(cx + r), s(cy + r)), start, start + 15, fill=ACCENT if h == peak else ACCENT_MID)
    for h in range(24):  # gaps between wedges
        angle = math.radians(-90 + h * 15)
        draw.line(
            [(s(cx), s(cy)), (s(cx + (radius_out + 2) * math.cos(angle)), s(cy + (radius_out + 2) * math.sin(angle)))],
            fill=SURFACE, width=s(2),
        )
    ring(radius_in, SURFACE)
    points = []
    for h in range(25):
        angle = math.radians(-90 + (h % 24) * 15 + 7.5)
        r = radius_in + (radius_out - radius_in) * server[h % 24] / top
        points.append((cx + r * math.cos(angle), cy + r * math.sin(angle)))
    c.line(points, INK, 1.5)
    for h in range(0, 24, 3):
        angle = math.radians(-90 + h * 15)
        c.text((cx + (radius_out + 15) * math.cos(angle), cy + (radius_out + 15) * math.sin(angle)), f"{h:02d}", "mono", 11, MUTED, anchor="mm")
    c.text((cx, cy - 4), f"{peak:02d}:00", "serif", 32, INK, anchor="ms")
    c.text((cx, cy + 16), T(lang, "peak"), "sans", 10, MUTED, weight=600, anchor="mm", tracking=1.6)
    ly = cy + radius_out + 34
    c.rect((x, ly - 5, x + 12, ly + 5), ACCENT_MID, radius=3)
    legend = T(lang, "their_hours")
    c.text((x + 18, ly), legend, "sans", 12, INK_2, anchor="lm")
    lx = x + 18 + c.measure(legend, "sans", 12) + 20
    c.rect((lx, ly - 1, lx + 16, ly + 1), INK)
    c.text((lx + 22, ly), T(lang, "rest_of_server"), "sans", 12, INK_2, anchor="lm")

    # Parts of the day as a 2 x 2 grid of large shares.
    py = ly + 30
    cell_w = (w - 24) / 2
    for i, (name, h0, h1) in enumerate(DAYPARTS):
        share = float(mine[h0:h1].sum())
        theirs = float(server[h0:h1].sum())
        ratio = share / theirs if theirs else 0.0
        gx = x + (i % 2) * (cell_w + 24)
        gy = py + (i // 2) * 92
        _eyebrow(c, gx, gy, f"{T(lang, name)}  {h0:02d}–{h1 % 24:02d}", INK_2, size=11)
        c.text((gx, gy + 58), i18n.pct(lang, share), "serif", 50, INK, anchor="ls")
        note = T(lang, "vs_server", ratio=i18n.num(lang, ratio, 1)) if abs(ratio - 1) >= 0.1 else T(lang, "same_as_server")
        c.text((gx, gy + 78), c.fit(note, cell_w, "sans", 12.5, weight=500), "sans", 12.5,
               ACCENT_SOFT if ratio >= 1.1 else MUTED, weight=500, anchor="ls")
    return py + 2 * 92


def _talk(c: Canvas, a: Activity, x: float, y: float, w: float) -> float:
    """Conversation habits as a 3 x 2 grid of figures."""
    lang = c.lang
    c.hairline(x, x + w, y - 18)
    y = _heading(c, x, y, w, T(lang, "conversation"), T(lang, "how_they_talk"))
    stats = []
    if a.reply_latency_s is not None:
        stats.append((i18n.duration(lang, a.reply_latency_s), T(lang, "median_reply")))
    stats += [
        (i18n.pct(lang, a.starter_rate, 1), T(lang, "starts")),
        (i18n.pct(lang, a.closer_rate, 1), T(lang, "last_word")),
        (i18n.num(lang, a.run_length, 2), T(lang, "per_turn")),
        (i18n.signed(lang, a.burstiness), T(lang, "burstiness")),
        (
            T(lang, "session_msgs", n=i18n.num(lang, a.session_median_msgs)),
            T(lang, "session", d=i18n.duration(lang, a.session_median_minutes * 60)),
        ),
    ]
    col_w = w / 3
    for i, (value, label) in enumerate(stats[:6]):
        cx = x + (i % 3) * col_w
        cy = y + (i // 3) * 76
        c.text((cx, cy + 34), value, "serif", 40, INK, anchor="ls")
        c.text((cx, cy + 56), c.fit(label, col_w - 10, "sans", 12.5), "sans", 12.5, MUTED, anchor="ls")
    y += 2 * 76 + 6
    if a.longest_session:
        start, msgs, minutes = a.longest_session
        text = T(lang, "longest", n=i18n.num(lang, msgs), d=i18n.duration(lang, minutes * 60), date=i18n.fmt_date(lang, start))
        for line in c.wrap(text, w, "sans", 13.5, max_lines=2):
            c.text((x, y + 12), line, "sans", 13.5, INK_2, anchor="ls")
            y += 20
    for line in c.wrap(T(lang, "burst_note"), w, "sans", 11.5, max_lines=2):
        c.text((x, y + 12), line, "sans", 11.5, FAINT, anchor="ls")
        y += 17
    return y + 10


def _partners(c: Canvas, a: Activity, x: float, y: float, w: float, name_of) -> float:
    lang = c.lang
    if not a.partners:
        return y
    _eyebrow(c, x, y, T(lang, "talks_with"))
    c.text((x + w, y), T(lang, "lift"), "sans", 12, MUTED, anchor="ra")
    y += 28
    top = max(p.count for p in a.partners)
    name_w = 190
    for p in a.partners:
        mid = y + 11
        c.text((x, mid), c.fit(name_of(p.user_id), name_w - 10, "sans", 16, weight=500), "sans", 16, INK, weight=500, anchor="lm")
        bx = x + name_w
        bw = w - name_w - 120
        c.rect((bx, mid - 5, bx + bw, mid + 5), TRACK, radius=5)
        c.bar(bx, mid - 5, max(bw * p.count / top, 4), 10, ACCENT)
        c.text((bx + bw + 12, mid), i18n.compact(lang, p.count), "mono", 12.5, INK_2, anchor="lm")
        c.text((x + w, mid), "×" + i18n.num(lang, p.lift, 1), "mono", 12.5, INK if p.lift >= 1.2 else MUTED, anchor="rm")
        y += 32
    c.text((x, y + 10), c.fit(T(lang, "lift_note"), w, "sans", 11.5), "sans", 11.5, FAINT, anchor="ls")
    return y + 24
