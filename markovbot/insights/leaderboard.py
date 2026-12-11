"""/leaderboard: the people with the most messages in a server or one of
its channels over a period, with each one's running total over time."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np

from ..mirror import Snapshot, to_micros
from .data import Buckets, local_micros, make_buckets, scope_mask
from .periods import Period

TOP = 10
POINTS = 160  # samples along each line


@dataclass
class Board:
    total: int  # messages in scope
    people: int  # people who wrote them
    leaders: list[tuple[int, int]]  # (user id, messages), most first
    lines: list[np.ndarray]  # running totals at POINTS evenly spaced times
    start: int  # local micros of the first sample
    end: int  # local micros of the last sample
    buckets: Buckets  # calendar buckets over the range, for axis labels


def _local(value: datetime, tz: str) -> int:
    aware = value.replace(tzinfo=timezone.utc).astimezone(ZoneInfo(tz))
    return to_micros(aware.replace(tzinfo=None))


def compute(
    snap: Snapshot, guild_id: int, channel_id: int | None, period: Period, tz: str, now: datetime | None = None
) -> Board | None:
    mask = scope_mask(snap, guild_id, period)
    if channel_id is not None:
        mask &= snap.channel_id == channel_id
    rows = np.flatnonzero(mask)
    if len(rows) == 0:
        return None
    users = snap.user_id[rows]
    local = local_micros(snap.time[rows], tz)
    ids, counts = np.unique(users, return_counts=True)
    order = np.lexsort((ids, -counts))[:TOP]

    # The lines run over the period, cut at the present; an open-ended
    # side ends at the first or last message.
    current = _local((now or datetime.now(timezone.utc)).replace(tzinfo=None), tz)
    start = _local(period.start, tz) if period.start is not None else int(local.min())
    end = _local(period.end, tz) if period.end is not None else int(local.max()) + 1
    end = max(min(end, current), int(local.max()) + 1)
    start = min(start, int(local.min()))
    samples = np.linspace(start, end, POINTS)

    lines = []
    for i in order:
        times = np.sort(local[users == ids[i]])
        lines.append(np.searchsorted(times, samples, side="right").astype(np.int64))
    return Board(
        total=len(rows),
        people=len(ids),
        leaders=[(int(ids[i]), int(counts[i])) for i in order],
        lines=lines,
        start=start,
        end=end,
        buckets=make_buckets(local, period, tz),
    )


def ticks(board: Board, label, most: int = 7) -> list[tuple[float, str]]:
    """Axis labels at calendar bucket starts inside the range, at most
    ``most`` of them, as (position 0..1, label). ``label(start, unit,
    with_year)`` names one."""
    span = max(board.end - board.start, 1)
    inside = [
        (int(edge), start)
        for edge, start in zip(board.buckets.edges[:-1], board.buckets.starts)
        if board.start <= edge <= board.end
    ]
    if not inside:
        return []
    every = max(1, -(-len(inside) // most))
    shown = inside[::every]
    out = []
    for i, (edge, start) in enumerate(shown):
        # The year on the first label and wherever it changes.
        new_year = i == 0 or start.year != shown[i - 1][1].year
        out.append(((edge - board.start) / span, label(start, board.buckets.unit, new_year)))
    return out
