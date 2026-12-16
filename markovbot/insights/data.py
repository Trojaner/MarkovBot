"""Computations behind the insight commands, all over a mirror snapshot
(no database round trips). Times are stored as UTC microseconds; display
bucketing uses the configured time zone (per-day offsets, so DST is
honored to the day)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache
from zoneinfo import ZoneInfo

import numpy as np

from ..mirror import STATE_EMBEDDED, Snapshot, to_micros
from .periods import Period

MICROS_PER_DAY = 86_400_000_000
MICROS_PER_HOUR = 3_600_000_000
EPOCH = datetime(1970, 1, 1)


def scope_mask(
    snap: Snapshot,
    guild_id: int,
    period: Period,
    *,
    user_id: int | None = None,
    usable: bool = False,
    embedded: bool = False,
    include_duplicates: bool = True,
    subject: int | None = None,
    bots: bool = False,
) -> np.ndarray:
    """``subject``: whom a command is about when it needs everyone's
    messages; a bot's are left out unless it is the subject or
    ``user_id``, or all ``bots`` are wanted."""
    mask = (snap.guild_id == guild_id) & snap.visible(user_id, subject, bots=bots)
    if user_id is not None:
        mask &= snap.user_id == user_id
    if period.start is not None:
        mask &= snap.time >= to_micros(period.start)
    if period.end is not None:
        mask &= snap.time < to_micros(period.end)
    if usable:
        mask &= snap.usable
    if embedded:
        mask &= snap.state == STATE_EMBEDDED
    if not include_duplicates:
        mask &= ~snap.duplicate
    return mask


@lru_cache(maxsize=16)
def _day_offsets(tz: str, first_day: int, last_day: int) -> np.ndarray:
    zone = ZoneInfo(tz)
    offsets = np.empty(last_day - first_day + 1, dtype=np.int64)
    for i in range(len(offsets)):
        moment = datetime(1970, 1, 1, 12, tzinfo=timezone.utc) + timedelta(days=first_day + i)
        offsets[i] = int(zone.utcoffset(moment.replace(tzinfo=None)).total_seconds()) * 1_000_000
    return offsets


def local_micros(times: np.ndarray, tz: str) -> np.ndarray:
    """UTC microseconds shifted to local wall-clock microseconds."""
    if len(times) == 0 or tz == "UTC":
        return times.copy()
    days = times // MICROS_PER_DAY
    first, last = int(days.min()), int(days.max())
    return times + _day_offsets(tz, first, last)[days - first]


def local_day(micros: int) -> date:
    return (EPOCH + timedelta(microseconds=int(micros))).date()


@dataclass
class Buckets:
    edges: np.ndarray  # local micros, len n+1
    starts: list[datetime]  # local wall-clock bucket starts
    unit: str  # day | week | month


def make_buckets(local_times: np.ndarray, period: Period, tz: str) -> Buckets:
    """Day, week or month buckets spanning the period (or the data)."""
    if len(local_times) == 0:
        return Buckets(np.zeros(1, dtype=np.int64), [], "day")
    zone = ZoneInfo(tz)

    def local_of(value: datetime | None, fallback: int) -> int:
        if value is None:
            return fallback
        aware = value.replace(tzinfo=timezone.utc).astimezone(zone)
        return to_micros(aware.replace(tzinfo=None))

    low = local_of(period.start, int(local_times.min()))
    high = local_of(period.end, int(local_times.max()) + 1)
    first, last = local_day(low), local_day(high - 1)
    span = (last - first).days + 1
    starts: list[date] = []
    if span <= 62:
        unit = "day"
        starts = [first + timedelta(days=i) for i in range(span + 1)]
    elif span <= 370:
        unit = "week"
        day = first - timedelta(days=first.weekday())
        while day <= last + timedelta(days=7):
            starts.append(day)
            day += timedelta(days=7)
    elif span > 4 * 366:
        unit = "quarter"
        day = first.replace(month=(first.month - 1) // 3 * 3 + 1, day=1)
        while day <= last + timedelta(days=92):
            starts.append(day)
            month = day.month + 3
            day = date(day.year + (month > 12), (month - 1) % 12 + 1, 1)
    else:
        unit = "month"
        day = first.replace(day=1)
        while day <= last + timedelta(days=31):
            starts.append(day)
            day = (day + timedelta(days=32)).replace(day=1)
    edges = np.array(
        [to_micros(datetime(d.year, d.month, d.day)) for d in starts], dtype=np.int64
    )
    # Drop trailing buckets that start after the range.
    while len(edges) > 2 and edges[-2] > high:
        edges = edges[:-1]
        starts = starts[:-1]
    return Buckets(edges, [datetime(d.year, d.month, d.day) for d in starts[:-1]], unit)


def bucket_counts(local_times: np.ndarray, buckets: Buckets, weights=None) -> np.ndarray:
    counts, _ = np.histogram(local_times, bins=buckets.edges, weights=weights)
    return counts


def longest_streak(days: np.ndarray) -> int:
    """Longest run of consecutive days in a set of day numbers."""
    if len(days) == 0:
        return 0
    days = np.unique(days)
    breaks = np.flatnonzero(np.diff(days) != 1)
    bounds = np.concatenate(([-1], breaks, [len(days) - 1]))
    return int(np.diff(bounds).max())


def distinctive_words(
    corpus,
    rows: np.ndarray,
    background: np.ndarray,
    stopwords: frozenset[str],
    *,
    limit: int = 8,
    min_count: int = 5,
) -> list[tuple[str, int]]:
    """Words a group uses far more than the background, by log-odds with
    an informative Dirichlet prior (Monroe et al.) over per-message
    document frequencies; one message repeating a word counts once."""
    if len(rows) == 0:
        return []
    ids, counts = corpus.word_frequencies(rows.astype(np.uint32).tolist())
    bg_ids, bg_counts = corpus.word_frequencies(background.astype(np.uint32).tolist())
    if not ids:
        return []
    ids = np.asarray(ids, dtype=np.int64)
    counts = np.asarray(counts, dtype=np.float64)
    order = np.argsort(bg_ids)
    bg_ids = np.asarray(bg_ids, dtype=np.int64)[order]
    bg_counts = np.asarray(bg_counts, dtype=np.float64)[order]
    pos = np.minimum(np.searchsorted(bg_ids, ids), len(bg_ids) - 1)
    bg = np.where(bg_ids[pos] == ids, bg_counts[pos], 0.0)
    n_group, n_bg = float(len(rows)), float(len(background))
    prior = (bg + 1.0) / (n_bg + 1.0) * 10.0  # pseudo-counts from background
    a0 = prior.sum() or 1.0
    group_rest = np.maximum(bg - counts, 0.0)  # background without the group
    rest_n = max(n_bg - n_group, 1.0)
    delta = np.log((counts + prior) / (n_group + a0 - counts - prior + 1e-9)) - np.log(
        (group_rest + prior) / (rest_n + a0 - group_rest - prior + 1e-9)
    )
    variance = 1.0 / (counts + prior) + 1.0 / (group_rest + prior)
    z = delta / np.sqrt(variance)
    eligible = np.flatnonzero(counts >= min_count)
    if len(eligible) == 0:
        return []
    ranked = eligible[np.argsort(-z[eligible])]
    words = corpus.words(ids[ranked[: limit * 4]].astype(np.uint32).tolist())
    result = []
    for word, index in zip(words, ranked[: limit * 4]):
        if (
            len(word) < 2
            or word in stopwords
            or word.startswith("<")  # mentions, channel links, custom emoji
            or not any(ch.isalpha() for ch in word)
            or z[index] <= 2
        ):
            continue
        result.append((word, int(counts[index])))
        if len(result) == limit:
            break
    return result


def similarities(snap: Snapshot, rows: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Cosine similarity of each row's embedding to ``query``, chunked."""
    from ..mirror import SCAN_CHUNK_ROWS

    query = np.asarray(query, dtype=np.float32)
    query = query / max(float(np.linalg.norm(query)), 1e-12)
    out = np.empty(len(rows), dtype=np.float32)
    for start in range(0, len(rows), SCAN_CHUNK_ROWS):
        chunk = rows[start : start + SCAN_CHUNK_ROWS]
        vectors = np.asarray(snap.embeddings[chunk], dtype=np.float32)
        norms = np.maximum(np.linalg.norm(vectors, axis=1), 1e-12)
        out[start : start + len(chunk)] = (vectors @ query) / norms
    return out


TOPIC_FLOOR = 0.855
TOPIC_QUANTILE = 0.995
TOPIC_MARGIN = 0.015
LEXICAL_FLOOR = 0.78
MIN_TOPIC_WORD = 4


def topic_threshold(sims: np.ndarray) -> float:
    """The semantic cut for a query: short chat scores high against
    everything, so it sits above the query's own baseline."""
    if len(sims) == 0:
        return TOPIC_FLOOR
    return max(TOPIC_FLOOR, float(np.quantile(sims, TOPIC_QUANTILE)) + TOPIC_MARGIN)


def on_topic(
    corpus,
    rows: np.ndarray,
    sims: np.ndarray,
    topic: str,
    threshold: float | None = None,
    *,
    all_words: bool = False,
) -> np.ndarray:
    """Which rows are about ``topic``: semantically close beyond the
    query's own baseline (short chat scores high against everything, so
    the cut is max(floor, 99.5th percentile + margin)), or mentioning a
    topic word (prefix match, so inflected forms count) while not being
    unrelated to it. ``threshold`` replaces the semantic cut;
    ``all_words`` requires every topic word instead of any."""
    if len(rows) == 0:
        return np.zeros(0, dtype=bool)
    if threshold is None:
        threshold = topic_threshold(sims)
    mask = sims >= threshold
    words = [w for w in topic.split() if len(w) >= MIN_TOPIC_WORD]
    if words:
        ids = rows.astype(np.uint32).tolist()
        groups = [[w] for w in words] if all_words else [words]
        lexical = np.ones(len(rows), dtype=bool)
        for group in groups:
            lexical &= np.asarray(corpus.rows_matching_prefixes(ids, group), dtype=bool)
        mask |= lexical & (sims >= LEXICAL_FLOOR)
    return mask


def assign_clusters(
    snap: Snapshot, rows: np.ndarray, centers: np.ndarray
) -> np.ndarray:
    """Nearest cluster center (Euclidean, as k-means) for each row."""
    from ..mirror import SCAN_CHUNK_ROWS

    centers = np.asarray(centers, dtype=np.float32)
    center_sq = (centers**2).sum(axis=1)
    out = np.empty(len(rows), dtype=np.int64)
    for start in range(0, len(rows), SCAN_CHUNK_ROWS):
        chunk = rows[start : start + SCAN_CHUNK_ROWS]
        vectors = np.asarray(snap.embeddings[chunk], dtype=np.float32)
        distances = center_sq[None, :] - 2.0 * (vectors @ centers.T)
        out[start : start + len(chunk)] = distances.argmin(axis=1)
    return out
