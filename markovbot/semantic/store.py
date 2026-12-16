"""Semantic data access.

Reads (search, sampling, style centroids, counts) run against the local
mirror: exact cosine scans over the memory-mapped float16 embeddings,
with no Postgres round trips. Writes go to Postgres in one transaction
per batch (COPY into a staging table, then one INSERT) and are applied
to the mirror after commit."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Sequence

import asyncpg
import numpy as np

from ..i18n import Strings
from ..mirror import (
    SCAN_CHUNK_ROWS,
    STATE_EMBEDDED,
    STATE_SKIPPED,
    Snapshot,
    from_micros,
    to_micros,
)
from .stylometry import (
    AltIndex,
    Attribution,
    SharedHabit,
    build_alt_index,
    build_attribution,
    similar_messages,
)

if TYPE_CHECKING:
    from datetime import datetime

    from ..config import Config
    from ..db import Database
    from ..mirror import Mirror

MIN_STYLE_MESSAGES = 30
# Style models (stylometry.py) are rebuilt once a server's message count
# has grown this much, or once they are this old and anything changed.
STYLE_REBUILD_GROWTH = 0.10
STYLE_REBUILD_AGE = 6 * 3600.0
STYLE_RETRY_AFTER = 600.0  # after a failed build

T = Strings({
    "warming_up": (
        "The local semantic index is still being built — try again in a few minutes.",
        "Yerel anlamsal dizin hâlâ hazırlanıyor — birkaç dakika sonra tekrar dene.",
    ),
    "warming_up_progress": (
        "The local semantic index is still being built ({progress})"
        " — try again in a few minutes.",
        "Yerel anlamsal dizin hâlâ hazırlanıyor ({progress})"
        " — birkaç dakika sonra tekrar dene.",
    ),
    "stage_messages": ("messages", "mesajlar"),
    "stage_embeddings": ("embeddings", "vektörler"),
})

_STAGING_SQL = (
    "BEGIN;"
    " CREATE TEMP TABLE IF NOT EXISTS embed_staging ("
    " message_id int8, guild_id int8, user_id int8, channel_id int8,"
    " embedding halfvec(384), content_hash text, skipped boolean,"
    " duplicate_of int8) ON COMMIT DELETE ROWS"
)
_STAGING_COLUMNS = (
    "message_id",
    "guild_id",
    "user_id",
    "channel_id",
    "embedding",
    "content_hash",
    "skipped",
    "duplicate_of",
)
_INSERT_SQL = (
    "INSERT INTO message_embeddings (message_id, guild_id, user_id,"
    " channel_id, embedding, content_hash, skipped, duplicate_of)"
    " SELECT message_id, guild_id, user_id, channel_id, embedding,"
    " content_hash, skipped, duplicate_of FROM embed_staging"
    " ON CONFLICT (message_id) DO UPDATE SET"
    " embedding = excluded.embedding, content_hash = excluded.content_hash,"
    " skipped = excluded.skipped, duplicate_of = excluded.duplicate_of,"
    " embedded_at = now();"
    " COMMIT"
)


async def register_codec(conn: asyncpg.Connection) -> None:
    from pgvector.asyncpg import register_vector

    await register_vector(conn)


@dataclass
class Centroids:
    version: int
    user_ids: np.ndarray
    counts: np.ndarray
    matrix: np.ndarray  # float32, one row per user


@dataclass
class AltEvidence:
    """Why two users look like the same person, for /altdetector user."""

    signals: dict  # signal -> (z-score, share of pairs less alike)
    habits: list[SharedHabit]
    words: list[str]
    examples: list[tuple[str, str, float]]  # (text_a, text_b, similarity)
    spans: tuple[tuple["datetime", "datetime"], tuple["datetime", "datetime"]]
    hours: tuple[np.ndarray, np.ndarray]  # share of messages per hour, display timezone
    channels: list[tuple[int, float, float]]  # shared channels: each user's share there


# Messages per user searched for similar examples (the most recent).
EVIDENCE_RECENT = 1500
SHARED_CHANNEL_SHARE = 0.05


@dataclass
class StyleModels:
    attribution: Attribution | None  # None: fewer than two profiled users
    alts: AltIndex | None  # None: fewer than three profiled users
    rows: int  # messages the models were built from
    built_at: float  # time.monotonic()


def _utc_offset_seconds(zone: str) -> int:
    """The display timezone's current UTC offset (hour histograms shift
    by it; DST changes within the history are ignored)."""
    from datetime import datetime as _datetime
    from zoneinfo import ZoneInfo

    try:
        offset = _datetime.now(ZoneInfo(zone)).utcoffset()
    except Exception:
        return 0
    return int(offset.total_seconds()) if offset else 0


def _round_half(vec) -> np.ndarray:
    """Queries were compared as halfvec in Postgres; keep that rounding."""
    return np.asarray(vec, dtype=np.float32).astype(np.float16).astype(np.float32)


def _scan(
    snap: Snapshot,
    candidates: np.ndarray,
    query: np.ndarray,
    *,
    top: int | None = None,
    threshold: float | None = None,
):
    """Cosine similarity of ``query`` to each candidate row, in chunks so
    only one slice of the float16 matrix is converted at a time. Returns
    the best ``top`` (indices, similarities) sorted, or the count of rows
    at or above ``threshold``."""
    query = query / max(float(np.linalg.norm(query)), 1e-12)
    best_idx = np.empty(0, dtype=np.int64)
    best_sim = np.empty(0, dtype=np.float32)
    count = 0
    for start in range(0, len(candidates), SCAN_CHUNK_ROWS):
        chunk = candidates[start : start + SCAN_CHUNK_ROWS]
        vectors = np.asarray(snap.embeddings[chunk], dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1)
        sims = (vectors @ query) / np.maximum(norms, 1e-12)
        if threshold is not None:
            count += int((sims >= threshold).sum())
        if top is not None:
            best_idx = np.concatenate([best_idx, chunk])
            best_sim = np.concatenate([best_sim, sims])
            if len(best_sim) > top:
                keep = np.argpartition(-best_sim, top - 1)[:top]
                best_idx, best_sim = best_idx[keep], best_sim[keep]
    if top is None:
        return count
    order = np.argsort(-best_sim, kind="stable")
    return best_idx[order], best_sim[order]


def _style_key(guild_id: int, bot_id: int | None) -> Any:
    return guild_id if bot_id is None else (guild_id, bot_id)


class SemanticStore:
    def __init__(self, db: "Database", config: "Config", mirror: "Mirror") -> None:
        self._db = db
        self._config = config
        self._mirror = mirror
        self.available = False
        self._ignored = np.array(
            sorted(int(user_id) for user_id in config.semantic_ignored_user_ids),
            dtype=np.int64,
        )
        self._centroids: dict[int, Centroids] = {}
        self._centroid_locks: dict[int, asyncio.Lock] = {}
        self._style: dict[Any, StyleModels] = {}
        self._style_tasks: dict[Any, asyncio.Task] = {}
        self._style_failed: dict[Any, float] = {}
        # Builds run one at a time: training is CPU and memory heavy.
        self._style_build_lock = asyncio.Lock()

    @property
    def ready(self) -> bool:
        """Semantic reads need the embeddings mirrored locally."""
        return self.available and self._mirror.embeddings_ready.is_set()

    def warming_up_notice(self, lang: str = "en") -> str:
        progress = self._mirror.progress
        if progress:
            # The mirror reports "<stage> <done>/<total>".
            stage, _, counts = progress.partition(" ")
            key = f"stage_{stage}"
            if key in T.table:
                progress = f"{T(lang, key)} {counts}".strip()
            return T(lang, "warming_up_progress", progress=progress)
        return T(lang, "warming_up")

    async def ensure_schema(self, verbose: bool = True) -> bool:
        """pgvector must be usable; the tables themselves are created by
        ``Database.migrate``."""
        pool = await self._db.pool()
        try:
            await pool.fetchval("SELECT NULL::halfvec(384)")
        except asyncpg.PostgresError as exc:
            if verbose:
                print(
                    f"Semantic features disabled: pgvector unavailable ({exc})."
                    " Run as a superuser: CREATE EXTENSION IF NOT EXISTS vector;"
                )
            self.available = False
            return False
        await self._db.set_connection_init(register_codec)
        self.available = True
        return True

    # -------------------------------------------------------------- masks

    def _filter(
        self,
        snap: Snapshot,
        guild_id: int,
        *,
        user_id: int | None = None,
        channel_id: int | None = None,
        since: "datetime | None" = None,
        skip_ignored: bool = True,
        subject: int | None = None,
    ) -> np.ndarray:
        mask = (
            (snap.guild_id == guild_id)
            & (snap.state == STATE_EMBEDDED)
            & ~snap.duplicate
            & snap.visible(user_id, subject)
        )
        if user_id is not None:
            mask &= snap.user_id == user_id
        elif skip_ignored and len(self._ignored):
            mask &= ~np.isin(snap.user_id, self._ignored)
        if channel_id is not None:
            mask &= snap.channel_id == channel_id
        if since is not None:
            mask &= snap.time >= to_micros(since)
        return np.flatnonzero(mask)

    # -------------------------------------------------------------- reads

    async def search(
        self,
        guild_id: int,
        query_vec,
        *,
        user_id: int | None = None,
        channel_id: int | None = None,
        limit: int = 8,
    ) -> list[tuple[int, int, int, str, "datetime", float]]:
        snap = self._mirror.snapshot()

        def run():
            candidates = self._filter(
                snap, guild_id, user_id=user_id, channel_id=channel_id
            )
            if len(candidates) == 0:
                return []
            indices, sims = _scan(snap, candidates, _round_half(query_vec), top=limit)
            contents = self._mirror.contents(indices)
            return [
                (
                    int(snap.message_id[i]),
                    int(snap.channel_id[i]),
                    int(snap.user_id[i]),
                    content,
                    from_micros(snap.time[i]),
                    float(sim),
                )
                for i, sim, content in zip(indices, sims, contents)
            ]

        return await asyncio.to_thread(run)

    async def user_topic_messages(
        self, guild_id: int, user_id: int, query_vec, limit: int = 1500
    ) -> list[tuple[str, float]]:
        snap = self._mirror.snapshot()

        def run():
            candidates = self._filter(snap, guild_id, user_id=user_id)
            if len(candidates) == 0:
                return []
            indices, sims = _scan(snap, candidates, _round_half(query_vec), top=limit)
            contents = self._mirror.contents(indices)
            return [(content, float(sim)) for content, sim in zip(contents, sims)]

        return await asyncio.to_thread(run)

    async def user_topic_count(
        self, guild_id: int, user_id: int, query_vec, min_similarity: float
    ) -> int:
        snap = self._mirror.snapshot()

        def run():
            candidates = self._filter(snap, guild_id, user_id=user_id)
            if len(candidates) == 0:
                return 0
            return _scan(
                snap, candidates, _round_half(query_vec), threshold=min_similarity
            )

        return await asyncio.to_thread(run)

    async def sample_embeddings(
        self,
        guild_id: int,
        *,
        user_id: int | None = None,
        channel_id: int | None = None,
        since: "datetime | None" = None,
        limit: int = 20000,
        with_content: bool = True,
    ) -> tuple[list[str], np.ndarray]:
        """A uniform random sample: (contents, float32 matrix)."""
        snap = self._mirror.snapshot()

        def run():
            candidates = self._filter(
                snap, guild_id, user_id=user_id, channel_id=channel_id, since=since
            )
            if len(candidates) > limit:
                rng = np.random.default_rng()
                candidates = np.sort(rng.choice(candidates, limit, replace=False))
            matrix = np.asarray(snap.embeddings[candidates], dtype=np.float32)
            contents = self._mirror.contents(candidates) if with_content else []
            return contents, matrix

        return await asyncio.to_thread(run)

    async def counts(self, guild_id: int | None = None) -> tuple[int, int, int]:
        snap = self._mirror.snapshot()
        mask = snap.visible(bots=True)
        if guild_id is not None:
            mask &= snap.guild_id == guild_id
        state = snap.state[mask]
        return (
            int((state == STATE_EMBEDDED).sum()),
            int((state == STATE_SKIPPED).sum()),
            int(snap.duplicate[mask].sum()),
        )

    async def embedded_count(self, guild_id: int) -> int:
        snap = self._mirror.snapshot()
        return int(
            (
                (snap.guild_id == guild_id)
                & (snap.state == STATE_EMBEDDED)
                & snap.visible()
            ).sum()
        )

    async def user_counts(self, guild_id: int, user_id: int) -> tuple[int, int, int]:
        """(imported messages, embedded, duplicates) for one user."""
        snap = self._mirror.snapshot()
        mask = (snap.guild_id == guild_id) & (snap.user_id == user_id) & snap.visible(user_id)
        return (
            int(mask.sum()),
            int((snap.state[mask] == STATE_EMBEDDED).sum()),
            int(snap.duplicate[mask].sum()),
        )

    # ---------------------------------------------------------- centroids

    def _compute_centroids(self, snap: Snapshot, guild_id: int) -> Centroids:
        """Mean embedding per user over non-duplicate messages, for users
        with at least MIN_STYLE_MESSAGES of them. Rows are read in file
        order and summed per user as a sparse (users x rows) product."""
        from scipy.sparse import csr_matrix

        rows = self._filter(snap, guild_id, skip_ignored=False)  # ascending
        unique, group, counts = np.unique(
            snap.user_id[rows], return_inverse=True, return_counts=True
        )
        sums = np.zeros((len(unique), snap.embeddings.shape[1]), dtype=np.float64)
        for start in range(0, len(rows), SCAN_CHUNK_ROWS):
            idx = rows[start : start + SCAN_CHUNK_ROWS]
            vectors = np.asarray(snap.embeddings[idx], dtype=np.float32)
            members = csr_matrix(
                (
                    np.ones(len(idx), dtype=np.float32),
                    (group[start : start + len(idx)], np.arange(len(idx))),
                ),
                shape=(len(unique), len(idx)),
            )
            sums += members @ vectors
        keep = counts >= MIN_STYLE_MESSAGES
        means = (sums[keep] / counts[keep, None]).astype(np.float32)
        return Centroids(
            version=self._mirror.embedding_version,
            user_ids=unique[keep],
            counts=counts[keep],
            matrix=means,
        )

    async def centroids(self, guild_id: int, *, refresh: bool = False) -> Centroids:
        lock = self._centroid_locks.setdefault(guild_id, asyncio.Lock())
        async with lock:
            cached = self._centroids.get(guild_id)
            if cached is not None and not refresh and cached.version == self._mirror.embedding_version:
                return cached
            snap = self._mirror.snapshot()
            result = await asyncio.to_thread(self._compute_centroids, snap, guild_id)
            self._centroids[guild_id] = result
            return result

    async def refresh_centroids(self, guild_id: int) -> int:
        """Recompute a guild's style centroids locally and persist them to
        the user_style table; returns the number of profiles."""
        result = await self.centroids(guild_id, refresh=True)
        if len(result.user_ids) == 0:
            return 0
        pool = await self._db.pool()
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.executemany(
                    "INSERT INTO user_style (guild_id, user_id, centroid,"
                    " message_count, updated) VALUES ($1, $2, $3, $4, now())"
                    " ON CONFLICT (guild_id, user_id) DO UPDATE SET"
                    " centroid = excluded.centroid,"
                    " message_count = excluded.message_count,"
                    " updated = excluded.updated",
                    [
                        (guild_id, int(user), vector, int(count))
                        for user, vector, count in zip(
                            result.user_ids, result.matrix, result.counts
                        )
                    ],
                )
        return len(result.user_ids)

    def _visible(self, result: Centroids, keep_user: int | None = None) -> np.ndarray:
        if len(self._ignored) == 0:
            return np.ones(len(result.user_ids), dtype=bool)
        visible = ~np.isin(result.user_ids, self._ignored)
        if keep_user is not None:
            visible |= result.user_ids == keep_user
        return visible

    async def top_style_matches(
        self,
        guild_id: int,
        vec,
        *,
        limit: int = 3,
        exclude_user_id: int | None = None,
    ) -> list[tuple[int, float, int]]:
        """Rank users by cosine similarity of mean-centered centroids.

        Raw centroids all point near the guild-wide average direction
        (everyone chats on the same platform in the same languages), so
        raw cosines compress to ~1.0 and every match reads "100%".
        Subtracting the guild mean compares each user's deviation from
        the average style instead, which spreads the scores and makes
        the ranking reflect actual stylistic affinity."""
        result = await self.centroids(guild_id)
        visible = self._visible(result)
        user_ids = result.user_ids[visible]
        if len(user_ids) == 0:
            return []
        counts = result.counts[visible]
        matrix = result.matrix[visible]
        query = np.asarray(vec, dtype=np.float32)
        if len(user_ids) >= 3:
            mean = matrix.mean(axis=0)
            matrix = matrix - mean
            query = query - mean
        norms = np.linalg.norm(matrix, axis=1) * np.linalg.norm(query)
        similarities = (matrix @ query) / np.maximum(norms, 1e-9)
        ranked = sorted(
            (
                (int(user_ids[i]), float(similarities[i]), int(counts[i]))
                for i in range(len(user_ids))
                if user_ids[i] != exclude_user_id
            ),
            key=lambda item: item[1],
            reverse=True,
        )
        return ranked[:limit]

    # -------------------------------------------------------- style models

    def _build_style(self, snap: Snapshot, guild_id: int, bot_id: int | None = None) -> StyleModels:
        rows = self._filter(snap, guild_id, subject=bot_id)  # ignored users never appear
        texts = self._mirror.contents(rows)
        user_ids = snap.user_id[rows]
        alts = build_alt_index(
            user_ids, texts, snap.embeddings,
            min_messages=MIN_STYLE_MESSAGES, embedding_rows=rows,
        )
        attribution = None if bot_id is not None else build_attribution(
            user_ids, texts, min_messages=MIN_STYLE_MESSAGES
        )
        return StyleModels(attribution, alts, len(rows), time.monotonic())

    def _style_stale(
        self, guild_id: int, models: StyleModels | None, bot_id: int | None = None
    ) -> bool:
        failed = self._style_failed.get(_style_key(guild_id, bot_id))
        if failed is not None and time.monotonic() - failed < STYLE_RETRY_AFTER:
            return False
        if models is None:
            return True
        rows = len(self._filter(self._mirror.snapshot(), guild_id, subject=bot_id))
        if rows >= models.rows * (1 + STYLE_REBUILD_GROWTH):
            return True
        return rows != models.rows and (
            time.monotonic() - models.built_at >= STYLE_REBUILD_AGE
        )

    async def _run_style_build(self, guild_id: int, bot_id: int | None = None) -> None:
        key = _style_key(guild_id, bot_id)
        extra = () if bot_id is None else (bot_id,)
        try:
            async with self._style_build_lock:
                started = time.monotonic()
                snap = self._mirror.snapshot()
                models = await asyncio.to_thread(self._build_style, snap, guild_id, *extra)
                if bot_id is not None:  # one bot's models at a time
                    self._style = {k: m for k, m in self._style.items() if not isinstance(k, tuple)}
                self._style[key] = models
                self._style_failed.pop(key, None)
                candidates = (
                    0 if models.attribution is None
                    else len(models.attribution.user_ids)
                )
                profiles = 0 if models.alts is None else len(models.alts.user_ids)
                print(
                    f"Style models for guild {guild_id}: {models.rows} messages,"
                    f" {candidates} attribution candidates, {profiles} alt"
                    f" profiles in {time.monotonic() - started:.0f}s"
                )
        except Exception as exc:  # keep serving the previous models
            self._style_failed[key] = time.monotonic()
            print(f"Style model build failed for guild {guild_id}: {exc!r}")
        finally:
            self._style_tasks.pop(key, None)

    def _schedule_style(self, guild_id: int, bot_id: int | None = None) -> asyncio.Task:
        key = _style_key(guild_id, bot_id)
        task = self._style_tasks.get(key)
        if task is None:
            task = asyncio.create_task(self._run_style_build(guild_id, bot_id))
            self._style_tasks[key] = task
        return task

    async def style_models(
        self, guild_id: int, user_id: int | None = None
    ) -> tuple[StyleModels | None, bool]:
        """The guild's current style models (possibly a little stale) and
        whether a build is running. Missing or stale models are rebuilt
        in the background; callers never wait for training. The models
        are of people; when ``user_id`` is a bot, of people and that bot."""
        bot_id = user_id if user_id is not None and self._mirror.snapshot().is_bot(user_id) else None
        key = _style_key(guild_id, bot_id)
        models = self._style.get(key)
        if key not in self._style_tasks and self._style_stale(guild_id, models, bot_id):
            self._schedule_style(guild_id, bot_id)
        return models, key in self._style_tasks

    async def alt_evidence(
        self, guild_id: int, index: AltIndex, user_a: int, user_b: int, *, examples: int = 2
    ) -> AltEvidence:
        snap = self._mirror.snapshot()
        offset = _utc_offset_seconds(self._config.display_timezone)

        def per_user(user_id: int):
            rows = self._filter(snap, guild_id, user_id=user_id)
            rows = rows[np.argsort(snap.time[rows], kind="stable")]
            times = snap.time[rows]
            hours = ((times // 1_000_000 + offset) // 3600) % 24
            hist = np.bincount(hours.astype(np.int64), minlength=24).astype(np.float64)
            channels, counts = np.unique(snap.channel_id[rows], return_counts=True)
            return rows, times, hist / max(hist.sum(), 1), dict(
                zip(channels.tolist(), (counts / max(len(rows), 1)).tolist())
            )

        def run() -> AltEvidence:
            rows_a, times_a, hours_a, channels_a = per_user(user_a)
            rows_b, times_b, hours_b, channels_b = per_user(user_b)
            shared = sorted(
                (
                    (channel, channels_a[channel], channels_b[channel])
                    for channel in channels_a.keys() & channels_b.keys()
                    if min(channels_a[channel], channels_b[channel]) >= SHARED_CHANNEL_SHARE
                ),
                key=lambda item: -min(item[1], item[2]),
            )[:3]
            found = []
            if index.chars is not None and len(rows_a) and len(rows_b):
                recent_a, recent_b = rows_a[-EVIDENCE_RECENT:], rows_b[-EVIDENCE_RECENT:]
                found = similar_messages(
                    self._mirror.contents(recent_a), snap.embeddings[recent_a],
                    self._mirror.contents(recent_b), snap.embeddings[recent_b],
                    index.chars, limit=examples,
                )

            def span(times):
                return (from_micros(times[0]), from_micros(times[-1]))

            return AltEvidence(
                signals=index.signal_breakdown(user_a, user_b),
                habits=index.shared_habits(user_a, user_b),
                words=index.shared_words(user_a, user_b),
                examples=found,
                spans=(span(times_a), span(times_b)),
                hours=(hours_a, hours_b),
                channels=shared,
            )

        return await asyncio.to_thread(run)

    async def warm_style(self, guild_ids: Sequence[int]) -> None:
        """Build every guild's style models, one after another."""
        for guild_id in guild_ids:
            if self._style_stale(guild_id, self._style.get(guild_id)):
                await self._schedule_style(guild_id)

    async def user_centroid(self, guild_id: int, user_id: int) -> np.ndarray | None:
        snap = self._mirror.snapshot()
        if snap.is_bot(user_id):
            # Not among the server's profiles, which are people's.
            rows = self._filter(snap, guild_id, user_id=user_id)
            if len(rows) < MIN_STYLE_MESSAGES:
                return None
            return np.asarray(snap.embeddings[rows], dtype=np.float32).mean(axis=0)
        result = await self.centroids(guild_id)
        hits = np.flatnonzero(result.user_ids == user_id)
        return None if len(hits) == 0 else result.matrix[hits[0]]

    async def style_percentile(self, guild_id: int, user_id: int) -> float | None:
        """How distinctive a user's style is: the percentile of their
        centroid's deviation from the guild mean among all profiled
        users (100 = deviates most). None without enough profiles."""
        result = await self.centroids(guild_id)
        visible = self._visible(result, keep_user=user_id)
        user_ids = result.user_ids[visible]
        if len(user_ids) < 3:
            return None
        hits = np.flatnonzero(user_ids == user_id)
        if len(hits) == 0:
            return None
        matrix = result.matrix[visible]
        deviations = np.linalg.norm(matrix - matrix.mean(axis=0), axis=1)
        own = deviations[hits[0]]
        below = float((deviations < own).sum())
        return below / (len(user_ids) - 1) * 100.0

    # -------------------------------------------------------------- writes

    async def write_batch(
        self,
        embedded: Sequence[tuple],
        skipped: Sequence[tuple],
    ) -> None:
        """Insert one backfill batch in a single transaction.

        ``embedded``: (message_id, guild_id, user_id, channel_id,
        float16 vector, content_hash, duplicate_of); ``skipped``:
        (message_id, guild_id, user_id, channel_id). Three round trips:
        BEGIN + staging table, the COPY, then INSERT + COMMIT."""
        from pgvector import HalfVector

        records = [
            (mid, gid, uid, cid, HalfVector(vec), digest, False, dup)
            for mid, gid, uid, cid, vec, digest, dup in embedded
        ]
        records.extend(
            (mid, gid, uid, cid, None, None, True, None)
            for mid, gid, uid, cid in skipped
        )
        if not records:
            return
        pool = await self._db.pool()
        async with pool.acquire() as conn:
            await conn.execute(_STAGING_SQL)
            try:
                await conn.copy_records_to_table(
                    "embed_staging", records=records, columns=_STAGING_COLUMNS
                )
                await conn.execute(_INSERT_SQL)
            except BaseException:
                if not conn.is_closed():
                    try:
                        await conn.execute("ROLLBACK")
                    except Exception:
                        conn.terminate()
                raise
