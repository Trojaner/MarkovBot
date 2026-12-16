"""Local mirror of the message and embedding tables.

The Postgres server sits behind a high-latency, low-bandwidth link, so
every read the bot needs is served from a local copy instead:

* ``mirror.sqlite3`` holds message rows (ids, author, channel, time,
  content) plus their embedding state, duplicate target and content
  hash. A row's ``idx`` is dense and append-only.
* ``embeddings.f16`` is a flat float16 matrix, row ``idx`` holding that
  message's embedding (memory-mapped, so it lives in the page cache, not
  in the process heap).
* In memory: numpy column arrays of the metadata and the native
  pre-tokenized :class:`markovbot._native.Corpus` aligned with ``idx``.

Postgres stays the source of truth. The mirror is seeded once (resumable,
keyset by message_id), the bot writes through it (imports, backfill) and
a periodic delta sync on the ``seq`` columns picks up rows written by
anything else.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Iterable, Sequence

import numpy as np

from . import _native

if TYPE_CHECKING:
    from .config import Config
    from .db import Database

DIMENSIONS = 384
STATE_UNPROCESSED = 0
STATE_EMBEDDED = 1
STATE_SKIPPED = 2

# Who wrote a message: a person, a bot or webhook, or Discord itself.
PERSON, BOT, SYSTEM = 0, 1, 2

SEED_MESSAGE_CHUNK = 50_000
SEED_EMBEDDING_CHUNK = 20_000
DELTA_CHUNK = 20_000
# Delta syncs re-read this many sequence values below the watermark so a
# transaction that committed late (out of seq order) is not skipped.
SEQ_MARGIN = 2_000
EMBEDDING_GROW_ROWS = 1 << 16
SCAN_CHUNK_ROWS = 1 << 16

EPOCH = datetime(1970, 1, 1)

_SCHEMA = (
    "PRAGMA journal_mode=WAL",
    "PRAGMA synchronous=NORMAL",
    "CREATE TABLE IF NOT EXISTS messages ("
    " idx INTEGER PRIMARY KEY,"
    " message_id INTEGER NOT NULL UNIQUE,"
    " guild_id INTEGER NOT NULL,"
    " user_id INTEGER NOT NULL,"
    " channel_id INTEGER NOT NULL,"
    " time INTEGER NOT NULL,"
    " content TEXT NOT NULL,"
    " state INTEGER NOT NULL DEFAULT 0,"
    " duplicate_of INTEGER,"
    " content_hash TEXT)",
    "CREATE INDEX IF NOT EXISTS messages_hash"
    " ON messages (guild_id, content_hash, message_id)"
    " WHERE content_hash IS NOT NULL",
    "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)",
)


def content_hash(text: str) -> str:
    """The backfill's duplicate key for a usable (normalized) text."""
    return hashlib.sha1(text.lower().encode("utf-8")).hexdigest()


def to_micros(value: datetime) -> int:
    return (value - EPOCH) // timedelta(microseconds=1)


def from_micros(value: int) -> datetime:
    return EPOCH + timedelta(microseconds=int(value))


def decode_halfvec(raw: bytes) -> np.ndarray:
    """``halfvec_send`` output: int16 dim, int16 unused, big-endian halfs."""
    return np.frombuffer(raw, dtype=">f2", offset=4).astype(np.float16)


class _Columns:
    """Growable numpy columns; growth reallocates, so a reader holding the
    old arrays keeps a consistent (shorter) view."""

    FIELDS = (
        ("message_id", np.int64),
        ("guild_id", np.int64),
        ("user_id", np.int64),
        ("channel_id", np.int64),
        ("time", np.int64),
        ("state", np.int8),
        ("duplicate", np.bool_),
        ("usable", np.bool_),
        ("deleted", np.bool_),
        ("kind", np.int8),
    )

    def __init__(self) -> None:
        self.size = 0
        self.capacity = 0
        for name, dtype in self.FIELDS:
            setattr(self, name, np.empty(0, dtype=dtype))

    def reserve(self, needed: int) -> None:
        if needed <= self.capacity:
            return
        capacity = max(needed, self.capacity * 3 // 2, 1024)
        for name, dtype in self.FIELDS:
            old = getattr(self, name)
            new = np.zeros(capacity, dtype=dtype)
            new[: self.size] = old[: self.size]
            setattr(self, name, new)
        self.capacity = capacity


@dataclass
class Snapshot:
    """Consistent read-only views for work in a worker thread."""

    size: int
    message_id: np.ndarray
    guild_id: np.ndarray
    user_id: np.ndarray
    channel_id: np.ndarray
    time: np.ndarray
    state: np.ndarray
    duplicate: np.ndarray
    usable: np.ndarray
    deleted: np.ndarray
    kind: np.ndarray
    embeddings: np.ndarray

    def visible(self, *subjects: int | None, bots: bool = False) -> np.ndarray:
        """The rows commands may use: people's messages that still exist.
        Bots count only where a command was asked about them by name
        (``subjects``) or wants them all (``bots``, for /search). What
        Discord itself wrote never does."""
        shown = self.kind == PERSON
        if bots:
            shown |= self.kind == BOT
        else:
            for user_id in subjects:
                if user_id is not None:
                    shown |= (self.kind == BOT) & (self.user_id == user_id)
        return shown & ~self.deleted

    def is_bot(self, user_id: int) -> bool:
        return bool(((self.kind == BOT) & (self.user_id == user_id)).any())


class Mirror:
    def __init__(self, config: "Config", db: "Database") -> None:
        self._config = config
        self._db = db
        self.path = Path(config.mirror_dir).expanduser()
        self._sql: sqlite3.Connection | None = None
        self._sql_lock = threading.Lock()
        self._cols = _Columns()
        self.corpus = _native.Corpus(config.tokenizer_pattern)
        self._emb_file: Path = self.path / "embeddings.f16"
        self._emb: np.ndarray = np.zeros((0, DIMENSIONS), dtype=np.float16)
        self._order: np.ndarray | None = None  # argsort of message_id
        self.loaded = asyncio.Event()  # local copy loaded (may be stale)
        self.messages_ready = asyncio.Event()  # messages fully seeded
        self.embeddings_ready = asyncio.Event()  # embeddings fully seeded
        self._sync_lock = asyncio.Lock()
        self._write_lock = asyncio.Lock()
        self.progress = ""
        self.version = 0  # bumped on every change
        self.embedding_version = 0  # bumped when embeddings change
        self.semantic = True  # mirror message_embeddings too
        self.channels: set[tuple[int, int]] = set()  # (guild, channel)

    # ----------------------------------------------------------------- setup

    def _open(self) -> None:
        self.path.mkdir(parents=True, exist_ok=True)
        self._sql = sqlite3.connect(
            self.path / "mirror.sqlite3",
            check_same_thread=False,
            isolation_level=None,
        )
        for statement in _SCHEMA:
            self._sql.execute(statement)
        columns = {row[1] for row in self._sql.execute("PRAGMA table_info(messages)")}
        if "deleted" not in columns:
            self._sql.execute(
                "ALTER TABLE messages ADD COLUMN deleted INTEGER NOT NULL DEFAULT 0"
            )
        if "kind" not in columns:
            self._sql.execute(
                "ALTER TABLE messages ADD COLUMN kind INTEGER NOT NULL DEFAULT 0"
            )

    def _meta_get(self, key: str, default: str | None = None) -> str | None:
        with self._sql_lock:
            row = self._sql.execute(
                "SELECT value FROM meta WHERE key = ?", (key,)
            ).fetchone()
        return row[0] if row else default

    def _meta_set(self, key: str, value) -> None:
        with self._sql_lock:
            self._sql.execute(
                "INSERT INTO meta (key, value) VALUES (?, ?)"
                " ON CONFLICT (key) DO UPDATE SET value = excluded.value",
                (key, str(value)),
            )

    def _map_embeddings(self, rows: int) -> None:
        """(Re)map the embedding file with room for at least ``rows``."""
        capacity = max(rows, 1)
        if self._emb_file.exists():
            current = self._emb_file.stat().st_size // (DIMENSIONS * 2)
        else:
            current = 0
        if current < capacity:
            capacity = max(capacity, current + EMBEDDING_GROW_ROWS)
            with open(self._emb_file, "ab") as handle:
                handle.truncate(capacity * DIMENSIONS * 2)
            current = capacity
        self._emb = np.memmap(
            self._emb_file,
            dtype=np.float16,
            mode="r+",
            shape=(current, DIMENSIONS),
        )

    def _load_local(self) -> None:
        """Load the SQLite copy into the columns and the native corpus."""
        self._open()
        with self._sql_lock:
            total = self._sql.execute("SELECT count(*) FROM messages").fetchone()[0]
        cols = self._cols
        cols.reserve(total)
        started = time.perf_counter()
        last = -1
        while True:
            with self._sql_lock:
                rows = self._sql.execute(
                    "SELECT idx, message_id, guild_id, user_id, channel_id,"
                    " time, state, duplicate_of IS NOT NULL, content, deleted, kind"
                    " FROM messages WHERE idx > ? ORDER BY idx LIMIT 100000",
                    (last,),
                ).fetchall()
            if not rows:
                break
            self._append_rows(rows)
            last = rows[-1][0]
        self._map_embeddings(cols.size)
        print(
            f"Mirror: loaded {cols.size} messages from {self.path}"
            f" in {time.perf_counter() - started:.1f}s"
            f" ({self.corpus.vocab_size} distinct tokens)"
        )

    def _append_rows(self, rows: Sequence[tuple]) -> None:
        """Append (idx, message_id, guild, user, channel, time, state,
        duplicate, content, deleted, kind) rows; idx must continue the
        sequence."""
        cols = self._cols
        start = cols.size
        if rows[0][0] != start:
            raise RuntimeError(
                f"mirror rows out of sequence: expected idx {start},"
                f" got {rows[0][0]}"
            )
        count = len(rows)
        cols.reserve(start + count)
        first, usable = self.corpus.add([row[8] for row in rows])
        if first != start:
            raise RuntimeError("native corpus out of sync with mirror")
        block = slice(start, start + count)
        cols.message_id[block] = [row[1] for row in rows]
        cols.guild_id[block] = [row[2] for row in rows]
        cols.user_id[block] = [row[3] for row in rows]
        cols.channel_id[block] = [row[4] for row in rows]
        cols.time[block] = [row[5] for row in rows]
        cols.state[block] = [row[6] for row in rows]
        cols.duplicate[block] = [bool(row[7]) for row in rows]
        cols.usable[block] = usable
        cols.deleted[block] = [bool(row[9]) for row in rows]
        cols.kind[block] = [row[10] for row in rows]
        cols.size = start + count
        for row in rows:
            self.channels.add((row[2], row[4]))
        self._order = None
        self.version += 1

    async def start(self) -> None:
        await asyncio.to_thread(self._load_local)
        self.loaded.set()
        if self._meta_get("messages_seeded") == "1":
            self.messages_ready.set()
        if self._meta_get("embeddings_seeded") == "1":
            self.embeddings_ready.set()

    async def run_sync_loop(self, interval: float) -> None:
        while True:
            try:
                await self.sync()
            except Exception as exc:  # keep syncing after transient errors
                print(f"Mirror sync failed: {exc!r}")
            await asyncio.sleep(interval)

    # ------------------------------------------------------------- lookups

    def snapshot(self) -> Snapshot:
        cols = self._cols
        n = cols.size
        return Snapshot(
            size=n,
            message_id=cols.message_id[:n],
            guild_id=cols.guild_id[:n],
            user_id=cols.user_id[:n],
            channel_id=cols.channel_id[:n],
            time=cols.time[:n],
            state=cols.state[:n],
            duplicate=cols.duplicate[:n],
            usable=cols.usable[:n],
            deleted=cols.deleted[:n],
            kind=cols.kind[:n],
            embeddings=self._emb,
        )

    def _sorted(self) -> tuple[np.ndarray, np.ndarray]:
        if self._order is None or len(self._order) != self._cols.size:
            ids = self._cols.message_id[: self._cols.size]
            self._order = np.argsort(ids, kind="stable")
        ids = self._cols.message_id[: self._cols.size]
        return ids[self._order], self._order

    def indices_of(self, message_ids: Iterable[int]) -> np.ndarray:
        """Mirror idx per message id, -1 where unknown."""
        wanted = np.fromiter(message_ids, dtype=np.int64)
        sorted_ids, order = self._sorted()
        if len(sorted_ids) == 0:
            return np.full(len(wanted), -1, dtype=np.int64)
        pos = np.searchsorted(sorted_ids, wanted)
        pos_clipped = np.minimum(pos, len(sorted_ids) - 1)
        found = sorted_ids[pos_clipped] == wanted
        return np.where(found, order[pos_clipped], -1)

    def contents(self, indices: Sequence[int]) -> list[str]:
        """Message contents for mirror rows, in the given order."""
        if len(indices) == 0:
            return []
        wanted = [int(i) for i in indices]
        found: dict[int, str] = {}
        for start in range(0, len(wanted), 30000):
            chunk = wanted[start : start + 30000]
            with self._sql_lock:
                rows = self._sql.execute(
                    "SELECT idx, content FROM messages"
                    " WHERE idx IN (SELECT value FROM json_each(?))",
                    (json.dumps(chunk),),
                ).fetchall()
            found.update(rows)
        return [found[i] for i in wanted]

    @property
    def size(self) -> int:
        return self._cols.size

    # ----------------------------------------------------- write-through

    async def add_messages(
        self, rows: Sequence[tuple]
    ) -> int:
        """Record (message_id, guild, user, channel, content, time[, type,
        kind, ...]) rows the bot just wrote to Postgres; returns how many
        were new. Known messages whose text changed get the new text."""
        if not rows:
            return 0
        async with self._write_lock:
            return await asyncio.to_thread(self._add_messages, rows)

    def _add_messages(self, rows) -> int:
        known = self.indices_of(row[0] for row in rows) >= 0
        old = [row for row, is_known in zip(rows, known) if is_known]
        if old:
            stored = self.contents(self.indices_of(row[0] for row in old))
            for row, content in zip(old, stored):
                if len(row) > 7:
                    self._update_kind(row[0], row[7])
                if row[4] != content:
                    self._update_content(row[0], row[4])
        seen: set[int] = set()
        fresh = []
        for row, is_known in zip(rows, known):
            if is_known or row[0] in seen:
                continue
            seen.add(row[0])
            fresh.append(row)
        if not fresh:
            return 0
        start = self._cols.size
        records = [
            (
                start + offset,
                int(message_id),
                int(guild_id),
                int(user_id),
                int(channel_id),
                to_micros(when),
                STATE_UNPROCESSED,
                None,
                content,
                False,
                int(rest[1]) if len(rest) > 1 else PERSON,
            )
            for offset, (message_id, guild_id, user_id, channel_id, content, when, *rest) in enumerate(fresh)
        ]
        self._insert_records(records)
        return len(records)

    def _insert_records(self, records: list[tuple]) -> None:
        """Records: (idx, message_id, guild, user, channel, time, state,
        duplicate_of, content, deleted, kind)."""
        # Discord's own messages are never embedded.
        records = [(*r[:6], STATE_SKIPPED, *r[7:]) if r[10] == SYSTEM else r for r in records]
        with self._sql_lock:
            self._sql.execute("BEGIN")
            try:
                self._sql.executemany(
                    "INSERT INTO messages (idx, message_id, guild_id,"
                    " user_id, channel_id, time, state, duplicate_of,"
                    " content, deleted, kind)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    records,
                )
                self._sql.execute("COMMIT")
            except BaseException:
                self._sql.execute("ROLLBACK")
                raise
        self._append_rows(
            [
                (r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7] is not None, *r[8:])
                for r in records
            ]
        )
        if self._emb.shape[0] < self._cols.size:
            self._map_embeddings(self._cols.size)

    async def apply_embedded(
        self,
        indices: np.ndarray,
        vectors: np.ndarray,
        hashes: Sequence[str],
        duplicate_of: Sequence[int | None],
        skipped: np.ndarray,
    ) -> None:
        """Record a committed backfill batch."""
        async with self._write_lock:
            await asyncio.to_thread(
                self._apply_embedded, indices, vectors, hashes, duplicate_of, skipped
            )

    def _apply_embedded(self, indices, vectors, hashes, duplicate_of, skipped) -> None:
        if len(indices):
            if self._emb.shape[0] < self._cols.size:
                self._map_embeddings(self._cols.size)
            order = np.argsort(indices)
            self._emb[indices[order]] = vectors[order].astype(np.float16)
            self._emb.flush()
        with self._sql_lock:
            self._sql.execute("BEGIN")
            try:
                self._sql.executemany(
                    "UPDATE messages SET state = 1, content_hash = ?,"
                    " duplicate_of = ? WHERE idx = ?",
                    [
                        (h, d, int(i))
                        for i, h, d in zip(indices, hashes, duplicate_of)
                    ],
                )
                self._sql.executemany(
                    "UPDATE messages SET state = 2 WHERE idx = ?",
                    [(int(i),) for i in skipped],
                )
                self._sql.execute("COMMIT")
            except BaseException:
                self._sql.execute("ROLLBACK")
                raise
        cols = self._cols
        if len(indices):
            cols.state[indices] = STATE_EMBEDDED
            cols.duplicate[indices] = [d is not None for d in duplicate_of]
        if len(skipped):
            cols.state[skipped] = STATE_SKIPPED
        self.version += 1
        self.embedding_version += 1

    def _update_kind(self, message_id: int, kind: int) -> None:
        """Earlier versions stored some webhooks' messages as people's."""
        idx = int(self.indices_of([message_id])[0])
        if self._cols.kind[idx] == kind:
            return
        state = STATE_SKIPPED if kind == SYSTEM else int(self._cols.state[idx])
        with self._sql_lock:
            self._sql.execute("UPDATE messages SET kind = ?, state = ? WHERE idx = ?", (kind, state, idx))
        self._cols.kind[idx] = kind
        self._cols.state[idx] = state
        self.version += 1
        self.embedding_version += 1

    async def update_content(self, message_id: int, content: str) -> bool:
        """Apply a message edit: new content, re-tokenized, and queued for
        re-embedding. False if the message is not mirrored."""
        async with self._write_lock:
            return await asyncio.to_thread(self._update_content, message_id, content)

    def _update_content(self, message_id: int, content: str) -> bool:
        idx = int(self.indices_of([message_id])[0])
        if idx < 0:
            return False
        state = STATE_SKIPPED if self._cols.kind[idx] == SYSTEM else STATE_UNPROCESSED
        with self._sql_lock:
            self._sql.execute(
                "UPDATE messages SET content = ?, state = ?, duplicate_of = NULL,"
                " content_hash = NULL WHERE idx = ?",
                (content, state, idx),
            )
        (usable,) = self.corpus.replace([idx], [content])
        cols = self._cols
        cols.usable[idx] = usable
        cols.state[idx] = state
        cols.duplicate[idx] = False
        self.version += 1
        self.embedding_version += 1
        return True

    def deleted_among(self, message_ids: Iterable[int]) -> list[int]:
        """Those of the given messages that are marked as deleted."""
        indices = self.indices_of(message_ids)
        indices = indices[indices >= 0]
        return self._cols.message_id[indices[self._cols.deleted[indices]]].tolist()

    def missing(
        self, channel_id: int, after: int, until: int, present: Iterable[int]
    ) -> list[int]:
        """The channel's messages in (after, until], not yet marked as
        deleted, that are not among ``present``."""
        snap = self.snapshot()
        ids = snap.message_id[
            (snap.channel_id == channel_id) & (snap.message_id > after) & (snap.message_id <= until) & ~snap.deleted
        ]
        return ids[~np.isin(ids, np.fromiter(present, dtype=np.int64))].tolist()

    async def mark_deleted(self, message_ids: Iterable[int], deleted: bool = True) -> int:
        """Soft-delete (or take that back): the rows stay but are excluded
        everywhere."""
        async with self._write_lock:
            return await asyncio.to_thread(self._mark_deleted, list(message_ids), deleted)

    def _mark_deleted(self, message_ids: list[int], deleted: bool = True) -> int:
        indices = [int(i) for i in self.indices_of(message_ids) if i >= 0]
        if not indices:
            return 0
        with self._sql_lock:
            self._sql.executemany(
                "UPDATE messages SET deleted = ? WHERE idx = ?",
                [(int(deleted), i) for i in indices],
            )
        self._cols.deleted[np.asarray(indices, dtype=np.int64)] = deleted
        self.version += 1
        self.embedding_version += 1
        return len(indices)

    # ------------------------------------------------------- dedup support

    def hash_targets(
        self, guild_id: int, items: Sequence[tuple[str, int]], kind: int = PERSON
    ) -> dict[int, tuple[int, int | None]]:
        """For (content_hash, message_id) pairs: the earliest earlier
        embedded message of that kind in the guild with that hash, as
        message_id -> (target message_id, target's duplicate_of)."""
        result: dict[int, tuple[int, int | None]] = {}
        with self._sql_lock:
            for digest, message_id in items:
                row = self._sql.execute(
                    "SELECT message_id, duplicate_of FROM messages"
                    " WHERE guild_id = ? AND content_hash = ? AND kind = ?"
                    " AND message_id < ? ORDER BY message_id LIMIT 1",
                    (guild_id, digest, kind, message_id),
                ).fetchone()
                if row:
                    result[message_id] = (row[0], row[1])
        return result

    # --------------------------------------------------------------- sync

    async def sync(self) -> None:
        """Seed missing data, then pull rows other writers added."""
        async with self._sync_lock:
            if not self.messages_ready.is_set():
                await self._seed_messages()
            await self._delta_messages()
            if not self.semantic:
                return
            if not self.embeddings_ready.is_set():
                await self._seed_embeddings()
            await self._delta_embeddings()

    async def _seq_max(self, table: str) -> int:
        pool = await self._db.pool()
        value = await pool.fetchval(f"SELECT coalesce(max(seq), 0) FROM {table}")
        return int(value)

    async def _seed_messages(self) -> None:
        pool = await self._db.pool()
        if self._meta_get("messages_seq") is None:
            self._meta_set("messages_seq", await self._seq_max("messages"))
        cursor = int(self._meta_get("messages_seed_cursor", "0"))
        total = await pool.fetchval("SELECT count(*) FROM messages")
        started = time.perf_counter()
        print(f"Mirror: seeding messages ({total} in Postgres)...")
        while True:
            rows = await pool.fetch(
                "SELECT message_id::int8 AS message_id,"
                " guild_id::int8 AS guild_id, user_id::int8 AS user_id,"
                " channel_id::int8 AS channel_id,"
                " (extract(epoch FROM time) * 1000000)::int8 AS micros,"
                " content, deleted, kind FROM messages"
                " WHERE message_id > $1::numeric"
                " ORDER BY message_id LIMIT $2",
                cursor,
                SEED_MESSAGE_CHUNK,
            )
            if not rows:
                break
            async with self._write_lock:
                await asyncio.to_thread(self._store_remote_messages, rows)
            cursor = int(rows[-1]["message_id"])
            self._meta_set("messages_seed_cursor", cursor)
            self.progress = f"messages {self.size}/{total}"
            print(
                f"Mirror: {self.size}/{total} messages"
                f" ({time.perf_counter() - started:.0f}s)"
            )
        self._meta_set("messages_seeded", 1)
        self.messages_ready.set()

    def _store_remote_messages(self, rows) -> int:
        known = self.indices_of(row["message_id"] for row in rows) >= 0
        start = self._cols.size
        records = []
        for row, is_known in zip(rows, known):
            if is_known:
                continue
            records.append(
                (
                    start + len(records),
                    row["message_id"],
                    row["guild_id"],
                    row["user_id"],
                    row["channel_id"],
                    row["micros"],
                    STATE_UNPROCESSED,
                    None,
                    row["content"],
                    bool(row["deleted"]),
                    int(row["kind"]),
                )
            )
        if records:
            self._insert_records(records)
        return len(records)

    async def _delta_messages(self) -> None:
        """Pull messages added since the watermark. Heads (seq, id) come
        first so rows the bot wrote itself are not downloaded again."""
        pool = await self._db.pool()
        watermark = int(self._meta_get("messages_seq", "0"))
        added = 0
        while True:
            heads = await pool.fetch(
                "SELECT seq, message_id::int8 AS message_id FROM messages"
                " WHERE seq > $1 ORDER BY seq LIMIT $2",
                max(watermark - SEQ_MARGIN, 0),
                DELTA_CHUNK,
            )
            fresh = [row for row in heads if row["seq"] > watermark]
            indices = self.indices_of(row["message_id"] for row in heads)
            missing = [
                row["message_id"] for row, idx in zip(heads, indices) if idx < 0
            ]
            if missing:
                rows = await pool.fetch(
                    "SELECT message_id::int8 AS message_id,"
                    " guild_id::int8 AS guild_id, user_id::int8 AS user_id,"
                    " channel_id::int8 AS channel_id,"
                    " (extract(epoch FROM time) * 1000000)::int8 AS micros,"
                    " content, deleted, kind FROM messages"
                    " WHERE message_id = ANY($1::numeric[])"
                    " ORDER BY message_id",
                    missing,
                )
                async with self._write_lock:
                    added += await asyncio.to_thread(self._store_remote_messages, rows)
            if not fresh:
                break
            watermark = int(fresh[-1]["seq"])
            self._meta_set("messages_seq", watermark)
            if len(heads) < DELTA_CHUNK:
                break
        if added:
            print(f"Mirror: pulled {added} messages written elsewhere")

    async def _seed_embeddings(self) -> None:
        pool = await self._db.pool()
        if self._meta_get("embeddings_seq") is None:
            self._meta_set("embeddings_seq", await self._seq_max("message_embeddings"))
        cursor = int(self._meta_get("embeddings_seed_cursor", "0"))
        total = await pool.fetchval("SELECT count(*) FROM message_embeddings")
        started = time.perf_counter()
        done = 0
        print(f"Mirror: seeding embeddings ({total} rows in Postgres)...")
        while True:
            rows = await pool.fetch(
                "SELECT message_id::int8 AS message_id, skipped,"
                " duplicate_of::int8 AS duplicate_of,"
                " halfvec_send(embedding) AS embedding"
                " FROM message_embeddings WHERE message_id > $1::numeric"
                " ORDER BY message_id LIMIT $2",
                cursor,
                SEED_EMBEDDING_CHUNK,
            )
            if not rows:
                break
            async with self._write_lock:
                await asyncio.to_thread(self._store_remote_embeddings, rows)
            cursor = int(rows[-1]["message_id"])
            done += len(rows)
            self._meta_set("embeddings_seed_cursor", cursor)
            self.progress = f"embeddings {done}/{total}"
            if done % (SEED_EMBEDDING_CHUNK * 5) < SEED_EMBEDDING_CHUNK:
                rate = done / max(time.perf_counter() - started, 1e-3)
                print(f"Mirror: {done}/{total} embedding rows ({rate:.0f}/s)")
        self._meta_set("embeddings_seeded", 1)
        self.embeddings_ready.set()
        self.progress = ""
        print(f"Mirror: embeddings seeded in {time.perf_counter() - started:.0f}s")

    def _store_remote_embeddings(self, rows) -> int:
        """Apply message_embeddings rows (message_id, skipped,
        duplicate_of, embedding bytes) for messages the mirror has."""
        indices = self.indices_of(row["message_id"] for row in rows)
        embedded_idx: list[int] = []
        vectors: list[np.ndarray] = []
        updates: list[tuple] = []
        skipped_idx: list[int] = []
        contents_needed: list[int] = []
        for row, idx in zip(rows, indices):
            if idx < 0:
                continue  # message not mirrored (cascade-deleted or racing)
            idx = int(idx)
            if row["embedding"] is not None:
                embedded_idx.append(idx)
                vectors.append(decode_halfvec(row["embedding"]))
                updates.append((row["duplicate_of"], idx))
                contents_needed.append(idx)
            else:
                skipped_idx.append(idx)
        hashes = {}
        if contents_needed:
            for idx, content in zip(contents_needed, self.contents(contents_needed)):
                text = _native.usable(content)
                hashes[idx] = content_hash(text) if text is not None else None
        if embedded_idx:
            if self._emb.shape[0] < self._cols.size:
                self._map_embeddings(self._cols.size)
            idx_array = np.asarray(embedded_idx, dtype=np.int64)
            order = np.argsort(idx_array)
            self._emb[idx_array[order]] = np.stack(vectors)[order]
            self._emb.flush()
        with self._sql_lock:
            self._sql.execute("BEGIN")
            try:
                self._sql.executemany(
                    "UPDATE messages SET state = 1, duplicate_of = ?,"
                    " content_hash = ? WHERE idx = ?",
                    [(dup, hashes[idx], idx) for dup, idx in updates],
                )
                self._sql.executemany(
                    "UPDATE messages SET state = 2 WHERE idx = ?",
                    [(idx,) for idx in skipped_idx],
                )
                self._sql.execute("COMMIT")
            except BaseException:
                self._sql.execute("ROLLBACK")
                raise
        cols = self._cols
        if embedded_idx:
            idx_array = np.asarray(embedded_idx, dtype=np.int64)
            cols.state[idx_array] = STATE_EMBEDDED
            cols.duplicate[idx_array] = [dup is not None for dup, _ in updates]
        if skipped_idx:
            cols.state[np.asarray(skipped_idx, dtype=np.int64)] = STATE_SKIPPED
        self.version += 1
        self.embedding_version += 1
        return len(embedded_idx) + len(skipped_idx)

    async def _delta_embeddings(self) -> None:
        pool = await self._db.pool()
        watermark = int(self._meta_get("embeddings_seq", "0"))
        pulled = 0
        while True:
            heads = await pool.fetch(
                "SELECT seq, message_id::int8 AS message_id,"
                " duplicate_of::int8 AS duplicate_of"
                " FROM message_embeddings WHERE seq > $1"
                " ORDER BY seq LIMIT $2",
                max(watermark - SEQ_MARGIN, 0),
                DELTA_CHUNK,
            )
            fresh = [row for row in heads if row["seq"] > watermark]
            # Only rows the mirror has not processed itself need their
            # vectors; the bot's own backfill already stored them.
            indices = self.indices_of(row["message_id"] for row in heads)
            missing = [
                row["message_id"]
                for row, idx in zip(heads, indices)
                if idx >= 0 and self._cols.state[idx] == STATE_UNPROCESSED
            ]
            if missing:
                rows = await pool.fetch(
                    "SELECT message_id::int8 AS message_id, skipped,"
                    " duplicate_of::int8 AS duplicate_of,"
                    " halfvec_send(embedding) AS embedding"
                    " FROM message_embeddings"
                    " WHERE message_id = ANY($1::numeric[])",
                    missing,
                )
                async with self._write_lock:
                    pulled += await asyncio.to_thread(self._store_remote_embeddings, rows)
            if not fresh:
                break
            watermark = int(fresh[-1]["seq"])
            self._meta_set("embeddings_seq", watermark)
            if len(heads) < DELTA_CHUNK:
                break
        if pulled:
            print(f"Mirror: pulled {pulled} embedding rows written elsewhere")

    def close(self) -> None:
        if self._sql is not None:
            with self._sql_lock:
                self._sql.close()
            self._sql = None
