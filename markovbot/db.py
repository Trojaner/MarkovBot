import asyncio
from datetime import datetime
from itertools import groupby
from typing import Sequence

import asyncpg

from .reactions import ReactionEvent

# Additive, idempotent schema changes, applied at startup. Nothing here
# rewrites a table or deletes rows:
# * nullable ``seq`` columns filled from sequences for new rows only (no
#   table rewrite), so the local mirror can pull deltas by ``seq``;
# * secondary indexes on message_embeddings that only served reads now
#   answered by the local mirror are dropped - above all the HNSW index,
#   whose maintenance made each 4096-row insert cost ~19s of server time.
MIGRATIONS = (
    "CREATE TABLE IF NOT EXISTS messages ("
    " message_id numeric NOT NULL PRIMARY KEY,"
    " guild_id numeric NOT NULL,"
    " user_id numeric NOT NULL,"
    " channel_id numeric NOT NULL,"
    " content varchar(5000) NOT NULL,"
    " time timestamp NOT NULL)",
    "CREATE INDEX IF NOT EXISTS messages_channel_user_time_index"
    " ON messages (channel_id, user_id, time DESC)",
    "CREATE INDEX IF NOT EXISTS messages_channel_time_index"
    " ON messages (channel_id, time DESC)",
    "CREATE SEQUENCE IF NOT EXISTS messages_seq_seq",
    "ALTER TABLE messages ADD COLUMN IF NOT EXISTS seq bigint",
    "ALTER TABLE messages ALTER COLUMN seq"
    " SET DEFAULT nextval('messages_seq_seq')",
    "ALTER SEQUENCE messages_seq_seq OWNED BY messages.seq",
    "CREATE INDEX IF NOT EXISTS messages_seq_index"
    " ON messages (seq) WHERE seq IS NOT NULL",
    # Soft delete for messages deleted on Discord (constant default, so
    # no table rewrite); rows are kept but excluded everywhere.
    "ALTER TABLE messages ADD COLUMN IF NOT EXISTS deleted boolean"
    " NOT NULL DEFAULT false",
    "CREATE TABLE IF NOT EXISTS guess_scores ("
    " guild_id numeric NOT NULL,"
    " user_id numeric NOT NULL,"
    " correct integer NOT NULL DEFAULT 0,"
    " played integer NOT NULL DEFAULT 0,"
    " PRIMARY KEY (guild_id, user_id))",
    # Per-server settings, set with /language.
    "CREATE TABLE IF NOT EXISTS guild_settings ("
    " guild_id numeric NOT NULL PRIMARY KEY,"
    " language text NOT NULL DEFAULT 'en')",
    # Who reacted to which message. ``emoji`` is a custom emoji's id or
    # the character itself. The message may not be stored (a bot's, or
    # older than the import), so there is no foreign key.
    "CREATE TABLE IF NOT EXISTS reactions ("
    " message_id numeric NOT NULL,"
    " user_id numeric NOT NULL,"
    " emoji text NOT NULL,"
    " emoji_name text NOT NULL,"
    " animated boolean NOT NULL DEFAULT false,"
    " guild_id numeric NOT NULL,"
    " channel_id numeric NOT NULL,"
    " PRIMARY KEY (message_id, user_id, emoji))",
    "CREATE INDEX IF NOT EXISTS reactions_guild_user_index"
    " ON reactions (guild_id, user_id)",
    # Channels with a period being read again: how far it got, and the
    # message it stops before.
    "CREATE TABLE IF NOT EXISTS import_rereads ("
    " channel_id numeric NOT NULL PRIMARY KEY,"
    " last_message_id numeric NOT NULL,"
    " until_message_id numeric NOT NULL)",
)

SEMANTIC_MIGRATIONS = (
    "CREATE TABLE IF NOT EXISTS message_embeddings ("
    " message_id numeric NOT NULL PRIMARY KEY"
    " REFERENCES messages (message_id) ON DELETE CASCADE,"
    " guild_id numeric NOT NULL,"
    " user_id numeric NOT NULL,"
    " channel_id numeric NOT NULL,"
    " embedding halfvec(384) NULL,"
    " content_hash text NULL,"
    " skipped boolean NOT NULL DEFAULT false,"
    " duplicate_of numeric NULL,"
    " embedded_at timestamp NOT NULL DEFAULT now())",
    "CREATE TABLE IF NOT EXISTS user_style ("
    " guild_id numeric NOT NULL,"
    " user_id numeric NOT NULL,"
    " centroid halfvec(384) NOT NULL,"
    " message_count integer NOT NULL,"
    " updated timestamp NOT NULL DEFAULT now(),"
    " PRIMARY KEY (guild_id, user_id))",
    "CREATE SEQUENCE IF NOT EXISTS message_embeddings_seq_seq",
    "ALTER TABLE message_embeddings ADD COLUMN IF NOT EXISTS seq bigint",
    "ALTER TABLE message_embeddings ALTER COLUMN seq"
    " SET DEFAULT nextval('message_embeddings_seq_seq')",
    "ALTER SEQUENCE message_embeddings_seq_seq"
    " OWNED BY message_embeddings.seq",
    "CREATE INDEX IF NOT EXISTS message_embeddings_seq_index"
    " ON message_embeddings (seq) WHERE seq IS NOT NULL",
    "DROP INDEX IF EXISTS message_embeddings_hnsw_index",
    "DROP INDEX IF EXISTS message_embeddings_hash_index",
    "DROP INDEX IF EXISTS message_embeddings_guild_user_index",
    "DROP INDEX IF EXISTS message_embeddings_guild_channel_index",
    "DROP INDEX IF EXISTS message_embeddings_duplicate_index",
    "DROP INDEX IF EXISTS message_embeddings_guild_embedded_index",
)


class Database:
    def __init__(self, dsn: str) -> None:
        self._dsn = dsn
        self._pool: asyncpg.Pool | None = None
        self._lock = asyncio.Lock()
        self._connection_init = None

    async def pool(self) -> asyncpg.Pool:
        if self._pool is None:
            async with self._lock:
                if self._pool is None:
                    self._pool = await asyncpg.create_pool(
                        self._dsn,
                        min_size=1,
                        max_size=5,
                        init=self._init_connection,
                    )
        return self._pool

    async def _init_connection(self, conn: asyncpg.Connection) -> None:
        if self._connection_init is not None:
            await self._connection_init(conn)

    async def set_connection_init(self, init) -> None:
        """Install a per-connection init callback. The pool is kept (it
        may be in use, e.g. by the ingestion API during startup); its
        connections are expired instead, so each is replaced by one that
        runs the callback: idle ones on their next acquire, busy ones
        once released."""
        async with self._lock:
            if self._connection_init is init:
                return
            self._connection_init = init
            if self._pool is not None:
                await self._pool.expire_connections()

    async def migrate(self, semantic: bool) -> None:
        """Apply the idempotent schema changes. A multi-statement simple
        query runs as one implicit transaction in one round trip."""
        statements = MIGRATIONS + (SEMANTIC_MIGRATIONS if semantic else ())
        pool = await self.pool()
        await pool.execute(";\n".join(statements))

    async def update_content(self, message_id: int, content: str) -> None:
        pool = await self.pool()
        await pool.execute(
            "UPDATE messages SET content = $2 WHERE message_id = $1",
            message_id,
            content,
        )

    async def mark_deleted(self, message_ids: list[int]) -> None:
        pool = await self.pool()
        await pool.execute(
            "UPDATE messages SET deleted = true"
            " WHERE message_id = ANY($1::numeric[])",
            message_ids,
        )

    async def apply_reactions(self, events: Sequence[ReactionEvent]) -> None:
        """Add and remove reactions in the order they happened."""
        if not events:
            return
        pool = await self.pool()
        async with pool.acquire() as conn, conn.transaction():
            for removed, group in groupby(events, key=lambda event: event.removed):
                if removed:
                    await conn.executemany(
                        "DELETE FROM reactions WHERE message_id = $1"
                        " AND ($2::numeric IS NULL OR user_id = $2)"
                        " AND ($3::text IS NULL OR emoji = $3)",
                        [(e.message_id, e.user_id, e.emoji) for e in group],
                    )
                else:
                    await conn.executemany(
                        "INSERT INTO reactions (message_id, user_id, emoji,"
                        " emoji_name, animated, guild_id, channel_id)"
                        " VALUES ($1, $2, $3, $4, $5, $6, $7)"
                        " ON CONFLICT (message_id, user_id, emoji) DO NOTHING",
                        [
                            (e.message_id, e.user_id, e.emoji, e.name or "",
                             e.animated, e.guild_id, e.channel_id)
                            for e in group
                        ],
                    )

    async def user_reactions(
        self, guild_id: int, user_id: int
    ) -> list[tuple[str, str, int]]:
        """(emoji, name, count) for the reactions someone gave in a
        server, leaving out those on deleted messages."""
        pool = await self.pool()
        rows = await pool.fetch(
            "SELECT r.emoji, max(r.emoji_name) AS name, count(*) AS uses"
            " FROM reactions r WHERE r.guild_id = $1 AND r.user_id = $2"
            " AND NOT EXISTS (SELECT 1 FROM messages m"
            " WHERE m.message_id = r.message_id AND m.deleted)"
            " GROUP BY r.emoji",
            guild_id,
            user_id,
        )
        return [(row["emoji"], row["name"], int(row["uses"])) for row in rows]

    async def record_guesses(
        self, guild_id: int, results: list[tuple[int, bool]]
    ) -> None:
        """Results: (user_id, correct) for one /guess round."""
        if not results:
            return
        pool = await self.pool()
        await pool.executemany(
            "INSERT INTO guess_scores (guild_id, user_id, correct, played)"
            " VALUES ($1, $2, $3, 1)"
            " ON CONFLICT (guild_id, user_id) DO UPDATE SET"
            " correct = guess_scores.correct + excluded.correct,"
            " played = guess_scores.played + 1",
            [(guild_id, user_id, int(correct)) for user_id, correct in results],
        )

    async def guess_leaderboard(
        self, guild_id: int, limit: int = 10
    ) -> list[tuple[int, int, int]]:
        pool = await self.pool()
        rows = await pool.fetch(
            "SELECT user_id::int8 AS user_id, correct, played"
            " FROM guess_scores WHERE guild_id = $1"
            " ORDER BY correct DESC, played ASC LIMIT $2",
            guild_id,
            limit,
        )
        return [(row["user_id"], row["correct"], row["played"]) for row in rows]

    async def guild_languages(self) -> dict[int, str]:
        pool = await self.pool()
        rows = await pool.fetch("SELECT guild_id::int8 AS guild_id, language FROM guild_settings")
        return {row["guild_id"]: row["language"] for row in rows}

    async def set_guild_language(self, guild_id: int, language: str) -> None:
        pool = await self.pool()
        await pool.execute(
            "INSERT INTO guild_settings (guild_id, language) VALUES ($1, $2)"
            " ON CONFLICT (guild_id) DO UPDATE SET language = excluded.language",
            guild_id,
            language,
        )

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
            self._pool = None

    async def latest_message_id(
        self, channel_id: int, user_id: int | None = None
    ) -> int | None:
        pool = await self.pool()
        if user_id is not None:
            row = await pool.fetchrow(
                "SELECT message_id FROM messages"
                " WHERE channel_id = $1 AND user_id = $2"
                " ORDER BY time DESC LIMIT 1",
                channel_id,
                user_id,
            )
        else:
            row = await pool.fetchrow(
                "SELECT message_id FROM messages"
                " WHERE channel_id = $1 AND user_id IS NOT NULL"
                " ORDER BY time DESC LIMIT 1",
                channel_id,
            )
        return int(row["message_id"]) if row else None

    async def message_count(
        self, channel_id: int, user_id: int | None = None
    ) -> int:
        pool = await self.pool()
        if user_id is not None:
            return await pool.fetchval(
                "SELECT count(*) FROM messages"
                " WHERE channel_id = $1 AND user_id = $2",
                channel_id,
                user_id,
            )
        return await pool.fetchval(
            "SELECT count(*) FROM messages"
            " WHERE channel_id = $1 AND user_id IS NOT NULL",
            channel_id,
        )

    async def top_authors(
        self, channel_id: int, limit: int
    ) -> list[tuple[int, int]]:
        """The channel's authors with the most stored messages, most first."""
        pool = await self.pool()
        rows = await pool.fetch(
            "SELECT user_id, count(*) AS messages FROM messages"
            " WHERE channel_id = $1 AND user_id IS NOT NULL"
            " GROUP BY user_id ORDER BY messages DESC, user_id LIMIT $2",
            channel_id,
            limit,
        )
        return [(int(row["user_id"]), int(row["messages"])) for row in rows]

    async def ensure_import_state_table(self, verbose: bool = True) -> bool:
        """Make the pending_imports table usable; False if the role cannot."""
        pool = await self.pool()
        try:
            exists = await pool.fetchval(
                "SELECT to_regclass('pending_imports') IS NOT NULL"
            )
            if not exists:
                await pool.execute(
                    "CREATE TABLE IF NOT EXISTS pending_imports ("
                    " channel_id numeric NOT NULL PRIMARY KEY,"
                    " user_id numeric NULL,"
                    " started timestamp NOT NULL DEFAULT now())"
                )
            # Confirm the role can actually use it before relying on it.
            await pool.fetchval("SELECT count(*) FROM pending_imports")
            return True
        except asyncpg.PostgresError as exc:
            if verbose:
                role = "<bot database user>"
                try:
                    role = await pool.fetchval("SELECT current_user")
                except asyncpg.PostgresError:
                    pass
                print(
                    f"Cannot use the pending_imports table ({exc});"
                    " imports will not auto-resume across restarts.\n"
                    "To enable auto-resume, run this as the database"
                    " owner (the bot picks it up automatically within"
                    " 5 minutes):\n"
                    "  CREATE TABLE IF NOT EXISTS pending_imports (\n"
                    "      channel_id numeric NOT NULL PRIMARY KEY,\n"
                    "      user_id numeric NULL,\n"
                    "      started timestamp NOT NULL DEFAULT now()\n"
                    "  );\n"
                    "  GRANT SELECT, INSERT, UPDATE, DELETE"
                    f' ON pending_imports TO "{role}";'
                )
            return False

    async def add_pending_import(
        self, channel_id: int, user_id: int | None
    ) -> None:
        pool = await self.pool()
        await pool.execute(
            "INSERT INTO pending_imports (channel_id, user_id)"
            " VALUES ($1, $2)"
            " ON CONFLICT (channel_id) DO UPDATE SET user_id = $2",
            channel_id,
            user_id,
        )

    async def remove_pending_import(self, channel_id: int) -> None:
        pool = await self.pool()
        await pool.execute(
            "DELETE FROM pending_imports WHERE channel_id = $1", channel_id
        )

    async def list_pending_imports(self) -> list[tuple[int, int | None]]:
        pool = await self.pool()
        rows = await pool.fetch(
            "SELECT channel_id, user_id FROM pending_imports ORDER BY started"
        )
        return [
            (
                int(row["channel_id"]),
                int(row["user_id"]) if row["user_id"] is not None else None,
            )
            for row in rows
        ]

    async def save_reread(
        self, channel_id: int, last_message_id: int, until_message_id: int
    ) -> None:
        pool = await self.pool()
        await pool.execute(
            "INSERT INTO import_rereads"
            " (channel_id, last_message_id, until_message_id)"
            " VALUES ($1, $2, $3) ON CONFLICT (channel_id)"
            " DO UPDATE SET last_message_id = excluded.last_message_id,"
            " until_message_id = excluded.until_message_id",
            channel_id,
            last_message_id,
            until_message_id,
        )

    async def finish_reread(self, channel_id: int) -> None:
        pool = await self.pool()
        await pool.execute(
            "DELETE FROM import_rereads WHERE channel_id = $1", channel_id
        )

    async def list_rereads(self) -> list[tuple[int, int, int]]:
        """(channel_id, last message read, message to stop before) of
        unfinished re-reads."""
        pool = await self.pool()
        rows = await pool.fetch(
            "SELECT channel_id, last_message_id, until_message_id"
            " FROM import_rereads"
        )
        return [tuple(int(value) for value in row) for row in rows]

    async def insert_messages(
        self,
        rows: list[tuple[int, int, int, int, str, datetime]],
    ) -> None:
        """Rows: (message_id, guild_id, user_id, channel_id, content, time)."""
        if not rows:
            return
        pool = await self.pool()
        await pool.executemany(
            "INSERT INTO messages"
            " (message_id, guild_id, user_id, channel_id, content, time)"
            " VALUES ($1, $2, $3, $4, $5, $6)"
            " ON CONFLICT (message_id) DO NOTHING",
            rows,
        )
