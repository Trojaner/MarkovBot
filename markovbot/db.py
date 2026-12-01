import asyncio
from datetime import datetime

import asyncpg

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
                        init=self._connection_init,
                    )
        return self._pool

    async def set_connection_init(self, init) -> None:
        """Install a per-connection init callback; recreates the pool so
        every connection runs it."""
        async with self._lock:
            if self._connection_init is init:
                return
            self._connection_init = init
            if self._pool is not None:
                pool, self._pool = self._pool, None
                await pool.close()

    async def migrate(self, semantic: bool) -> None:
        """Apply the idempotent schema changes. A multi-statement simple
        query runs as one implicit transaction in one round trip."""
        statements = MIGRATIONS + (SEMANTIC_MIGRATIONS if semantic else ())
        pool = await self.pool()
        await pool.execute(";\n".join(statements))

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
