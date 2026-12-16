import asyncio
from datetime import datetime
from itertools import groupby
from typing import TYPE_CHECKING, Sequence

import asyncpg

from .reactions import ReactionCount, ReactionEvent

if TYPE_CHECKING:
    from .expressions import Emoji, Sticker
    from .messages import MessageRow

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
    # What came with the text (messages.py). ``kind`` is who wrote it: 0 a
    # person, 1 a bot or webhook, 2 Discord itself. ``metadata`` is NULL
    # for messages stored before it was collected. ``deleted_inferred``:
    # gone when the channel was read again, not seen being deleted.
    "ALTER TABLE messages ADD COLUMN IF NOT EXISTS type smallint"
    " NOT NULL DEFAULT 0",
    "ALTER TABLE messages ADD COLUMN IF NOT EXISTS kind smallint"
    " NOT NULL DEFAULT 0",
    "ALTER TABLE messages ADD COLUMN IF NOT EXISTS metadata jsonb",
    "ALTER TABLE messages ADD COLUMN IF NOT EXISTS deleted_inferred boolean"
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
    # Reactions Discord counts that no row stands for: bots' ones, and a
    # person's second one with the same emoji (normal and super). With them
    # the stored people add up to Discord's count, so reading a channel
    # again need not ask who they are.
    "CREATE TABLE IF NOT EXISTS reaction_extras ("
    " message_id numeric NOT NULL,"
    " emoji text NOT NULL,"
    " count integer NOT NULL,"
    " PRIMARY KEY (message_id, emoji))",
    # Channels with a period being read again: how far it got, and the
    # message it stops before. ``stopped`` ones failed and wait for
    # /import with ``continue``; the others resume on their own.
    "CREATE TABLE IF NOT EXISTS import_rereads ("
    " channel_id numeric NOT NULL PRIMARY KEY,"
    " last_message_id numeric NOT NULL,"
    " until_message_id numeric NOT NULL)",
    "ALTER TABLE import_rereads ADD COLUMN IF NOT EXISTS label text"
    " NOT NULL DEFAULT ''",
    "ALTER TABLE import_rereads ADD COLUMN IF NOT EXISTS stopped boolean"
    " NOT NULL DEFAULT false",
    "ALTER TABLE import_rereads ADD COLUMN IF NOT EXISTS started timestamp"
    " NOT NULL DEFAULT now()",
    # People as Discord describes them (profiles.py). ``fetched`` is when
    # an import last asked for the whole profile.
    "CREATE TABLE IF NOT EXISTS user_profiles ("
    " user_id numeric NOT NULL PRIMARY KEY,"
    " username text NULL,"
    " discriminator text NULL,"
    " global_name text NULL,"
    " avatar text NULL,"
    " banner text NULL,"
    " accent_color integer NULL,"
    " bio text NULL,"
    " pronouns text NULL,"
    " bot boolean NULL,"
    " system boolean NULL,"
    " public_flags bigint NULL,"
    " avatar_decoration jsonb NULL,"
    " primary_guild jsonb NULL,"
    " collectibles jsonb NULL,"
    " updated timestamp NOT NULL DEFAULT now(),"
    " fetched timestamp NULL)",
    # Only for people who changed something for that server.
    "CREATE TABLE IF NOT EXISTS user_server_profiles ("
    " guild_id numeric NOT NULL,"
    " user_id numeric NOT NULL,"
    " nick text NULL,"
    " avatar text NULL,"
    " banner text NULL,"
    " bio text NULL,"
    " pronouns text NULL,"
    " avatar_decoration jsonb NULL,"
    " roles jsonb NULL,"
    " joined_at text NULL,"
    " premium_since text NULL,"
    " updated timestamp NOT NULL DEFAULT now(),"
    " PRIMARY KEY (guild_id, user_id))",
    # Avatar images by Discord's hash. guild_id is 0 for the account's own
    # avatar; image is NULL when Discord no longer has it.
    "CREATE TABLE IF NOT EXISTS user_avatars ("
    " user_id numeric NOT NULL,"
    " guild_id numeric NOT NULL DEFAULT 0,"
    " hash text NOT NULL,"
    " image bytea NULL,"
    " stored timestamp NOT NULL DEFAULT now(),"
    " PRIMARY KEY (user_id, guild_id, hash))",
    # Custom emojis and stickers people used or a client's servers have
    # (expressions.py). ``stored`` is when the image was downloaded; one
    # that is stored without an image was gone from Discord by then.
    # ``guild_id`` is the server it belongs to, where a client said so.
    "CREATE TABLE IF NOT EXISTS custom_emojis ("
    " emoji_id numeric NOT NULL PRIMARY KEY,"
    " name text NOT NULL,"
    " animated boolean NOT NULL DEFAULT false,"
    " image bytea NULL,"
    " stored timestamp NULL)",
    # ``format`` is Discord's: 1 PNG, 2 animated PNG, 3 Lottie (JSON), 4 GIF.
    "CREATE TABLE IF NOT EXISTS stickers ("
    " sticker_id numeric NOT NULL PRIMARY KEY,"
    " name text NOT NULL,"
    " format smallint NOT NULL,"
    " image bytea NULL,"
    " stored timestamp NULL)",
    "ALTER TABLE custom_emojis ADD COLUMN IF NOT EXISTS guild_id numeric NULL",
    "ALTER TABLE stickers ADD COLUMN IF NOT EXISTS guild_id numeric NULL",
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

    async def mark_deleted(self, message_ids: list[int], inferred: bool = False) -> None:
        """``inferred``: missing when the channel was read again, rather
        than seen being deleted. Only those can come back (``revive``)."""
        pool = await self.pool()
        await pool.execute(
            "UPDATE messages SET deleted = true, deleted_inferred = $2"
            " WHERE message_id = ANY($1::numeric[]) AND NOT (deleted AND $2)",
            message_ids,
            inferred,
        )

    async def revive(self, message_ids: list[int]) -> list[int]:
        """Undo inferred deletions of messages Discord returned after all."""
        pool = await self.pool()
        rows = await pool.fetch(
            "UPDATE messages SET deleted = false, deleted_inferred = false"
            " WHERE message_id = ANY($1::numeric[]) AND deleted_inferred"
            " RETURNING message_id::int8 AS message_id",
            message_ids,
        )
        return [row["message_id"] for row in rows]

    async def webhook_names(self, message_ids: list[int]) -> dict[int, str]:
        """The name each webhook message was sent under."""
        pool = await self.pool()
        rows = await pool.fetch(
            "SELECT message_id::int8 AS message_id, metadata->'webhook'->>'name' AS name"
            " FROM messages WHERE message_id = ANY($1::numeric[])"
            " AND metadata->'webhook'->>'name' IS NOT NULL",
            message_ids,
        )
        return {row["message_id"]: row["name"] for row in rows}

    # ------------------------------------------------------------ profiles

    async def load_profiles(self) -> tuple[list[dict], list[dict]]:
        """Every stored profile and server profile."""
        pool = await self.pool()
        users = await pool.fetch("SELECT * FROM user_profiles")
        members = await pool.fetch("SELECT * FROM user_server_profiles")
        return [dict(row) for row in users], [dict(row) for row in members]

    async def save_profiles(self, users: list[dict], members: list[dict]) -> None:
        """Write the given fields of each profile, leaving the others as
        they are. The field names come from profiles.py, never from
        outside. A server profile without anything of its own is dropped."""
        groups: dict[tuple, list[dict]] = {}
        for table, keys, rows in (
            ("user_profiles", ("user_id",), users),
            ("user_server_profiles", ("guild_id", "user_id"), members),
        ):
            for row in rows:
                fields = tuple(sorted(key for key in row if key not in keys))
                groups.setdefault((table, keys, fields), []).append(row)
        if not groups:
            return
        pool = await self.pool()
        async with pool.acquire() as conn, conn.transaction():
            for (table, keys, fields), rows in groups.items():
                columns = (*keys, *fields)
                values = ", ".join(f"${i + 1}" for i in range(len(columns)))
                changes = ", ".join([*(f"{f} = excluded.{f}" for f in fields), "updated = now()"])
                await conn.executemany(
                    f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({values})"
                    f" ON CONFLICT ({', '.join(keys)}) DO UPDATE SET {changes}",
                    [tuple(row[column] for column in columns) for row in rows],
                )
            if members:
                await conn.executemany(
                    "DELETE FROM user_server_profiles WHERE guild_id = $1 AND user_id = $2"
                    " AND coalesce(nick, avatar, banner, bio, pronouns) IS NULL"
                    " AND avatar_decoration IS NULL",
                    [(row["guild_id"], row["user_id"]) for row in members],
                )

    async def profile_fetched(self, user_id: int) -> datetime | None:
        pool = await self.pool()
        return await pool.fetchval("SELECT fetched FROM user_profiles WHERE user_id = $1", user_id)

    async def mark_profile_fetched(self, user_id: int) -> None:
        pool = await self.pool()
        await pool.execute("UPDATE user_profiles SET fetched = now() WHERE user_id = $1", user_id)

    async def import_started(self, channel_id: int, reread: bool) -> datetime | None:
        """When the channel's unfinished import began, across restarts."""
        pool = await self.pool()
        table = "import_rereads" if reread else "pending_imports"
        return await pool.fetchval(f"SELECT started FROM {table} WHERE channel_id = $1", channel_id)

    async def avatar(self, user_id: int, guild_id: int, key: str) -> tuple[bool, bytes | None]:
        """(stored, image); a stored avatar without an image is gone."""
        pool = await self.pool()
        row = await pool.fetchrow(
            "SELECT image FROM user_avatars WHERE user_id = $1 AND guild_id = $2 AND hash = $3",
            user_id, guild_id, key,
        )
        return (row is not None, row["image"] if row else None)

    async def save_avatar(self, user_id: int, guild_id: int, key: str, image: bytes | None) -> None:
        pool = await self.pool()
        await pool.execute(
            "INSERT INTO user_avatars (user_id, guild_id, hash, image) VALUES ($1, $2, $3, $4)"
            " ON CONFLICT (user_id, guild_id, hash) DO UPDATE SET image = excluded.image, stored = now()",
            user_id, guild_id, key, image,
        )

    async def avatars_to_store(self, limit: int) -> list[tuple[int, int, str]]:
        """Current avatars without a stored image: (user, guild or 0, hash)."""
        pool = await self.pool()
        rows = await pool.fetch(
            "SELECT p.user_id::int8, p.guild_id::int8, p.avatar FROM ("
            " SELECT user_id, 0::numeric AS guild_id, avatar FROM user_profiles"
            " UNION ALL SELECT user_id, guild_id, avatar FROM user_server_profiles) p"
            " WHERE p.avatar IS NOT NULL AND NOT EXISTS (SELECT 1 FROM user_avatars a"
            " WHERE a.user_id = p.user_id AND a.guild_id = p.guild_id AND a.hash = p.avatar)"
            " LIMIT $1",
            limit,
        )
        return [tuple(row) for row in rows]

    # --------------------------------------------------------- expressions

    async def load_expressions(self) -> tuple[list[tuple], list[tuple]]:
        """Every stored custom emoji and sticker as (id, name, server)."""
        pool = await self.pool()
        emojis = await pool.fetch("SELECT emoji_id::int8, name, guild_id::int8 FROM custom_emojis")
        stickers = await pool.fetch("SELECT sticker_id::int8, name, guild_id::int8 FROM stickers")
        return [tuple(row) for row in emojis], [tuple(row) for row in stickers]

    async def save_expressions(self, emojis: "list[Emoji]", stickers: "list[Sticker]") -> None:
        pool = await self.pool()
        if emojis:
            await pool.executemany(
                "INSERT INTO custom_emojis (emoji_id, name, animated, guild_id) VALUES ($1, $2, $3, $4)"
                " ON CONFLICT (emoji_id) DO UPDATE SET name = excluded.name, guild_id = excluded.guild_id"
                " WHERE excluded.guild_id IS NOT NULL",
                emojis,
            )
        if stickers:
            await pool.executemany(
                "INSERT INTO stickers (sticker_id, name, format, guild_id) VALUES ($1, $2, $3, $4)"
                " ON CONFLICT (sticker_id) DO UPDATE SET name = excluded.name, guild_id = excluded.guild_id"
                " WHERE excluded.guild_id IS NOT NULL",
                stickers,
            )

    async def expressions_to_store(self, limit: int) -> tuple[list[tuple], list[tuple]]:
        """Emojis (id, name, animated) and stickers (id, name, format)
        whose image was not downloaded yet, ``limit`` together."""
        pool = await self.pool()
        emojis = await pool.fetch(
            "SELECT emoji_id::int8, name, animated FROM custom_emojis WHERE stored IS NULL LIMIT $1", limit
        )
        stickers = await pool.fetch(
            "SELECT sticker_id::int8, name, format FROM stickers WHERE stored IS NULL LIMIT $1", limit - len(emojis)
        )
        return [tuple(row) for row in emojis], [tuple(row) for row in stickers]

    async def save_expression_image(self, table: str, item_id: int, image: bytes | None) -> None:
        key = {"custom_emojis": "emoji_id", "stickers": "sticker_id"}[table]
        pool = await self.pool()
        await pool.execute(f"UPDATE {table} SET image = $2, stored = now() WHERE {key} = $1", item_id, image)

    # ----------------------------------------------------------- reactions

    async def known_reactions(self, counts: Sequence[ReactionCount]) -> set[ReactionCount]:
        """Those whose stored people already add up to Discord's count."""
        if not counts:
            return set()
        pool = await self.pool()
        rows = await pool.fetch(
            "SELECT c.at FROM unnest($1::numeric[], $2::text[], $3::int[])"
            " WITH ORDINALITY AS c (message_id, emoji, count, at)"
            " WHERE c.count = (SELECT count(*) FROM reactions r"
            " WHERE r.message_id = c.message_id AND r.emoji = c.emoji)"
            " + coalesce((SELECT x.count FROM reaction_extras x"
            " WHERE x.message_id = c.message_id AND x.emoji = c.emoji), 0)",
            *map(list, zip(*counts)),
        )
        return {counts[row["at"] - 1] for row in rows}

    async def apply_reactions(
        self, events: Sequence[ReactionEvent], counts: Sequence[ReactionCount] = ()
    ) -> None:
        """Add and remove reactions in the order they happened. ``counts``
        are Discord's for emojis whose people are now all stored."""
        if not events:
            return
        pool = await self.pool()
        async with pool.acquire() as conn, conn.transaction():
            for removed, run in groupby(events, key=lambda event: event.removed):
                group = list(run)
                if removed:
                    await conn.executemany(
                        "DELETE FROM reactions WHERE message_id = $1"
                        " AND ($2::numeric IS NULL OR user_id = $2)"
                        " AND ($3::text IS NULL OR emoji = $3)",
                        [(e.message_id, e.user_id, e.emoji) for e in group],
                    )
                    everyone = [(e.message_id, e.emoji) for e in group if e.user_id is None]
                    if everyone:
                        await conn.executemany(
                            "DELETE FROM reaction_extras WHERE message_id = $1"
                            " AND ($2::text IS NULL OR emoji = $2)",
                            everyone,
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
            if counts:
                await conn.execute(
                    "INSERT INTO reaction_extras (message_id, emoji, count)"
                    " SELECT c.message_id, c.emoji, c.count - n.people"
                    " FROM unnest($1::numeric[], $2::text[], $3::int[]) AS c (message_id, emoji, count),"
                    " LATERAL (SELECT count(*)::int AS people FROM reactions r"
                    " WHERE r.message_id = c.message_id AND r.emoji = c.emoji) n"
                    " WHERE c.count > n.people"
                    " ON CONFLICT (message_id, emoji) DO UPDATE SET count = excluded.count",
                    *map(list, zip(*{(c.message_id, c.emoji): c for c in counts}.values())),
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

    async def latest_message_ids(self, channel_ids: list[int]) -> dict[int, int]:
        """The newest stored message of each channel that has any."""
        pool = await self.pool()
        rows = await pool.fetch(
            "SELECT c.id::int8, m.message_id::int8 FROM unnest($1::numeric[]) AS c (id)"
            " CROSS JOIN LATERAL (SELECT message_id FROM messages"
            " WHERE channel_id = c.id ORDER BY time DESC LIMIT 1) m",
            channel_ids,
        )
        return {row[0]: row[1] for row in rows}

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
            " WHERE channel_id = $1 AND kind = 0"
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
        self, channel_id: int, last_message_id: int, until_message_id: int, label: str
    ) -> None:
        pool = await self.pool()
        await pool.execute(
            "INSERT INTO import_rereads"
            " (channel_id, last_message_id, until_message_id, label)"
            " VALUES ($1, $2, $3, $4) ON CONFLICT (channel_id)"
            " DO UPDATE SET last_message_id = excluded.last_message_id,"
            " until_message_id = excluded.until_message_id,"
            " label = excluded.label, stopped = false",
            channel_id,
            last_message_id,
            until_message_id,
            label,
        )

    async def stop_reread(self, channel_id: int) -> None:
        """Keep a failed re-read's place without resuming it by itself."""
        pool = await self.pool()
        await pool.execute(
            "UPDATE import_rereads SET stopped = true WHERE channel_id = $1",
            channel_id,
        )

    async def get_reread(self, channel_id: int) -> tuple[int, int, str] | None:
        """(last message read, message to stop before, label) of a
        channel's unfinished re-read, stopped or not."""
        pool = await self.pool()
        row = await pool.fetchrow(
            "SELECT last_message_id, until_message_id, label"
            " FROM import_rereads WHERE channel_id = $1",
            channel_id,
        )
        return (int(row[0]), int(row[1]), row[2]) if row else None

    async def finish_reread(self, channel_id: int) -> None:
        pool = await self.pool()
        await pool.execute(
            "DELETE FROM import_rereads WHERE channel_id = $1", channel_id
        )

    async def list_rereads(self) -> list[tuple[int, int, int, str]]:
        """(channel_id, last message read, message to stop before, label)
        of interrupted re-reads to resume."""
        pool = await self.pool()
        rows = await pool.fetch(
            "SELECT channel_id, last_message_id, until_message_id, label"
            " FROM import_rereads WHERE NOT stopped"
        )
        return [(int(row[0]), int(row[1]), int(row[2]), row[3]) for row in rows]

    async def insert_messages(
        self,
        rows: "Sequence[MessageRow]",
    ) -> None:
        """Stores messages. One that is already there gets the text and
        metadata as they are now (it was edited, or stored before metadata
        was collected); what is deleted stays deleted."""
        if not rows:
            return
        pool = await self.pool()
        await pool.executemany(
            "INSERT INTO messages"
            " (message_id, guild_id, user_id, channel_id, content, time,"
            " type, kind, metadata)"
            " VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)"
            " ON CONFLICT (message_id) DO UPDATE SET content = excluded.content,"
            " type = excluded.type, kind = excluded.kind,"
            " metadata = coalesce(excluded.metadata, messages.metadata)"
            " WHERE (messages.content, messages.type, messages.kind) IS DISTINCT FROM"
            " (excluded.content, excluded.type, excluded.kind)"
            " OR (excluded.metadata IS NOT NULL"
            " AND messages.metadata IS DISTINCT FROM excluded.metadata)",
            rows,
        )
