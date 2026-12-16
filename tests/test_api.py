import asyncio
from datetime import datetime

import pytest
from aiohttp.test_utils import TestClient, TestServer

from markovbot import api
from markovbot.expressions import Emoji, Expressions, Sticker
from markovbot.profiles import Profiles
from markovbot.reactions import ReactionEvent

KEY = "k" * 32


class FakeDb:
    def __init__(self):
        self.rows = []
        self.reactions, self.counts = [], []
        self.emojis, self.stickers = [], []
        self.deleted = []
        self.profiles = []

    async def mark_deleted(self, ids, inferred=False):
        self.deleted.append((ids, inferred))

    async def save_profiles(self, users, members):
        self.profiles.append((users, members))

    async def avatar(self, user_id, guild_id, key):
        return True, b"RIFF....WEBP"

    async def apply_reactions(self, events, counts=()):
        self.reactions.extend(events)
        self.counts.extend(counts)

    async def known_reactions(self, counts):
        return {c for c in counts if c in self.counts}

    async def save_expressions(self, emojis, stickers):
        self.emojis += emojis
        self.stickers += stickers

    async def insert_messages(self, rows):
        self.rows.extend(rows)

    async def latest_message_id(self, channel_id, user_id=None):
        ids = [row[0] for row in self.rows if row[3] == channel_id]
        return max(ids) if ids else None

    async def latest_message_ids(self, channel_ids):
        found = {i: await self.latest_message_id(i) for i in channel_ids}
        return {i: latest for i, latest in found.items() if latest}

    async def message_count(self, channel_id, user_id=None):
        return sum(1 for row in self.rows if row[3] == channel_id)

    async def top_authors(self, channel_id, limit):
        counts = {}
        for row in self.rows:
            if row[3] == channel_id:
                counts[row[2]] = counts.get(row[2], 0) + 1
        return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:limit]


class FakeMirror:
    def __init__(self):
        self.loaded = asyncio.Event()
        self.loaded.set()
        self.messages_ready = self.loaded
        self.ids = set()

    async def add_messages(self, rows):
        fresh = {row[0] for row in rows} - self.ids
        self.ids |= fresh
        return len(fresh)


    def deleted_among(self, ids):
        return []

    def missing(self, channel_id, after, until, present):
        return sorted(i for i in self.ids if after < i <= until and i not in present)

    async def mark_deleted(self, ids):
        known = self.ids & set(ids)
        self.ids -= known
        return len(known)


class FakeConfig:
    semantic_auto_embed = False
    display_timezone = "Europe/Istanbul"


class FakeBot:
    def __init__(self):
        self.db = FakeDb()
        self.mirror = FakeMirror()
        self.profiles = Profiles(self.db)
        self.expressions = Expressions(self.db)
        self.config = FakeConfig()


def message(id_, **extra):
    return {"id": str(id_), "guild_id": "10", "channel_id": "20", "author_id": "30",
            "content": f"hello {id_}", "timestamp": "2024-05-01T12:00:00.000000+00:00", **extra}


def run(test):
    async def wrapper():
        bot = FakeBot()
        async with TestClient(TestServer(api.create_app(bot, KEY))) as client:
            await test(client, bot)
    asyncio.run(wrapper())


AUTH = {"Authorization": f"Bearer {KEY}"}


def test_health_needs_no_key():
    async def test(client, bot):
        response = await client.get("/api/health")
        assert response.status == 200
    run(test)


def test_wrong_or_missing_key_is_refused():
    async def test(client, bot):
        assert (await client.post("/api/messages", json={"messages": []})).status == 401
        response = await client.get("/api/channels/20", headers={"Authorization": "Bearer nope"})
        assert response.status == 401
    run(test)


def test_ingest_stores_rows_once_and_reports_channel_state():
    async def test(client, bot):
        body = {"messages": [message(1), message(2)]}
        response = await client.post("/api/messages", json=body, headers=AUTH)
        assert await response.json() == {"received": 2, "inserted": 2, "deleted": 0}
        response = await client.post("/api/messages", json=body, headers=AUTH)
        assert await response.json() == {"received": 2, "inserted": 0, "deleted": 0}
        assert bot.db.rows[0][:6] == (1, 10, 30, 20, "hello 1", datetime(2024, 5, 1, 12, 0))
        state = await (await client.get("/api/channels/20", headers=AUTH)).json()
        assert state == {"channel_id": "20", "count": 4, "latest_message_id": "2"}
    run(test)


def test_authors_lists_top_authors_with_the_channel_count():
    async def test(client, bot):
        body = {"messages": [message(1), message(2, author_id="31"), message(3, author_id="31")]}
        await client.post("/api/messages", json=body, headers=AUTH)
        response = await client.get("/api/channels/20/authors?limit=1", headers=AUTH)
        assert await response.json() == {
            "channel_id": "20", "count": 3, "authors": [{"user_id": "31", "count": 2, "name": None, "avatar": None}],
        }
        for limit in ("0", "26", "x"):
            response = await client.get(f"/api/channels/20/authors?limit={limit}", headers=AUTH)
            assert response.status == 400
        assert (await client.get("/api/channels/20/authors")).status == 401
    run(test)


@pytest.mark.parametrize("bad", [
    {"messages": "nope"},
    {"messages": [message("x")]},
    {"messages": [message(1, content=None)]},
    {"messages": [message(1, content="a" * 5001)]},
    {"messages": [message(1, timestamp="yesterday")]},
    {"messages": [message(i) for i in range(1, 502)]},
    {"messages": [message(1, raw="text")]},
    {"messages": [message(1, raw={"type": "0"})]},
    {"messages": [message(5)], "span": {"channel_id": "20", "after": "5", "until": "9"}},
])
def test_invalid_bodies_are_rejected(bad):
    async def test(client, bot):
        response = await client.post("/api/messages", json=bad, headers=AUTH)
        assert response.status == 400
        assert bot.db.rows == []
    run(test)


def test_a_span_marks_stored_messages_it_lacks_as_deleted():
    async def test(client, bot):
        await client.post("/api/messages", json={"messages": [message(i) for i in (1, 2, 3, 9)]}, headers=AUTH)
        body = {"messages": [message(3)], "span": {"channel_id": "20", "after": "1", "until": "5"}}
        assert (await (await client.post("/api/messages", json=body, headers=AUTH)).json())["deleted"] == 1
        assert bot.db.deleted == [([2], True)]
    run(test)


def test_deletions_seen_live_are_marked():
    async def test(client, bot):
        await client.post("/api/messages", json={"messages": [message(1)]}, headers=AUTH)
        response = await client.post("/api/deletions", json={"message_ids": ["1", "7"]}, headers=AUTH)
        assert await response.json() == {"received": 2, "deleted": 1}
        assert bot.db.deleted == [([1, 7], False)]
        assert (await client.post("/api/deletions", json={"message_ids": ["x"]}, headers=AUTH)).status == 400
        assert (await client.post("/api/deletions", json={"message_ids": ["1"]})).status == 401
    run(test)


def test_profiles_come_with_messages_and_on_their_own():
    async def test(client, bot):
        raw = {"type": 0, "author": {"id": "30", "username": "ayse", "avatar": "abc"}, "member": {"nick": "Ayşe"}}
        await client.post("/api/messages", json={"messages": [message(1, raw=raw)]}, headers=AUTH)
        assert bot.profiles.get(10, 30)["nick"] == "Ayşe"
        body = {"users": [{"id": "30", "username": "ayse", "bio": "hi"}],
                "members": [{"guild_id": "10", "user_id": "30", "nick": None}]}
        assert (await client.post("/api/profiles", json=body, headers=AUTH)).status == 200
        assert bot.profiles.get(10, 30)["nick"] is None
        assert bot.profiles.user(30)["bio"] == "hi" and bot.profiles.user(30)["avatar"] == "abc"
        authors = await (await client.get("/api/channels/20/authors", headers=AUTH)).json()
        assert authors["authors"][0]["name"] == "ayse"
        assert authors["authors"][0]["avatar"].startswith("data:image/webp;base64,")
        assert (await client.post("/api/profiles", json=body)).status == 401
    run(test)


def reaction(**extra):
    return {"type": "add", "message_id": "1", "guild_id": "10", "channel_id": "20", "user_id": "30",
            "emoji": {"id": None, "name": "❤️"}, **extra}


def test_known_reactions_are_told_apart_by_discords_count():
    async def test(client, bot):
        body = {"reactions": [reaction()], "counts": [{"message_id": "1", "emoji": reaction()["emoji"], "count": 3}]}
        assert (await client.post("/api/reactions", json=body, headers=AUTH)).status == 200
        ask = {"counts": [*body["counts"], {**body["counts"][0], "count": 4}]}
        assert (await client.post("/api/reactions/known", json=ask)).status == 401
        response = await client.post("/api/reactions/known", json=ask, headers=AUTH)
        assert await response.json() == {"known": [True, False]}
        for count in (0, True, "3", None):
            bad = {"counts": [{**body["counts"][0], "count": count}]}
            assert (await client.post("/api/reactions/known", json=bad, headers=AUTH)).status == 400
    run(test)


def test_emojis_and_stickers_are_kept_from_messages_and_reactions():
    async def test(client, bot):
        raw = {"type": 0, "author": {"id": "30", "username": "ayse"},
               "sticker_items": [{"id": "7001", "name": "wave", "format_type": 3}],
               "reactions": [{"emoji": {"id": "43", "name": "kek"}, "count": 1}]}
        sent = message(1, content="hi <a:pepe:420000000000000000> <:pepe:420000000000000000>", raw=raw)
        for _ in range(2):  # the second time they are known
            await client.post("/api/messages", json={"messages": [sent]}, headers=AUTH)
        custom = {"id": "44", "name": "cat", "animated": True}
        body = {"reactions": [reaction(emoji=custom), reaction(), reaction(type="remove", emoji={"id": "45", "name": "x"})]}
        await client.post("/api/reactions", json=body, headers=AUTH)
        assert sorted(bot.db.emojis) == [Emoji(43, "kek", False), Emoji(44, "cat", True), Emoji(420000000000000000, "pepe", False)]
        assert bot.db.stickers == [Sticker(7001, "wave", 3)]
    run(test)


def test_a_servers_own_list_names_emojis_and_says_where_they_belong():
    async def test(client, bot):
        async def send(**body):
            return await client.post("/api/expressions", json=body, headers=AUTH)

        await client.post("/api/messages", json={"messages": [message(1, content="<:old:420000000000000000>")]}, headers=AUTH)
        lists = {"emojis": [{"id": "420000000000000000", "name": "new", "animated": False, "guild_id": "10"}],
                 "stickers": [{"id": "7001", "name": "wave", "format_type": 4, "guild_id": "10"}]}
        assert (await client.post("/api/expressions", json=lists)).status == 401
        assert await (await send(**lists)).json() == {"received": 2, "saved": 2}
        assert await (await send(**lists)).json() == {"received": 2, "saved": 0}
        # An old message spells the emoji's former name.
        await client.post("/api/messages", json={"messages": [message(2, content="<:old:420000000000000000>")]}, headers=AUTH)
        assert bot.db.emojis == [Emoji(420000000000000000, "old", False), Emoji(420000000000000000, "new", False, 10)]
        assert bot.db.stickers == [Sticker(7001, "wave", 4, 10)]
        for bad in ({"emojis": [{"id": "1", "name": "x"}]}, {"stickers": [{"id": "1", "name": "x", "guild_id": "10", "format_type": 9}]},
                    {"emojis": "x"}, {"emojis": [{"id": "1", "name": "", "guild_id": "10"}]}):
            assert (await send(**bad)).status == 400
    run(test)


def test_newest_messages_of_many_channels():
    async def test(client, bot):
        sent = [message(5), message(7), message(6, channel_id="21")]
        await client.post("/api/messages", json={"messages": sent}, headers=AUTH)
        assert (await client.post("/api/channels/latest", json={"channel_ids": ["20"]})).status == 401
        response = await client.post("/api/channels/latest", json={"channel_ids": ["20", "21", "22"]}, headers=AUTH)
        assert await response.json() == {"latest": {"20": "7", "21": "6"}}
        for bad in ({}, {"channel_ids": ["x"]}, {"channel_ids": ["1"] * 1001}):
            assert (await client.post("/api/channels/latest", json=bad, headers=AUTH)).status == 400
    run(test)


def test_reactions_are_passed_on_in_order():
    async def test(client, bot):
        custom = {"id": "42", "name": "pepe", "animated": True}
        body = {"reactions": [
            reaction(), reaction(emoji=custom), reaction(type="remove", user_id=None, emoji=custom),
            reaction(type="remove", user_id=None, emoji=None),
        ]}
        assert (await client.post("/api/reactions", json=body)).status == 401
        response = await client.post("/api/reactions", json=body, headers=AUTH)
        assert await response.json() == {"received": 4}
        assert bot.db.reactions == [
            ReactionEvent(1, 10, 20, 30, "❤️", "❤️"),
            ReactionEvent(1, 10, 20, 30, "42", "pepe", True),
            ReactionEvent(1, 10, 20, None, "42", "pepe", True, removed=True),
            ReactionEvent(1, 10, 20, removed=True),
        ]
    run(test)


@pytest.mark.parametrize("bad", [
    {"messages": []},
    {"reactions": ["x"]},
    {"reactions": [reaction(type="toggle")]},
    {"reactions": [reaction(user_id=None)]},
    {"reactions": [reaction(emoji=None)]},
    {"reactions": [reaction(emoji={"id": None, "name": "42"})]},
    {"reactions": [reaction(emoji={"id": "x", "name": "pepe"})]},
    {"reactions": [reaction()] * 1001},
])
def test_invalid_reactions_are_rejected(bad):
    async def test(client, bot):
        assert (await client.post("/api/reactions", json=bad, headers=AUTH)).status == 400
        assert bot.db.reactions == []
    run(test)


def test_period_is_given_as_message_ids_in_the_display_time_zone():
    async def test(client, bot):
        async def ask(**body):
            response = await client.post("/api/period", json=body, headers=AUTH)
            return response.status, await response.json()

        # 2024-01-01 and 2025-01-01 at 00:00 in Istanbul (UTC+3), as snowflakes.
        assert await ask(period="2024", language="tr") == (200, {
            "label": "2024", "first_message_id": str((1704056400000 - 1420070400000) << 22),
            "end_message_id": str((1735678800000 - 1420070400000) << 22),
        })
        assert await ask(period="tüm zamanlar", language="tr") == (
            200, {"label": "tüm zamanlar", "first_message_id": None, "end_message_id": None},
        )
        for bad in ("someday", "0000", "", None, "x" * 101):
            assert (await ask(period=bad))[0] == 400
        assert (await client.post("/api/period", json={"period": "2024"})).status == 401
    run(test)


def test_config_requires_a_long_key(tmp_path):
    path = tmp_path / "api.toml"
    path.write_text('[api]\nkey = "short"\n')
    with pytest.raises(SystemExit):
        api.load_config(str(path))
    path.write_text(f'[api]\nkey = "{KEY}"\nport = 9000\n')
    assert api.load_config(str(path)) == api.ApiConfig(key=KEY, port=9000)
