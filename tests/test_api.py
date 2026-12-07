import asyncio
from datetime import datetime

import pytest
from aiohttp.test_utils import TestClient, TestServer

from markovbot import api

KEY = "k" * 32


class FakeDb:
    def __init__(self):
        self.rows = []

    async def insert_messages(self, rows):
        self.rows.extend(rows)

    async def latest_message_id(self, channel_id, user_id=None):
        ids = [row[0] for row in self.rows if row[3] == channel_id]
        return max(ids) if ids else None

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
        self.ids = set()

    async def add_messages(self, rows):
        fresh = {row[0] for row in rows} - self.ids
        self.ids |= fresh
        return len(fresh)


class FakeConfig:
    semantic_auto_embed = False


class FakeBot:
    def __init__(self):
        self.db = FakeDb()
        self.mirror = FakeMirror()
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
        assert await response.json() == {"received": 2, "inserted": 2}
        response = await client.post("/api/messages", json=body, headers=AUTH)
        assert await response.json() == {"received": 2, "inserted": 0}
        assert bot.db.rows[0] == (1, 10, 30, 20, "hello 1", datetime(2024, 5, 1, 12, 0))
        state = await (await client.get("/api/channels/20", headers=AUTH)).json()
        assert state == {"channel_id": "20", "count": 4, "latest_message_id": "2"}
    run(test)


def test_authors_lists_top_authors_with_the_channel_count():
    async def test(client, bot):
        body = {"messages": [message(1), message(2, author_id="31"), message(3, author_id="31")]}
        await client.post("/api/messages", json=body, headers=AUTH)
        response = await client.get("/api/channels/20/authors?limit=1", headers=AUTH)
        assert await response.json() == {
            "channel_id": "20", "count": 3, "authors": [{"user_id": "31", "count": 2}],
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
])
def test_invalid_bodies_are_rejected(bad):
    async def test(client, bot):
        response = await client.post("/api/messages", json=bad, headers=AUTH)
        assert response.status == 400
        assert bot.db.rows == []
    run(test)


def test_config_requires_a_long_key(tmp_path):
    path = tmp_path / "api.toml"
    path.write_text('[api]\nkey = "short"\n')
    with pytest.raises(SystemExit):
        api.load_config(str(path))
    path.write_text(f'[api]\nkey = "{KEY}"\nport = 9000\n')
    assert api.load_config(str(path)) == api.ApiConfig(key=KEY, port=9000)
