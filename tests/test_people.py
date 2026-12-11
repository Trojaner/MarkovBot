import asyncio
from types import SimpleNamespace

from markovbot import people


def run(coro):
    return asyncio.new_event_loop().run_until_complete(coro)


def setup(monkeypatch, members):
    """A server where ``members`` are members; everyone else has left."""
    calls = {"query": [], "user": []}

    class Real:
        async def query_members(self, *, user_ids, limit, cache):
            calls["query"].append(list(user_ids))
            return [SimpleNamespace(id=u, display_name=f"m{u}") for u in user_ids if u in members]

    async def fetch_user(user_id):
        calls["user"].append(user_id)
        return SimpleNamespace(id=user_id, display_name=f"u{user_id}")

    monkeypatch.setattr(people, "_found", type(people._found)())
    monkeypatch.setattr(people, "_gateway_guild", lambda guild: Real())
    guild = SimpleNamespace(id=1, get_member=lambda user_id: None)
    bot = SimpleNamespace(get_user=lambda user_id: None, fetch_user=fetch_user)
    return bot, guild, calls


def test_members_come_from_one_gateway_request_and_the_rest_as_users(monkeypatch):
    bot, guild, calls = setup(monkeypatch, members={1, 2, 3})
    found = run(people.lookup_many(bot, guild, [1, 2, 3, 4, 2]))
    assert calls["query"] == [[1, 2, 3, 4]]
    assert calls["user"] == [4]
    assert {u: f.display_name for u, f in found.items()} == {1: "m1", 2: "m2", 3: "m3", 4: "u4"}


def test_a_second_lookup_of_the_same_people_makes_no_requests(monkeypatch):
    bot, guild, calls = setup(monkeypatch, members={1})
    run(people.lookup_many(bot, guild, [1, 2]))
    run(people.lookup_many(bot, guild, [2, 1]))
    assert calls["query"] == [[1, 2]]
    assert calls["user"] == [2]
