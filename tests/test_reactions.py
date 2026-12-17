"""Collecting who reacted: live from the gateway and during an import."""

import asyncio
from datetime import datetime
from types import SimpleNamespace as NS

import discord
import pytest

from markovbot import importer, reactions
from markovbot.expressions import Emoji, Expressions
from markovbot.insights.periods import parse_period
from markovbot.live import LiveCog
from markovbot.reactions import ReactionCount, ReactionEvent

PEPE = NS(id=42, name="pepe", animated=True)
HEART = NS(id=None, name="❤️")


class FakeDb:
    def __init__(self):
        self.messages, self.events, self.down = [], [], False
        self.counts, self.known, self.emojis = [], [], []
        self.rereads, self.stopped, self.pending, self.newest = {}, set(), [], None

    async def insert_messages(self, rows):
        self.messages.extend(rows)

    async def latest_message_id(self, channel_id, user_id=None):
        return self.newest

    async def save_reread(self, channel_id, last_message_id, until_message_id, label):
        self.rereads[channel_id] = (last_message_id, until_message_id, label)
        self.stopped.discard(channel_id)

    async def stop_reread(self, channel_id):
        self.stopped.add(channel_id)

    async def get_reread(self, channel_id):
        return self.rereads.get(channel_id)

    async def import_started(self, channel_id, reread):
        return None

    async def finish_reread(self, channel_id):
        del self.rereads[channel_id]

    async def list_rereads(self):
        return [(channel_id, *span) for channel_id, span in self.rereads.items() if channel_id not in self.stopped]

    async def add_pending_import(self, channel_id, user_id):
        self.pending.append(channel_id)

    async def apply_reactions(self, events, counts=()):
        if self.down:
            raise ConnectionError("database is down")
        self.events.extend(events)
        self.counts.extend(counts)

    async def known_reactions(self, counts):
        return {c for c in counts if c in self.known}

    async def save_expressions(self, emojis, stickers):
        self.emojis += emojis


async def add_messages(rows):
    return len(rows)


async def nothing(*_):
    pass


def make_bot(live_ingest="imported"):
    loaded = asyncio.Event()
    loaded.set()
    db = FakeDb()
    return NS(
        db=db, expressions=Expressions(db),
        mirror=NS(channels={(10, 20)}, loaded=loaded, add_messages=add_messages,
                  deleted_among=lambda ids: [], missing=lambda *_: []),
        config=NS(live_ingest=live_ingest, semantic_auto_embed=False),
        profiles=NS(save_objects=nothing, try_save=nothing), active_imports=set(), import_state_ok=False, languages={},
    )


def payload(channel_id=20, guild_id=10, bot=False, **extra):
    return NS(message_id=1, channel_id=channel_id, guild_id=guild_id, user_id=30,
              emoji=PEPE, member=NS(bot=bot), **extra)


def test_live_reactions_are_written_in_order():
    async def run():
        bot = make_bot()
        cog = LiveCog(bot)
        await cog.on_raw_reaction_add(payload())
        await cog.on_raw_reaction_remove(payload())
        await cog.on_raw_reaction_clear_emoji(payload())
        await cog.on_raw_reaction_clear(payload())
        bot.db.down = True
        await cog.flush()
        assert bot.db.events == []
        bot.db.down = False
        await cog.flush()
        assert bot.db.events == [
            ReactionEvent(1, 10, 20, 30, "42", "pepe", True),
            ReactionEvent(1, 10, 20, 30, "42", "pepe", True, removed=True),
            ReactionEvent(1, 10, 20, None, "42", "pepe", True, removed=True),
            ReactionEvent(1, 10, 20, removed=True),
        ]
    asyncio.run(run())


@pytest.mark.parametrize("mode, event, kept", [
    ("imported", payload(channel_id=21), 0),
    ("all", payload(channel_id=21), 1),
    ("all", payload(guild_id=None), 0),
    ("all", payload(bot=True), 0),
    ("off", payload(), 0),
])
def test_live_reactions_follow_the_message_scope(mode, event, kept):
    async def run():
        bot = make_bot(mode)
        cog = LiveCog(bot)
        await cog.on_raw_reaction_add(event)
        await cog.flush()
        assert len(bot.db.events) == kept
    asyncio.run(run())


class FakeReaction:
    def __init__(self, emoji, normal=(), burst=(), failures=0):
        self.emoji, self.failures = emoji, failures
        self.people = {discord.ReactionType.normal: normal, discord.ReactionType.burst: burst}
        self.count_details = NS(normal=len(normal), burst=len(burst))

    def users(self, type):
        async def flatten():
            if self.failures:
                self.failures -= 1
                raise TimeoutError
            return [NS(id=i, bot=i == 99) for i in self.people[type]]
        return NS(flatten=flatten)


def test_import_stores_who_reacted_and_rereads_a_message_that_failed(monkeypatch):
    real_sleep = asyncio.sleep
    monkeypatch.setattr(asyncio, "sleep", lambda _: real_sleep(0))
    monkeypatch.setattr(importer.generator, "invalidate_cache", lambda: None)
    monkeypatch.setattr(importer, "fetch_details", nothing)
    guild = NS(id=10)
    channel = NS(id=20, name="genel", guild=guild)

    def message(id_, *reacted):
        return NS(id=id_, guild=guild, channel=channel, author=NS(id=30, bot=False, system=False),
                  content="selam", created_at=datetime(2024, 5, 1), reactions=list(reacted))

    history = [
        message(101, FakeReaction("👍", normal=(31, 99))),
        message(102, FakeReaction(PEPE, normal=(31,), burst=(31, 32), failures=1)),
        message(103),
    ]

    async def read(limit, after, oldest_first):
        for item in history:
            if item.id > after.id:
                yield item

    channel.history = read

    async def run():
        bot = make_bot()
        await importer.run_import(bot, channel, after_id=100)
        assert [row[0] for row in bot.db.messages] == [101, 102, 103]
        # What was stored for the emoji goes first, then who uses it now.
        assert bot.db.events == [
            ReactionEvent(101, 10, 20, None, "👍", "👍", removed=True),
            ReactionEvent(101, 10, 20, 31, "👍", "👍"),
            ReactionEvent(102, 10, 20, None, "42", "pepe", True, removed=True),
            ReactionEvent(102, 10, 20, 31, "42", "pepe", True),
            ReactionEvent(102, 10, 20, 32, "42", "pepe", True),
        ]
        # As Discord counts them: the bot and the second super reaction too.
        assert bot.db.counts == [ReactionCount(101, "👍", 2), ReactionCount(102, "42", 3)]
        assert bot.db.emojis == [Emoji(42, "pepe", True)]
    asyncio.run(run())


def test_a_normal_import_asks_only_for_reactions_it_does_not_have(no_waits):
    async def run():
        bot = make_bot()
        # Live ingestion stored 101's reaction before the import got there.
        bot.db.known = [ReactionCount(101, "👍", 1)]
        await importer.run_import(bot, make_channel([(101, 0), (102, 0)], []), after_id=100)
        assert [row[0] for row in bot.db.messages] == [101, 102]
        assert bot.db.events == [
            ReactionEvent(102, 10, 20, None, "👍", "👍", removed=True),
            ReactionEvent(102, 10, 20, 31, "👍", "👍"),
        ]
    asyncio.run(run())


def test_plain_and_custom_emojis_are_keyed_apart():
    assert reactions.emoji_fields(HEART) == reactions.emoji_fields("❤️") == {"emoji": "❤️", "name": "❤️"}
    assert reactions.emoji_fields(PEPE) == {"emoji": "42", "name": "pepe", "animated": True}


class FakePost:
    def __init__(self, channel, content, embed):
        self.channel, self.content, self.embed = channel, content, embed

    async def edit(self, embed=None, **_):
        self.embed = embed
        self.channel.edits += 1


class FakeTextChannel:
    """Where the command ran; the import's messages after its first answer go here."""

    def __init__(self):
        self.posts, self.edits = [], 0

    async def send(self, content=None, embed=None, **_):
        self.posts.append(FakePost(self, content, embed))
        return self.posts[-1]


class FakeContext:
    """Its followup and edit go through the interaction token, which expires after 15 minutes."""

    def __init__(self):
        self.guild, self.guild_id, self.sent = None, None, []
        self.followup = self
        self.channel = FakeTextChannel()

    async def send(self, content=None, **_):
        self.sent.append(content)

    async def edit(self, **_):
        raise AssertionError("an import must not edit the interaction reply")


def make_channel(history, starts):
    guild = NS(id=10)
    channel = NS(id=20, name="genel", guild=guild)
    messages = [
        NS(id=id_, guild=guild, channel=channel, author=NS(id=30, bot=False, system=False), content="selam",
           created_at=datetime(2024, 5, 1), reactions=[FakeReaction("👍", normal=(31,), failures=failures)])
        for id_, failures in history
    ]

    async def read(limit, after, oldest_first):
        starts.append(after.id)
        for item in messages:
            if item.id > after.id:
                yield item

    channel.history = read
    return channel


@pytest.fixture
def no_waits(monkeypatch):
    real_sleep = asyncio.sleep
    monkeypatch.setattr(asyncio, "sleep", lambda _: real_sleep(0))
    monkeypatch.setattr(importer.generator, "invalidate_cache", lambda: None)
    monkeypatch.setattr(importer, "fetch_details", nothing)


def test_a_period_is_read_again_and_continues_after_an_outage(no_waits, monkeypatch):
    monkeypatch.setattr(importer, "IMPORT_MAX_RETRIES", 0)
    first = parse_period("2024").message_ids()[0]
    end = parse_period("2024").message_ids()[1]
    starts = []
    channel = make_channel([(first - 1, 0), (first, 0), (first + 5, 1), (end - 1, 0), (end, 0)], starts)

    async def run():
        bot = make_bot()
        bot.import_state_ok = True
        bot.db.newest = end + 100
        await importer.import_period(bot, channel, parse_period("2024"), FakeContext())  # first + 5 fails: paused
        (_, after_id, until_id, _), = await bot.db.list_rereads()
        assert (after_id, until_id) == (first, end)
        await importer.run_import(bot, channel, after_id=after_id, until_id=until_id)
        assert starts == [first - 1, first]
        assert [event.message_id for event in bot.db.events if not event.removed] == [first, first + 5, end - 1]
        assert bot.db.rereads == {} and bot.db.pending == []
    asyncio.run(run())


def test_a_period_does_not_ask_who_reacted_when_everyone_is_stored(no_waits):
    first, end = parse_period("2024").message_ids()
    channel = make_channel([(first, 99), (first + 5, 0)], [])  # asking about the first would fail

    async def run():
        bot = make_bot()
        bot.db.newest = end
        bot.db.known = [ReactionCount(first, "👍", 1)]
        await importer.import_period(bot, channel, parse_period("2024"), FakeContext())
        assert {event.message_id for event in bot.db.events} == {first + 5}
    asyncio.run(run())


def test_a_failed_period_waits_and_continues_where_it_stopped(no_waits, monkeypatch):
    monkeypatch.setattr(importer, "IMPORT_BATCH_SIZE", 1)
    first, end = parse_period("2024").message_ids()
    starts = []
    channel = make_channel([(first, 0), (first + 5, 0), (end - 1, 0)], starts)

    async def run():
        bot, ctx = make_bot(), FakeContext()
        bot.db.newest = end + 100
        insert = bot.db.insert_messages

        async def refuse_second(rows):
            if rows[0][0] == first + 5:
                raise ValueError("refused")
            await insert(rows)

        bot.db.insert_messages = refuse_second
        with pytest.raises(ValueError):
            await importer.import_period(bot, channel, parse_period("2024"), ctx)
        assert await bot.db.list_rereads() == []  # would fail again every few minutes
        assert "`continue`" in ctx.channel.posts[-1].content

        bot.db.insert_messages = insert
        await importer.continue_period(bot, channel, ctx)
        assert starts == [first - 1, first]
        assert [row[0] for row in bot.db.messages] == [first, first + 5, end - 1]
        assert bot.db.pending == []

        await importer.continue_period(bot, channel, ctx)  # finished: nothing left
        assert ctx.sent[-1].startswith("No unfinished period import")
        assert len(starts) == 2
    asyncio.run(run())


def test_a_period_stops_at_the_newest_stored_message(no_waits):
    """Anything newer would hide the gap before it from the next import."""
    async def run():
        bot = make_bot()
        bot.db.newest = 102
        channel = make_channel([(101, 0), (102, 0), (103, 0)], [])
        await importer.import_period(bot, channel, parse_period("all time"), FakeContext())
        assert [row[0] for row in bot.db.messages] == [101, 102]
    asyncio.run(run())


def test_progress_and_the_result_are_messages_in_the_channel(no_waits, monkeypatch):
    monkeypatch.setattr(importer, "IMPORT_BATCH_SIZE", 1)

    async def run():
        bot, ctx = make_bot(), FakeContext()
        await importer.run_import(bot, make_channel([(101, 0), (102, 0), (103, 0)], []), after_id=100, ctx=ctx)
        progress, done = ctx.channel.posts
        assert progress.embed.description == "Imported messages: 3" and ctx.channel.edits == 2
        assert done.embed.description == "Done: Imported 3 messages"
    asyncio.run(run())


@pytest.mark.parametrize("newest, notice", [
    (None, "This channel has no imported messages yet. Run /import without a period first."),
    (102, "No imported messages to read again for 2024."),
])
def test_a_period_without_stored_messages_reads_nothing(newest, notice):
    async def run():
        bot, ctx, starts = make_bot(), FakeContext(), []
        bot.db.newest = newest
        await importer.import_period(bot, make_channel([(101, 0)], starts), parse_period("2024"), ctx)
        assert ctx.sent == [notice] and starts == []
    asyncio.run(run())
