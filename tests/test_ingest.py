"""What is kept of a message, which messages commands see, and how
deletions and profiles follow what Discord returns."""

import asyncio
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS

import discord
import numpy as np
import pytest

from markovbot import expressions, importer, messages, people, profiles
from markovbot.expressions import Emoji, Expressions, Sticker
from markovbot.insights.data import scope_mask
from markovbot.insights.periods import parse_period
from markovbot.messages import MessageRow
from markovbot.mirror import BOT, PERSON, SYSTEM, Mirror
from markovbot.profiles import Profiles
from tests.test_mirror import make_config

GUILD, CHANNEL = 10, 20
AYSE, HELPER = 30, 99
AT = datetime(2024, 5, 1)
ALL = parse_period("all time")


@pytest.mark.parametrize("raw, kind", [
    ({"type": 0, "author": {"id": "1"}}, PERSON),
    ({"type": 19, "author": {"id": "1"}}, PERSON),
    ({"type": 0, "author": {"id": "1", "bot": True}}, BOT),
    ({"type": 20, "author": {"id": "1", "bot": True}}, BOT),
    ({"type": 0, "author": {"id": "1"}, "webhook_id": "1"}, BOT),
    ({"type": 7, "author": {"id": "1"}}, SYSTEM),
    ({"type": 0, "author": {"id": "1", "bot": True, "system": True}}, SYSTEM),
])
def test_who_wrote_a_message(raw, kind):
    assert messages.kind_of(raw) == kind


def test_metadata_keeps_what_came_with_the_text_and_is_the_same_on_every_reading():
    def read(signature):
        return messages.metadata_of({
            "type": 19, "flags": 0, "author": {"id": "1", "username": "ayse"}, "content": "look",
            "mentions": [{"id": "5", "username": "can"}],
            "message_reference": {"message_id": "7", "channel_id": "20"},
            "attachments": [{"id": "8", "filename": "a.mp4", "content_type": "video/mp4", "size": 5,
                             "url": f"https://cdn.discordapp.com/attachments/1/8/a.mp4?ex={signature}&hm=1"}],
            "embeds": [{"type": "video", "url": "https://example.com/?v=1", "title": "nul\0"}],
        })

    found = json.loads(read("aa"))
    assert found == {
        "mentions": ["5"], "reference": {"message_id": "7", "channel_id": "20"},
        "attachments": [{"id": "8", "filename": "a.mp4", "content_type": "video/mp4", "size": 5,
                         "url": "https://cdn.discordapp.com/attachments/1/8/a.mp4"}],
        "embeds": [{"type": "video", "url": "https://example.com/?v=1", "title": "nul"}],
    }
    assert read("aa") == read("bb")


def test_oversized_metadata_loses_its_largest_part_only():
    raw = {"author": {"id": "1"}, "embeds": [{"description": "x" * 70_000}], "mentions": [{"id": "5"}]}
    assert json.loads(messages.metadata_of(raw)) == {"mentions": ["5"], "left_out": ["embeds"]}


class FakeDb:
    """The parts of the database that decide something."""

    def __init__(self):
        self.rows, self.inferred, self.saved, self.pending = {}, set(), [], set()
        self.expressions = []

    async def insert_messages(self, rows):
        self.rows.update((row.message_id, row) for row in rows)

    async def mark_deleted(self, ids, inferred=False):
        (self.inferred.update if inferred else self.inferred.difference_update)(ids)

    async def revive(self, ids):
        back = [i for i in ids if i in self.inferred]
        self.inferred.difference_update(back)
        return back

    async def save_profiles(self, users, members):
        self.saved.append((users, members))

    async def latest_message_id(self, channel_id, user_id=None):
        return max(self.rows, default=None)

    async def message_count(self, channel_id, user_id=None):
        return len(self.rows)

    async def apply_reactions(self, events, counts=()):
        pass

    async def save_expressions(self, emojis, stickers):
        self.expressions += [*emojis, *stickers]

    async def add_pending_import(self, channel_id, user_id):
        self.pending.add(channel_id)

    async def remove_pending_import(self, channel_id):
        self.pending.discard(channel_id)

    async def import_started(self, channel_id, reread):
        return None


@pytest.fixture
def bot(tmp_path):
    db = FakeDb()
    mirror = Mirror(make_config(tmp_path), db=None)
    asyncio.run(mirror.start())
    yield NS(
        db=db, mirror=mirror, profiles=Profiles(db), expressions=Expressions(db), languages={}, active_imports=set(), import_state_ok=True,
        config=NS(semantic_auto_embed=False),
    )
    mirror.close()


def row(id_, user=AYSE, kind=PERSON, content="merhaba"):
    return MessageRow(id_, GUILD, user, CHANNEL, content, AT, 7 if kind == SYSTEM else 0, kind, "{}")


def seen(bot, mask):
    return bot.mirror.snapshot().message_id[mask].tolist()


def test_commands_see_people_and_a_bot_only_when_asked_about_it(bot, tmp_path):
    asyncio.run(messages.store(bot, [row(1), row(2, HELPER, BOT), row(3, 98, BOT), row(4, kind=SYSTEM)]))
    again = Mirror(make_config(tmp_path), db=None)
    asyncio.run(again.start())
    for mirror in (bot.mirror, again):
        snap = mirror.snapshot()

        def ids(**scope):
            return snap.message_id[scope_mask(snap, GUILD, ALL, **scope)].tolist()

        assert ids() == [1]
        assert ids(user_id=HELPER) == [2]
        assert ids(user_id=AYSE) == [1]
        assert ids(subject=HELPER) == [1, 2]
        assert ids(bots=True) == [1, 2, 3]  # /search
    again.close()


def test_reading_a_message_again_corrects_what_was_stored(bot):
    """Earlier versions stored webhooks as people; edits may be missed."""
    async def run():
        assert await messages.store(bot, [row(1), row(2)]) == 2
        assert await messages.store(bot, [row(1, kind=BOT), row(2, content="selam")]) == 0

    asyncio.run(run())
    snap = bot.mirror.snapshot()
    assert snap.kind.tolist() == [BOT, PERSON]
    assert bot.mirror.contents([1]) == ["selam"]


def test_only_a_presumed_deletion_is_taken_back(bot):
    async def run():
        await messages.store(bot, [row(i) for i in (1, 2, 3, 9)])
        await bot.db.mark_deleted([3])
        await bot.mirror.mark_deleted([3])
        assert await messages.remove_missing(bot, CHANNEL, 1, 5, []) == 1  # 2; 3 is marked already
        assert seen(bot, bot.mirror.snapshot().visible()) == [1, 9]
        await messages.store(bot, [row(2), row(3)])
        assert seen(bot, bot.mirror.snapshot().visible()) == [1, 2, 9]

    asyncio.run(run())


def channel(history):
    """A channel whose history holds (id, author, type) entries."""
    guild = NS(id=GUILD)
    place = NS(id=1, name="genel", guild=guild)
    items = [
        NS(id=id_, guild=guild, channel=NS(id=CHANNEL), author=author, content="selam", type=NS(value=kind),
           created_at=AT, reactions=[])
        for id_, author, kind in history
    ]

    async def read(limit, after, oldest_first):
        for item in items:
            if item.id > after.id:
                yield item

    place.history = read
    place.id = CHANNEL
    return place


def person(id_=AYSE, bot=False):
    return NS(id=id_, name=f"user{id_}", bot=bot, system=False)


@pytest.fixture
def details(monkeypatch):
    asked = []

    async def fetch(_bot, _guild, ids, _since):
        asked.extend(ids)

    monkeypatch.setattr(importer, "fetch_details", fetch)
    monkeypatch.setattr(importer.generator, "invalidate_cache", lambda: None)
    monkeypatch.setattr(importer, "IMPORT_BATCH_SIZE", 2)
    return asked


def test_an_import_keeps_everything_and_notices_what_is_gone(bot, details):
    new = messages.snowflake_at(datetime.now(timezone.utc))  # stored while the import ran
    history = [(21, person(), 0), (22, person(HELPER, bot=True), 0), (24, person(), 7), (26, person(), 0)]

    async def run():
        await messages.store(bot, [row(i) for i in (21, 23, 25, 27, new)])
        await importer.run_import(bot, channel(history), after_id=CHANNEL)

    asyncio.run(run())
    snap = bot.mirror.snapshot()
    assert snap.message_id[snap.deleted].tolist() == [23, 25, 27]
    assert {i: r.kind for i, r in bot.db.rows.items() if i in (21, 22, 24)} == {21: PERSON, 22: BOT, 24: SYSTEM}
    assert details == [AYSE, HELPER]  # once each, over several batches
    assert bot.profiles.user(HELPER)["bot"] is True


@pytest.mark.parametrize("until, gone", [(None, []), (26, [25])])
def test_an_import_marks_nothing_outside_what_it_read(bot, details, until, gone):
    """Without any message Discord may just refuse the history."""
    history = [(24, person(), 0), (28, person(), 0)] if until else []

    async def run():
        await messages.store(bot, [row(i) for i in (21, 25, 27)])
        await importer.run_import(bot, channel(history), after_id=23, until_id=until)

    if until:
        bot.db.save_reread = bot.db.finish_reread = lambda *_: asyncio.sleep(0)
    asyncio.run(run())
    snap = bot.mirror.snapshot()
    assert snap.message_id[snap.deleted].tolist() == gone


def test_profiles_are_written_when_they_change_and_short_payloads_erase_nothing():
    db = FakeDb()
    known = Profiles(db)
    full = {"id": "30", "username": "ayse", "global_name": "Ayşe", "avatar": "a1", "banner": "b1"}

    async def run():
        await known.save([profiles.user_of(full)], [profiles.member_of(GUILD, "30", {"roles": ["1"]})])
        await known.save([profiles.user_of({"id": "30", "username": "ayse", "avatar": "a1"})])
        assert len(db.saved) == 1 and db.saved[0][1] == []  # nothing of their own in the server
        await known.save([profiles.user_of({"id": "30", "username": "ayse", "avatar": None})],
                         [profiles.member_of(GUILD, "30", {"nick": "Ayşe H.", "avatar": "s1"})])

    asyncio.run(run())
    assert known.user(30)["avatar"] is None and known.user(30)["banner"] == "b1"
    shown = known.get(GUILD, 30)
    assert shown["nick"] == "Ayşe H." and "/guilds/10/users/30/avatars/s1.png" in shown["avatar_url"]
    assert known.get(11, 30)["nick"] is None


def test_a_profile_reads_the_same_from_a_message_and_from_the_client():
    """Otherwise the two would overwrite each other for ever."""
    message = {"id": "30", "username": "ayse", "avatar_decoration_data": {"asset": "a", "sku_id": "1", "expires_at": None},
               "primary_guild": {"tag": "X", "badge": "b", "identity_guild_id": "5", "identity_enabled": True},
               "collectibles": {"nameplate": {"sku_id": "2", "asset": "n", "label": "L", "palette": "p", "type": 2}}}
    client = {"id": "30", "username": "ayse", "bot": False, "system": False,
              "avatar_decoration_data": {"asset": "a", "sku_id": "1"},
              "primary_guild": {"identity_guild_id": "5", "identity_enabled": True, "tag": "X", "badge": "b"},
              "collectibles": {"nameplate": {"asset": "n", "sku_id": "2", "label": "L", "palette": "p"}}}
    assert profiles.user_of(message) == profiles.user_of(client)
    assert profiles.member_of(1, "30", {"roles": ["2", "1"], "joined_at": "2024-05-01T10:00:00.123000+00:00"}) == (
        profiles.member_of(1, "30", {"roles": ["1", "2"], "joined_at": "2024-05-01T10:00:00.123Z"}))


def test_a_webhook_gets_no_profile():
    raw = {"webhook_id": "5", "author": {"id": "5", "username": "Ayşe"}, "mentions": [{"id": "6", "username": "can"}]}
    users, members = profiles.from_message(GUILD, raw)
    assert [u["user_id"] for u in users] == [6] and members == []


def test_an_avatar_is_downloaded_once_and_then_read_from_storage(monkeypatch):
    monkeypatch.setattr(people, "_avatars", type(people._avatars)())
    stored, downloads = {}, []

    class Db(FakeDb):
        async def avatar(self, *key):
            return key in stored, stored.get(key)

        async def save_avatar(self, user_id, guild_id, key, image):
            stored[user_id, guild_id, key] = image

    async def get_from_cdn(url):
        downloads.append(url)
        return b"image"

    db = Db()
    bot = NS(db=db, profiles=Profiles(db), http=NS(get_from_cdn=get_from_cdn))

    async def run():
        await bot.profiles.save([profiles.user_of({"id": "30", "username": "ayse", "avatar": "a1"})])
        who = people.stored(bot, NS(id=GUILD), 30)
        assert await people.avatar(bot, who) == b"image"
        people._avatars.clear()  # as after a restart
        assert await people.avatar(bot, who) == b"image"

    asyncio.run(run())
    assert downloads == ["https://cdn.discordapp.com/avatars/30/a1.webp?size=256"]


def test_emojis_and_stickers_are_found_wherever_a_message_has_them():
    big = 420000000000000000
    raw = {
        "author": {"id": "1"},
        "embeds": [{"description": f"<:in_embed:{big}>", "url": f"https://example.com/<{big}>"}],
        "components": [{"components": [{"type": 2, "emoji": {"id": "2", "name": "button"}}]}],
        "poll": {"answers": [{"poll_media": {"text": "x", "emoji": {"id": "3", "name": "poll", "animated": True}}}]},
        "reactions": [{"emoji": {"id": None, "name": "👍"}, "count": 1}],
        "sticker_items": [{"id": "5", "name": "wave", "format_type": 4}],
        "message_snapshots": [{"message": {"content": f"<a:fwd:{big + 1}>", "sticker_items": [{"id": "6", "name": "old", "format_type": 1}]}}],
    }
    emojis, stickers = expressions.in_metadata(json.loads(messages.metadata_of(raw)))
    assert sorted(emojis) == [
        Emoji(2, "button", False), Emoji(3, "poll", True), Emoji(big, "in_embed", False), Emoji(big + 1, "fwd", True),
    ]
    assert sorted(stickers) == [Sticker(5, "wave", 4), Sticker(6, "old", 1)]
    # Too long for an id: someone typed it.
    assert expressions.in_text(f"<:x:{2**63}> <:y:99>") == []


def test_images_are_stored_and_missing_ones_not_asked_for_again(monkeypatch):
    real = asyncio.sleep
    monkeypatch.setattr(asyncio, "sleep", lambda _: real(0))
    waiting = {("custom_emojis", 1): Emoji(1, "a", True), ("custom_emojis", 2): Emoji(2, "b", False),
               ("stickers", 3): Sticker(3, "c", 3), ("stickers", 4): Sticker(4, "d", 4), ("stickers", 5): Sticker(5, "e", 2)}
    stored, asked = {}, []

    class Failed(discord.HTTPException):
        def __init__(self, status):
            self.status = status

    class Db:
        async def expressions_to_store(self, limit):
            return tuple([tuple(i) for (t, _), i in waiting.items() if t == table] for table in ("custom_emojis", "stickers"))

        async def save_expression_image(self, table, item_id, image):
            stored[table, item_id] = image
            del waiting[table, item_id]

    async def get_from_cdn(url):
        asked.append(url)
        if "/2." in url:
            raise Failed(404)
        if "/5." in url:
            raise Failed(503)
        return b"image"

    async def run():
        bot = NS(db=Db(), http=NS(get_from_cdn=get_from_cdn), expressions=Expressions(None))
        task = asyncio.create_task(expressions.run_images(bot))
        for _ in range(50):
            await real(0)
        bot.expressions.images_due.set()
        for _ in range(50):
            await real(0)
        task.cancel()

    asyncio.run(run())
    assert stored == {("custom_emojis", 1): b"image", ("custom_emojis", 2): None, ("stickers", 3): b"image", ("stickers", 4): b"image"}
    cdn = "https://cdn.discordapp.com"
    assert asked[:4] == [
        f"{cdn}/emojis/1.webp?animated=true", f"{cdn}/emojis/2.webp?animated=true&quality=lossless",
        f"{cdn}/stickers/3.json", "https://media.discordapp.net/stickers/4.gif",
    ]
    assert set(asked[4:]) == {f"{cdn}/stickers/5.png"} and len(asked) >= 6  # only the outage is tried again


def test_details_are_read_once_per_import(monkeypatch):
    real = asyncio.sleep
    monkeypatch.setattr(profiles.asyncio, "sleep", lambda _: real(0))
    started = datetime(2024, 5, 2)
    fetched, asked = {31: started + timedelta(minutes=1), 32: started - timedelta(days=1)}, []

    class Db(FakeDb):
        async def profile_fetched(self, user_id):
            return fetched.get(user_id)

        async def mark_profile_fetched(self, user_id):
            fetched[user_id] = datetime(2024, 5, 3)

    async def get_user(user_id):
        asked.append(user_id)
        return {"id": str(user_id), "username": f"u{user_id}", "banner": "b"}

    async def get_member(guild_id, user_id):
        return {"nick": f"n{user_id}"}

    db = Db()
    bot = NS(db=db, profiles=Profiles(db), http=NS(get_user=get_user, get_member=get_member))
    for _ in range(2):  # again after a restart
        asyncio.run(profiles.fetch_details(bot, NS(id=GUILD), [30, 31, 32], started))
    assert asked == [30, 32]
    assert bot.profiles.user(30)["banner"] == "b" and bot.profiles.get(GUILD, 30)["nick"] == "n30"


def test_a_bot_repeating_a_person_does_not_hide_the_person(bot):
    from markovbot.mirror import content_hash
    from markovbot.semantic.dedup import find_duplicates

    async def run():
        text = "the very same sentence here"
        await messages.store(bot, [row(1, HELPER, BOT, text), row(2, content=text), row(3, content=text)])

    asyncio.run(run())
    digest = content_hash("the very same sentence here")
    vectors = np.ones((3, 384), dtype=np.float32)
    found = find_duplicates(bot.mirror, bot.mirror.snapshot(), np.arange(3), vectors, [digest] * 3, 0.97, "cpu")
    assert found == [None, None, 2]


def test_a_message_the_bot_receives_is_kept_like_one_a_client_sends():
    """Pycord's objects and Discord's JSON must not disagree."""
    import discord
    from discord.state import ConnectionState

    state = ConnectionState(
        dispatch=lambda *_: None, handlers={}, hooks={}, http=None, loop=None, intents=discord.Intents.default(),
    )
    guild = discord.Guild(data={"id": "10", "name": "g", "roles": [{
        "id": "10", "name": "@everyone", "permissions": "0", "position": 0, "color": 0, "hoist": False, "colors": {"primary_color": 0},
        "managed": False, "mentionable": False}]}, state=state)
    place = discord.TextChannel(state=state, guild=guild, data={"id": "20", "type": 0, "name": "genel", "position": 0})
    raw = {
        "id": "1558771601657303901", "type": 19, "channel_id": "20", "guild_id": "10", "content": "bak <@&1558771601657303777>",
        "timestamp": "2024-05-01T10:00:00+00:00", "edited_timestamp": None, "flags": 0, "pinned": True, "tts": False,
        "mention_everyone": False, "mention_roles": ["1558771601657303777"],
        "author": {"id": "30", "username": "ayse", "discriminator": "0", "global_name": "Ayşe", "avatar": "a1",
                   "public_flags": 64},
        "member": {"nick": "Ayşe H.", "avatar": "s1", "roles": [], "joined_at": "2024-01-01T00:00:00+00:00",
                   "deaf": False, "mute": False, "flags": 0},
        "mentions": [{"id": "5", "username": "can", "discriminator": "0", "avatar": None}],
        "message_reference": {"message_id": "7", "channel_id": "20", "guild_id": "10"},
        "attachments": [{"id": "8", "filename": "a.png", "size": 5, "content_type": "image/png", "width": 2, "height": 3,
                         "url": "https://cdn.discordapp.com/attachments/1/8/a.png?ex=1",
                         "proxy_url": "https://media.discordapp.net/attachments/1/8/a.png?ex=1"}],
        "embeds": [{"type": "rich", "title": "t", "description": "d"}],
        "sticker_items": [{"id": "9", "name": "s", "format_type": 1}],
        "components": [{"type": 1, "components": [{"type": 2, "style": 5, "label": "Open", "url": "https://example.com"}]}],
        "reactions": [{"count": 2, "me": False, "me_burst": False, "burst_colors": [], "emoji": {"id": None, "name": "👍"},
                       "count_details": {"normal": 2, "burst": 0}}],
        "poll": {"question": {"text": "Film mi dizi mi?"}, "answers": [
                     {"answer_id": 1, "poll_media": {"text": "Film", "emoji": {"id": None, "name": "🎬"}}},
                     {"answer_id": 2, "poll_media": {"text": "Dizi", "emoji": {"id": "3", "name": "dizi", "animated": True}}}],
                 "expiry": "2024-05-02T10:00:00+00:00", "allow_multiselect": False, "layout_type": 1,
                 "results": {"is_finalized": True, "answer_counts": [{"id": 2, "count": 4, "me_voted": False}]}},
    }
    message = discord.Message(state=state, channel=place, data=raw)
    stored = messages.row_of(message)
    mine, theirs = json.loads(stored.metadata), json.loads(messages.metadata_of(raw))
    assert (stored.type, stored.kind, stored.content) == (19, PERSON, "bak <@&1558771601657303777>")
    assert mine.keys() == theirs.keys()
    for key in ("mentions", "mention_roles", "pinned", "stickers", "poll"):
        assert mine[key] == theirs[key], key
    for key in ("attachments", "reference", "embeds"):
        sent = theirs[key][0] if isinstance(theirs[key], list) else theirs[key]
        kept = mine[key][0] if isinstance(mine[key], list) else mine[key]
        assert kept.items() >= sent.items(), key

    (user, member), (users, members) = profiles.from_object(message.author), profiles.from_message(GUILD, raw)
    assert {key: users[0][key] for key in user} == user
    assert {key: members[0][key] for key in member} == member
