import asyncio
import io
from types import SimpleNamespace

import discord
import pytest

from markovbot import api_commands, api_context
from markovbot.api_commands import API_CALL, Capture, CaptureContext, GuardedChannel, SendRefused
from markovbot.markov import generator


class Channel:
    def __init__(self, id_=20):
        self.id = id_
        self.name = "general"
        self.guild = SimpleNamespace(id=10, name="Guild")
        self.sent = []

    async def send(self, *args, **kwargs):
        self.sent.append((args, kwargs))

    async def webhooks(self):
        raise AssertionError("must not be reached")


class Guild:
    id = 10
    name = "Guild"

    def __init__(self, channel):
        self.channel = channel
        self.members = {30: SimpleNamespace(id=30, name="me", display_name="Me"),
                        40: SimpleNamespace(id=40, name="them", display_name="Them")}

    def get_member(self, user_id):
        return self.members.get(user_id)

    def get_channel(self, channel_id):
        return self.channel if channel_id == self.channel.id else None

    def get_thread(self, channel_id):
        return None


def run(coro):
    return asyncio.run(coro)


def test_guarded_channel_captures_sends_and_refuses_writes():
    channel = Channel()
    capture = Capture()
    guarded = GuardedChannel(channel, capture)
    assert isinstance(guarded, Channel)
    assert guarded.id == 20 and guarded.name == "general"
    run(guarded.send("hi", embed=discord.Embed(title="t")))
    assert channel.sent == []
    assert capture.to_json()["messages"][0]["content"] == "hi"
    assert capture.to_json()["messages"][0]["embeds"][0]["title"] == "t"
    with pytest.raises(SendRefused):
        guarded.webhooks
    with pytest.raises(SendRefused):
        guarded.create_webhook


def test_capture_context_follows_interaction_semantics():
    channel = Channel()
    capture = Capture()
    ctx = CaptureContext(None, None, Guild(channel), channel, SimpleNamespace(id=30), capture)

    async def flow():
        await ctx.defer(ephemeral=True)
        await ctx.edit(content="working")
        await ctx.edit(embed=discord.Embed(title="done"),
                       file=discord.File(io.BytesIO(b"png"), filename="card.png"))
        notice = await ctx.followup.send("later", ephemeral=True)
        await notice.edit(content="edited")
        await ctx.delete()
        await ctx.edit(content="again")

    run(flow())
    messages = capture.to_json()["messages"]
    assert [m["content"] for m in messages] == ["edited", "again"]
    assert all(m["ephemeral"] for m in messages)


def test_capture_context_keeps_file_payload():
    channel = Channel()
    capture = Capture()
    ctx = CaptureContext(None, None, Guild(channel), channel, SimpleNamespace(id=30), capture)
    run(ctx.edit(file=discord.File(io.BytesIO(b"\x89PNG"), filename="stats.png")))
    file = capture.to_json()["messages"][0]["files"][0]
    assert file["filename"] == "stats.png" and file["content_type"] == "image/png"
    assert file["data"] == "iVBORw=="


def test_http_guard_refuses_writes_only_during_api_calls():
    calls = []

    async def request(route, **kwargs):
        calls.append(route.method)
        return "ok"

    bot = SimpleNamespace(http=SimpleNamespace(request=request))
    api_commands.guard_http(bot)
    post = SimpleNamespace(method="POST", path="/channels/1/messages")
    get = SimpleNamespace(method="GET", path="/channels/1/messages")

    async def inside():
        API_CALL.set(Capture())
        assert await bot.http.request(get) == "ok"
        with pytest.raises(SendRefused):
            await bot.http.request(post)

    async def outside():
        assert await bot.http.request(post) == "ok"

    async def both():
        await asyncio.get_running_loop().create_task(inside())
        await outside()

    run(both())
    assert calls == ["GET", "POST"]


def test_send_impersonation_is_captured_not_sent():
    channel = Channel()
    capture = Capture()
    guarded = GuardedChannel(channel, capture)
    member = SimpleNamespace(id=40, display_name="Them")
    reply = SimpleNamespace(id=99, channel=SimpleNamespace(id=20))
    run(generator.send_impersonation(guarded, "hello there", member=member, reply_to=reply))
    run(generator.send_impersonation(guarded, "we are one", member=None))
    assert capture.impersonations == [
        {"text": "hello there", "user_id": "40", "hive_name": None,
         "user": {"username": "Them", "global_name": None, "avatar": None, "bot": False},
         "reply_to": {"message_id": "99", "channel_id": "20"}},
        {"text": "we are one", "user_id": None, "hive_name": "Guild Hive Mind", "user": None, "reply_to": None},
    ]
    assert channel.sent == []


def test_webhook_lookup_is_refused_during_api_calls():
    async def inside():
        API_CALL.set(Capture())
        with pytest.raises(SendRefused):
            await generator._get_webhook(Channel())

    run(inside())


@discord.slash_command(name="echo", description="Echo")
@discord.option("user", discord.Member, description="Who.")
@discord.option("text", str, description="What.", required=False, default="default text")
async def echo(ctx, user, text):
    await ctx.defer()
    await ctx.channel.send("side")
    await ctx.edit(content=f"{user.display_name}: {text}")


CONTEXT = {
    "guild": {"id": "10", "name": "Guild"},
    "channels": [{"id": "20", "name": "general"}],
    "members": [
        {"id": "30", "name": "me", "global_name": "Me"},
        {"id": "40", "name": "them", "nick": "Them", "avatar_url": "https://cdn.discordapp.com/avatars/40/abc.png?size=128"},
    ],
    "messages": [
        {"id": "500", "channel_id": "20", "author_id": "40", "content": "older"},
        {"id": "600", "channel_id": "20", "author_id": "30", "content": "newest"},
    ],
}


def fake_bot(command):
    # The bot is in no server and sees no channel: everything comes from the context.
    return SimpleNamespace(
        get_guild=lambda guild_id: None,
        get_channel=lambda channel_id: None,
        pending_application_commands=[command],
    )


def test_catalog_lists_options():
    bot = fake_bot(echo)
    [entry] = api_commands.catalog(bot)
    assert entry["name"] == "echo" and entry["display"] == "image"
    assert [(o["name"], o["type"], o["required"]) for o in entry["options"]] == [
        ("user", 6, True), ("text", 3, False)
    ]


def test_run_works_without_the_bot_in_the_server():
    bot = fake_bot(echo)

    async def go():
        job = await api_commands.run(bot, "echo", 20, 30, {"user": "40"}, CONTEXT)
        return job.to_json()

    result = run(go())
    assert result["done"] and result["error"] is None
    assert [m["content"] for m in result["messages"]] == ["side", "Them: default text"]


def test_run_rejects_missing_required_option():
    bot = fake_bot(echo)
    with pytest.raises(api_commands.BadCommand):
        run(api_commands.run(bot, "echo", 20, 30, {}, CONTEXT))


def test_run_rejects_a_channel_outside_the_context():
    bot = fake_bot(echo)
    with pytest.raises(api_commands.BadCommand):
        run(api_commands.run(bot, "echo", 21, 30, {"user": "40"}, CONTEXT))


def test_context_stands_in_for_server_members_channels_and_messages():
    guild = api_context.build(fake_bot(echo), CONTEXT)
    channel = guild.get_channel(20)
    assert isinstance(channel, discord.TextChannel)
    them = guild.get_member(40)
    assert them.display_name == "Them" and them.mention == "<@40>"
    assert them.display_avatar.with_size(256).url == "https://cdn.discordapp.com/avatars/40/abc.png?size=256"
    assert guild.get_member(30).display_avatar.url.startswith("https://cdn.discordapp.com/embed/avatars/")

    async def reads():
        newest = [m async for m in channel.history(limit=1)]
        older = await channel.fetch_message(500)
        with pytest.raises(discord.NotFound):
            await channel.fetch_message(999)
        with pytest.raises(discord.NotFound):
            await guild.fetch_member(77)
        return newest, older

    newest, older = run(reads())
    assert [m.content for m in newest] == ["newest"] and older.author.display_name == "Them"


def test_reply_target_resolves_from_the_context():
    guild = api_context.build(fake_bot(echo), CONTEXT)
    channel = guild.get_channel(20)
    newest = run(generator.resolve_reply_target(channel, None))
    linked = run(generator.resolve_reply_target(channel, "https://discord.com/channels/10/20/500"))
    assert newest.content == "newest" and linked.content == "older"


def test_context_refuses_avatars_off_discords_cdn():
    bad = {**CONTEXT, "members": [{"id": "40", "name": "x", "avatar_url": "http://10.0.0.1/a.png"}]}
    with pytest.raises(api_context.ContextError):
        api_context.build(fake_bot(echo), bad)


@discord.slash_command(name="hello", description="Hello")
async def hello(ctx):
    from markovbot import i18n
    await ctx.edit(content=i18n.of(None, ctx))


def test_run_answers_in_the_requested_language():
    bot = fake_bot(hello)
    bot.languages = {10: "en"}
    job = run(api_commands.run(bot, "hello", 20, 30, {}, CONTEXT, "tr"))
    assert job.to_json()["messages"][0]["content"] == "tr"
    with pytest.raises(api_commands.BadCommand):
        run(api_commands.run(bot, "hello", 20, 30, {}, CONTEXT, "xx"))


@discord.slash_command(name="language", description="Server language")
async def server_language(ctx):
    pass


def test_server_language_is_not_offered_to_api_clients():
    bot = fake_bot(echo)
    bot.pending_application_commands = [echo, server_language]
    assert [c["name"] for c in api_commands.catalog(bot)] == ["echo"]
    with pytest.raises(api_commands.BadCommand):
        run(api_commands.run(bot, "language", 20, 30, {}, CONTEXT))


@discord.slash_command(name="count", description="Count")
@discord.option("n", int, description="How many.", required=False, default=30, min_value=30, max_value=100)
async def count(ctx, n):
    await ctx.defer()
    await ctx.edit(content=str(n))


def test_catalog_and_run_respect_option_ranges():
    bot = fake_bot(count)
    [entry] = api_commands.catalog(bot)
    [option] = entry["options"]
    assert option["min_value"] == 30 and option["max_value"] == 100
    with pytest.raises(api_commands.BadCommand):
        run(api_commands.run(bot, "count", 20, 30, {"n": "5"}, CONTEXT))

    async def go():
        job = await api_commands.run(bot, "count", 20, 30, {"n": "45"}, CONTEXT)
        return job.to_json()

    assert [m["content"] for m in run(go())["messages"]] == ["45"]


class Pager:
    page_count = 3

    async def render_page(self, page):
        if API_CALL.get() is None:
            raise AssertionError("pages must render under the API guard")
        return discord.File(io.BytesIO(f"page {page}".encode()), filename=f"search-{page + 1}.png")


@discord.slash_command(name="paged", description="Paged")
async def paged(ctx):
    await ctx.defer()
    await ctx.edit(file=discord.File(io.BytesIO(b"page 0"), filename="search-1.png"), view=Pager())


def test_paged_answers_render_each_page_on_request():
    import base64

    bot = fake_bot(paged)

    async def go():
        job = await api_commands.run(bot, "paged", 20, 30, {}, CONTEXT)
        [message] = job.to_json()["messages"]
        assert message["pages"] == 3
        second = await api_commands.page(job.id, message["id"], 1)
        with pytest.raises(api_commands.NoPage):
            await api_commands.page(job.id, message["id"], 3)
        with pytest.raises(api_commands.NoPage):
            await api_commands.page("missing", message["id"], 0)
        return second

    second = run(go())
    assert second["pages"] == 3 and second["file"]["filename"] == "search-2.png"
    assert base64.b64decode(second["file"]["data"]) == b"page 1"


def test_answers_without_a_pager_have_one_page():
    bot = fake_bot(count)
    job = run(api_commands.run(bot, "count", 20, 30, {}, CONTEXT))
    assert job.to_json()["messages"][0]["pages"] == 1
