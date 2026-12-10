import asyncio
import io
from types import SimpleNamespace

from PIL import Image

from markovbot import api_context
from markovbot.api_commands import Capture, CaptureContext
from markovbot.insights import poster


def run(coro):
    return asyncio.new_event_loop().run_until_complete(coro)


def every_block() -> poster.Poster:
    ada, bo = poster.Person("Ada"), poster.Person("Bo")
    chart = io.BytesIO()
    Image.new("RGB", (1000, 460), "#2B2D31").save(chart, format="PNG")
    return poster.Poster(
        "wrapped", "Wrapped  ·  Guild", "Ada", subtitle="2026", person=ada,
        blocks=[
            poster.Figures([("1,204", "messages"), ("#3", "of 20 people")]),
            poster.Facts("", [("Peak hour", "22:00")]),
            poster.Chart(chart.getvalue()),
            poster.Columns([
                [poster.Ranking("Top", [poster.Row("Ada", "87%", 0.87, "12 messages", ada, quote="“hi”")])],
                [poster.Words("Words", ["valorant", "bro"])],
            ]),
            poster.Pairs("", [poster.Pair(ada, bo, "96%", 0.96, "1 / 2 messages")]),
            poster.Quotes("First message", [poster.Quote("hello there", bo, "#general", "91%")]),
            poster.Note("A note."),
        ],
    )


def test_render_draws_every_block_at_card_width():
    image = Image.open(io.BytesIO(poster.render(every_block())))
    assert image.format == "PNG"
    assert image.width == poster.WIDTH * 2
    assert image.height > 1000


def test_quote_titles_and_empty_posters_render():
    for card in (
        poster.Poster("whosaidit", "Who said it", "bro i told you", title_style="quote"),
        poster.Poster("topics", "Topics", "", blocks=[poster.Quotes("", [poster.Quote("🙂")])]),
    ):
        assert Image.open(io.BytesIO(poster.render(card))).width == poster.WIDTH * 2


def test_plain_reads_messages_as_they_show_on_screen():
    guild = SimpleNamespace(
        get_member=lambda user_id: SimpleNamespace(display_name="Ada") if user_id == 111111111111111111 else None,
        get_channel=lambda channel_id: SimpleNamespace(name="general"),
    )
    text = "**hey** <@111111111111111111> <@222222222222222222> in <#333333333333333333> <:wave:444444444444444444>\n`ok` <t:0:R>"
    assert poster.plain(text, guild) == "hey @Ada @user in #general :wave: ok 01 Jan 1970"


CONTEXT = {
    "guild": {"id": "10", "name": "Guild"},
    "channels": [{"id": "20", "name": "general"}],
    "members": [{"id": "30", "name": "me", "global_name": "Me"}, {"id": "40", "name": "them", "nick": "Them"}],
}


def test_a_poster_reaches_api_clients_as_one_image_and_no_embed():
    bot = SimpleNamespace(get_guild=lambda guild_id: None, get_channel=lambda channel_id: None)
    guild = api_context.build(bot, CONTEXT)
    capture = Capture()
    ctx = CaptureContext(bot, None, guild, guild.get_channel(20), guild.get_member(30), capture)

    async def go():
        await ctx.defer()
        found = await poster.people(bot, guild, [40, 30], avatars=False)
        assert [p.name for p in found.values()] == ["Them", "Me"]
        card = poster.Poster("soulmate", "Style soulmates", "Me", blocks=[
            poster.Ranking("", [poster.Row(found[40].name, "90%", 0.9, person=found[40])]),
        ])
        await poster.send(ctx, card, "send")

    run(go())
    [message] = capture.to_json()["messages"]
    assert message["embeds"] == [] and message["content"] is None
    [file] = message["files"]
    assert file["filename"] == "soulmate.png" and file["content_type"] == "image/png"


def test_avatars_fall_back_to_the_global_account_outside_the_server():
    """On a server the bot is not in, pair members the client did not send
    still get their account's global avatar."""

    class Avatar:
        def with_size(self, size):
            return self

        async def read(self):
            return b"png-bytes"

    fetched = []

    async def fetch_user(user_id):
        fetched.append(user_id)
        return SimpleNamespace(display_avatar=Avatar())

    bot = SimpleNamespace(
        get_guild=lambda guild_id: None,
        get_channel=lambda channel_id: None,
        get_user=lambda user_id: None,
        fetch_user=fetch_user,
    )
    guild = api_context.build(bot, CONTEXT)

    assert run(poster._avatar_bytes(bot, guild, 99)) == b"png-bytes"
    assert fetched == [99]

    async def missing(user_id):
        raise RuntimeError("unknown user")

    bot.fetch_user = missing
    assert run(poster._avatar_bytes(bot, guild, 98)) is None
