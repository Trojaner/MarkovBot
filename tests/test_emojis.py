"""Which emojis a person uses, over their messages and reactions."""

from markovbot.insights import emojis


def plain(name):
    """Without the invisible emoji presentation selector."""
    return name.replace("\ufe0f", "")


def test_messages_count_every_use_and_tell_custom_from_plain():
    counts = emojis.in_messages([
        "😂😂 çok iyi <:pepe:123456789012345678>",
        "kalp ❤️ ve 👍🏽 ve 1️⃣",
        "<a:pepe_yeni:123456789012345678> 😂",
        "3 → 5 © <@123456789012345678> https://example.com",
    ])
    found = emojis.top(counts, [], limit=10)
    assert {plain(use.name): use.in_messages for use in found} == {
        "😂": 3, "pepe_yeni": 2, "❤": 1, "👍🏽": 1, "1⃣": 1,
    }
    assert found[1].custom and found[1].key == "123456789012345678"


def test_top_adds_reactions_to_the_same_emoji_in_messages():
    written = emojis.in_messages(["❤️ ❤️", "😂 😂 😂", "👀", "🔥"])
    reactions = [("❤", "❤", 5), ("42", "pepe", 4), ("👀", "👀", 1)]
    assert [(plain(u.name), u.in_messages, u.as_reactions, u.total) for u in emojis.top(written, reactions)] == [
        ("❤", 2, 5, 7), ("pepe", 0, 4, 4), ("😂", 3, 0, 3),
    ]
