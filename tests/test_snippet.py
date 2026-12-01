from markovbot.util import snippet

EMOJI = "<:pensive_festive:656653668334174228>"


def test_keeps_custom_emoji_and_escapes_text():
    out = snippet(f"hayır {EMOJI} {EMOJI} *bold* under_score", 120)
    assert out == f"hayır {EMOJI} {EMOJI} \\*bold\\* under\\_score"


def test_animated_emoji_mentions_and_timestamps_survive():
    text = "<a:party_parrot:123456789012345678> hi <@123456789012345678> <#123456789012345678> <t:1700000000:R>"
    assert snippet(text, 120) == text


def test_never_cuts_a_token():
    out = snippet("x" * 10 + EMOJI + "tail", 12)
    assert out == "x" * 10 + "…"
    out = snippet("ab " + EMOJI + " cd", 7)
    assert out == "ab " + EMOJI + "…"


def test_plain_truncation():
    assert snippet("a" * 10, 10) == "a" * 10
    assert snippet("a" * 11, 10) == "a" * 9 + "…"
    assert snippet("  multi\n line  ", 20) == "multi line"
