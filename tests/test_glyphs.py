import io
from datetime import datetime

import numpy as np
from PIL import Image

from markovbot.insights import glyphs, leaderboard, poster
from markovbot.insights.card import Canvas, clean
from markovbot.insights.periods import parse_period
from markovbot.mirror import Snapshot, to_micros


def test_names_in_other_scripts_and_symbols_keep_their_characters():
    for name in ("𝓔𝓷𝓮𝓼", "ᴇɴᴇꜱ ♡", "꧁ŞΔŁ꧂", "ミ★田中★彡", "김민수", "Влад", "Ζεύς"):
        assert clean(name) == name
        assert clean(name, "serif") == name


def test_invisible_characters_are_dropped():
    assert clean("‮ada​\x00") == "ada"
    assert clean("​‮") == ""


def test_emoji_sequences_become_single_images():
    family = "👨‍👩‍👧"
    assert glyphs.runs(f"a {family}", "sans") == (("Inter.ttf", "a "), ("", "1f468-200d-1f469-200d-1f467.png"))
    flag = glyphs.runs("🇹🇷", "sans")
    assert len(flag) == 1 and flag[0][0] == ""
    # Characters the face has stay text unless VS16 asks for emoji.
    assert glyphs.runs("↔", "sans")[0][0] == "Inter.ttf"
    assert glyphs.runs("↔️", "sans")[0][0] == ""
    # clean() keeps emoji, so drawing it again finds the same images.
    assert glyphs.runs(clean(f"x {family}"), "sans")[-1] == ("", "1f468-200d-1f469-200d-1f467.png")


def test_right_to_left_words_are_drawn_in_reading_order():
    [(face, text)] = glyphs.runs("אב גד", "sans")
    assert face == "NotoSansHebrew-Regular.ttf"
    assert text == "דג בא"
    assert clean("אב גד") == "אב גד"


def test_fallback_text_is_drawn():
    canvas = Canvas(60, width=200)
    assert canvas.text((10, 10), "ミ★", "sans", 20) > 0
    assert canvas.measure("ミ★") == canvas.text((10, 30), "ミ★")
    assert canvas.image.getbbox() is not None


def test_name_line_shows_the_handle_and_stands_in_for_unreadable_names():
    canvas = Canvas(60, width=600)
    plain = canvas.measure("Ada", "sans", 20, weight=600)
    assert poster.name_line(canvas, "Ada", "ada", 0, 30, 500, 20) == plain
    assert poster.name_line(canvas, "Ada", "ada_99", 0, 30, 500, 20) > plain
    assert poster.readable("​", "ada_99") == "@ada_99"
    assert poster.readable("Ada", "ada_99") == "Ada"


def snapshot(users, times) -> Snapshot:
    n = len(users)
    return Snapshot(
        n, np.arange(n), np.ones(n, np.int64), np.asarray(users, np.int64), np.full(n, 5, np.int64),
        np.asarray(times, np.int64), np.zeros(n), np.zeros(n, bool), np.ones(n, bool), np.zeros(n, bool), np.zeros(n, np.int8), None,
    )


def test_leaderboard_ranks_people_and_counts_their_running_totals():
    day = lambda d: to_micros(datetime(2026, 3, d, 12))  # noqa: E731
    users = [1, 2, 2, 3, 2, 3, 1, 9]
    times = [day(1), day(2), day(3), day(4), day(5), day(6), day(7), day(8)]
    snap = snapshot(users, times)
    snap.channel_id[-1] = 6
    span = parse_period(None, "UTC", default="all")
    board = leaderboard.compute(snap, 1, 5, span, "UTC", now=datetime(2026, 12, 1))
    assert board.total == 7 and board.people == 3
    assert board.leaders == [(2, 3), (1, 2), (3, 2)]
    assert [line[-1] for line in board.lines] == [3, 2, 2]
    assert all(np.all(np.diff(line) >= 0) for line in board.lines)
    assert leaderboard.compute(snap, 1, 7, span, "UTC") is None


def test_leaderboard_card_renders():
    from markovbot.insights.commands import leaderboard_card

    users = np.arange(400) % 12
    times = to_micros(datetime(2025, 1, 1)) + np.arange(400, dtype=np.int64) * 86_400_000_000
    span = parse_period(None, "UTC", default="all")
    board = leaderboard.compute(snapshot(users, times), 1, None, span, "UTC")
    found = {u: poster.Person(f"𝓾𝓼𝓮𝓻 {u} ✨", None, f"user{u}") for u, _ in board.leaders}
    png = poster.render(leaderboard_card(board, found, "Guild", "general", span, "en", "UTC"))
    assert Image.open(io.BytesIO(png)).width == poster.WIDTH * 2
