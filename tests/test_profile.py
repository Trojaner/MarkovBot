from datetime import datetime

import numpy as np

from markovbot.insights import card
from markovbot.insights.emojis import EmojiUse
from markovbot.insights.profile import (
    CAPS,
    EMOJI,
    LAUGH,
    MEDIA,
    QUESTION,
    SPICE,
    Era,
    Partner,
    Profile,
    TopicShare,
    Trait,
    _doc_counts,
    _eras,
    _gram_counts,
    _log_odds,
    _markers,
    _rank_pct,
)


def test_markers():
    texts = ["hahaha", "sjsjsjs", "QWRTPSDFG", "", "ne oldu?", "amk ya", "güzel :)", "<:pepe:1> ok", "normal mesaj"]
    bits = _markers(texts)
    assert bits[0] & LAUGH and bits[1] & LAUGH and bits[2] & LAUGH and bits[2] & CAPS
    assert bits[3] == MEDIA
    assert bits[4] == QUESTION
    assert bits[5] & SPICE
    assert bits[6] & EMOJI and bits[7] & EMOJI
    assert bits[8] == 0


def test_doc_and_gram_counts_stay_inside_messages():
    # message 0: 1 2 1 2, message 1: 2 1
    tok = np.array([1, 2, 1, 2, 2, 1])
    msg = np.array([0, 0, 0, 0, 1, 1])
    ids, counts = _doc_counts(tok, msg, 10)
    assert dict(zip(ids.tolist(), counts.tolist())) == {1: 2, 2: 2}
    keys, counts = _gram_counts(tok, msg, 10, 2)
    # "1 2" once per message 0, "2 1" in both; "2 2" across the boundary never.
    assert dict(zip(keys.tolist(), counts.tolist())) == {12: 1, 21: 2}


def test_log_odds_prefers_overused_words():
    ids = np.array([1, 2])
    z = _log_odds(ids, np.array([50, 5]), 100, np.array([1, 2]), np.array([60, 500]), 1000, True)
    assert z[0] > 3 > z[1]


def test_eras_find_a_level_shift():
    months = [datetime(2020 + i // 12, i % 12 + 1, 1) for i in range(24)]
    monthly = np.array([20] * 12 + [400] * 12)
    eras = _eras(months, monthly)
    assert len(eras) == 2
    assert eras[1].start == datetime(2021, 1, 1)
    assert abs(eras[1].per_month - 400) < 1


def test_rank_pct():
    assert _rank_pct(np.array([1.0, 2.0, 3.0, 4.0]), 3.0) == 62.5


def test_card_renders():
    months = [datetime(2024, m, 1) for m in range(1, 13)]
    profile = Profile(
        user_id=1, guild_id=2, tz="UTC", count=1234, rank=3, members=40, server_share=0.05,
        first=datetime(2024, 1, 3), last=datetime(2024, 12, 20), active_days=200, span_days=352,
        streak=12, words_per_message=5.2, heat=np.arange(168).reshape(7, 24), hours=np.arange(24),
        circular_hour=20.5, rhythm_strength=0.4, chronotype="Evening", weekend_lift=1.2,
        months=months, monthly=np.arange(12) * 10, eras=[Era(months[0], datetime(2025, 1, 1), 55.0)],
        momentum=0.3, sessions=90, session_median_msgs=4, session_median_minutes=6,
        longest_session=(datetime(2024, 5, 1), 80, 120.0), burstiness=0.6, run_length=1.8,
        starter_rate=0.05, closer_rate=0.04, reply_latency_s=40.0,
        partners=[Partner(5, 300, 1.4), Partner(6, 100, 0.8)], channels=[(7, 1000), (8, 234)],
        channel_focus=0.4, traits=[Trait("questions", 0.1, 80.0)],
        archetype=("evening", "questions"), archetype_detail=[("questions", 20)],
        words=[("kral", 9.0, 40), ("abi", 5.0, 30)], phrases=[("bu arada", 7.0, 20)],
        lately=[("goy", 5)], catchphrases=[("ney", 12)], languages=[("tr", 0.9), ("en", 0.1)],
        richness=900.0, topics=[TopicShare("oyun · maç", 0.3, 0.4, "")], twin=(5, 0.3),
        distinctiveness=40.0, semantic_range=60.0, quote="Bu bir deneme mesajıdır 🎉 gerçekten", embedded=500,
        emojis=[EmojiUse("42", "pepe", True, 980, 224), EmojiUse("43", "gone", True, 0, 60), EmojiUse("x", "😂", False, 31, 0)],
    )
    for lang in ("en", "tr"):
        png = card.render(
            profile, display_name="Tester 🎮", guild_name="Guild", names={5: "Ayşe"}, channel_names={7: "genel"}, lang=lang,
            emoji_images={"42": b"not an image"},
        )
        assert png.startswith(b"\x89PNG")


def test_archetype_titles():
    assert card.archetype_title("en", ("night", "laugh")) == "The Night-Owl Laugh Track"
    assert card.archetype_title("tr", ("night", "laugh")) == "Gece Kuşu Kahkaha Makinesi"
    assert card.upper("tr", "signature kelimeler i ı") == "SİGNATURE KELİMELER İ I"


def test_i18n_formatting():
    from datetime import date

    from markovbot import i18n

    assert i18n.num("tr", 53948) == "53.948"
    assert i18n.num("en", 3.85, 1) == "3.9"
    assert i18n.pct("tr", 0.153, 1) == "%15,3"
    assert i18n.pct("en", 0.153, 1) == "15.3%"
    assert i18n.fmt_date("tr", date(2026, 12, 1)) == "01 Ara 2026"
    assert i18n.fmt_date("en", date(2026, 12, 1), "month_long") == "December 2026"
    assert i18n.ordinal("tr", 12) == "12." and i18n.ordinal("en", 12) == "12th"
    assert i18n.duration("tr", 15) == "15 sn"
