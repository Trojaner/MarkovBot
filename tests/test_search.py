"""Which messages /search finds and how it ranks them, on a local mirror
without a database."""

import asyncio
from datetime import datetime, timedelta

import numpy as np
import pytest

from markovbot.config import Config
from markovbot.insights.periods import Period
from markovbot.mirror import Mirror, content_hash
from markovbot.semantic.search import run_search
from markovbot.util import usable

GUILD = 10
USER = 100
BASE = datetime(2026, 11, 1)
QUERY_VECTOR = np.eye(384, dtype=np.float32)[0]


def vector(similarity: float) -> np.ndarray:
    """A unit vector with this cosine similarity to QUERY_VECTOR."""
    out = np.zeros(384, dtype=np.float32)
    out[0], out[1] = similarity, np.sqrt(1 - similarity**2)
    return out


@pytest.fixture
def search(tmp_path):
    """search(messages, query): the contents found, in order, and the
    result. ``messages`` are (content, similarity to the query, is a
    repeat), an hour apart; the last two only matter with an embedding."""
    mirror = Mirror(
        Config(
            token="x",
            connection_string="postgresql://unused",
            bot_owner_id=None,
            tokenizer_languages=(),
            tokenizer_pattern=None,
            proxy_url=None,
            proxy_auth=None,
            proxy_raw=None,
            mirror_dir=str(tmp_path),
        ),
        db=None,
    )

    async def load(messages):
        await mirror.start()
        await mirror.add_messages(
            [
                (1000 + i, GUILD, USER, 50, content, BASE + timedelta(hours=i))
                for i, (content, _, _) in enumerate(messages)
            ]
        )
        mirror.embeddings_ready.set()
        mirror.messages_ready.set()
        texts = [usable(content) for content, _, _ in messages]
        long = [i for i, text in enumerate(texts) if text]
        await mirror.apply_embedded(
            np.array(long, dtype=np.int64),
            np.array([vector(messages[i][1]) for i in long], dtype=np.float32).reshape(-1, 384),
            [content_hash(texts[i]) for i in long],
            [1000 if messages[i][2] else None for i in long],
            np.array([i for i, text in enumerate(texts) if not text], dtype=np.int64),
        )

    def run(messages, query, **options):
        asyncio.run(load(messages))
        result = run_search(
            mirror, GUILD, query, QUERY_VECTOR,
            period=Period(None, None, "all"), tz="UTC", **options,
        )
        return mirror.contents(result.rows), result

    yield run
    mirror.close()


def test_short_messages_repeats_and_drawn_out_spellings_are_found(search):
    messages = [
        ("ok bye but hi", 0.5, False),
        ("ok bye but hi!", 0.5, True),
        ("HI", None, False),
        ("hiiii", None, False),
        ("his hat", None, False),
        ("this is something else", 0.5, False),
    ]
    found, result = search(messages, "hi")
    assert sorted(found) == ["HI", "hiiii", "ok bye but hi", "ok bye but hi!"]
    assert result.candidates == 6
    assert result.per_bucket.sum() == 4


def test_relevance_ranks_word_matches_before_meaning(search):
    messages = [
        ("greetings to you all", 0.95, False),
        ("hiii", None, False),
        ("hi hru", None, False),
        ("well hi there friend", 0.6, False),
        ("oh hi everyone here", 0.7, False),
        ("Hi", None, False),
        ("hi", None, False),
    ]
    found, result = search(messages, "hi", min_similarity=0.9)
    assert found == [
        "hi",
        "Hi",
        "oh hi everyone here",
        "well hi there friend",
        "hi hru",
        "hiii",
        "greetings to you all",
    ]
    assert np.isnan(result.sims[[0, 1, 4, 5]]).all()


def test_search_works_when_nothing_is_embedded(search):
    found, result = search([("hi", None, False), ("lol", None, False)], "hi")
    assert found == ["hi"]
    assert result.embedded == 0


def test_every_query_word_is_required(search):
    messages = [("good night", None, False), ("good", None, False), ("nighttt good", None, False)]
    found, _ = search(messages, "good night", sort="oldest")
    assert found == ["good night", "nighttt good"]
