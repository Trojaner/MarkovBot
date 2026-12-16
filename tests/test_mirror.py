"""Mirror storage, local semantic reads and duplicate detection, without
a database (only the write-through paths are exercised)."""

import asyncio
from datetime import datetime, timedelta

import numpy as np
import pytest

from markovbot.config import Config
from markovbot.mirror import Mirror, content_hash
from markovbot.semantic.dedup import find_duplicates
from markovbot.semantic.store import SemanticStore
from markovbot.util import usable

GUILD = 10
OTHER_GUILD = 20
BASE = datetime(2024, 1, 1)


def make_config(tmp_path, ignored=()) -> Config:
    return Config(
        token="x",
        connection_string="postgresql://unused",
        bot_owner_id=None,
        tokenizer_languages=(),
        tokenizer_pattern=None,
        proxy_url=None,
        proxy_auth=None,
        proxy_raw=None,
        semantic_ignored_user_ids=frozenset(str(i) for i in ignored),
        mirror_dir=str(tmp_path),
    )


def unit(rng, n):
    vectors = rng.standard_normal((n, 384)).astype(np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


@pytest.fixture
def loaded(tmp_path):
    """A mirror with 300 messages over two guilds and 6 users, all embedded."""
    rng = np.random.default_rng(0)
    config = make_config(tmp_path, ignored=(105,))
    mirror = Mirror(config, db=None)
    store = SemanticStore(None, config, mirror)
    store.available = True

    async def setup():
        await mirror.start()
        rows = []
        for i in range(300):
            guild = GUILD if i < 240 else OTHER_GUILD
            rows.append(
                (
                    1000 + i,
                    guild,
                    100 + i % 6,
                    50 + i % 3,
                    f"message number {i} says hello world" if i % 7 else "ok",
                    BASE + timedelta(hours=i),
                )
            )
        await mirror.add_messages(rows)
        mirror.embeddings_ready.set()
        mirror.messages_ready.set()
        snap = mirror.snapshot()
        texts = [usable(c) for c in mirror.contents(np.arange(snap.size))]
        idx = np.array([i for i, t in enumerate(texts) if t], dtype=np.int64)
        skipped = np.array([i for i, t in enumerate(texts) if not t], dtype=np.int64)
        vectors = unit(rng, len(idx))
        hashes = [content_hash(texts[i]) for i in idx]
        await mirror.apply_embedded(idx, vectors, hashes, [None] * len(idx), skipped)
        return idx, vectors, skipped

    idx, vectors, skipped = asyncio.run(setup())
    yield mirror, store, idx, vectors.astype(np.float16).astype(np.float32), skipped
    mirror.close()


def test_write_through_and_reload(loaded, tmp_path):
    mirror, _, idx, vectors, skipped = loaded
    assert mirror.size == 300
    assert asyncio.run(mirror.add_messages([(1000, GUILD, 1, 1, mirror.contents([0])[0], BASE)])) == 0
    snap = mirror.snapshot()
    assert (snap.state[idx] == 1).all() and (snap.state[skipped] == 2).all()
    assert list(mirror.indices_of([1005, 999, 1299])) == [5, -1, 299]

    again = Mirror(make_config(tmp_path), db=None)
    asyncio.run(again.start())
    other = again.snapshot()
    for name in ("message_id", "guild_id", "user_id", "channel_id", "time", "state", "duplicate", "usable"):
        assert np.array_equal(getattr(other, name), getattr(snap, name)), name
    assert np.array_equal(other.embeddings[idx], snap.embeddings[idx])
    assert again.contents([3, 1]) == mirror.contents([3, 1])
    again.close()


def test_search_is_exact(loaded):
    mirror, store, idx, vectors, _ = loaded
    snap = mirror.snapshot()
    query = vectors[17] + 0.05 * unit(np.random.default_rng(1), 1)[0]
    rows = asyncio.run(store.search(GUILD, query, limit=5))
    candidates = [
        k for k, i in enumerate(idx)
        if snap.guild_id[i] == GUILD and snap.user_id[i] != 105
    ]
    q = query.astype(np.float16).astype(np.float32)
    sims = vectors[candidates] @ q / np.linalg.norm(q) / np.linalg.norm(vectors[candidates], axis=1)
    best = np.argsort(-sims)[:5]
    assert [r[0] for r in rows] == [int(snap.message_id[idx[candidates[b]]]) for b in best]
    assert np.allclose([r[5] for r in rows], sims[best], atol=1e-5)
    assert rows[0][0] == int(snap.message_id[idx[17]])

    user_rows = asyncio.run(store.search(GUILD, query, user_id=101, limit=50))
    assert user_rows and all(r[2] == 101 for r in user_rows)
    channel_rows = asyncio.run(store.search(GUILD, query, channel_id=51, limit=50))
    assert channel_rows and all(r[1] == 51 for r in channel_rows)
    assert all(r[2] != 105 for r in asyncio.run(store.search(GUILD, query, limit=300)))


def test_counts_and_samples(loaded):
    mirror, store, idx, _, skipped = loaded
    embedded, skipped_count, duplicates = asyncio.run(store.counts())
    assert (embedded, skipped_count, duplicates) == (len(idx), len(skipped), 0)
    total, user_embedded, user_dups = asyncio.run(store.user_counts(GUILD, 101))
    assert total == 40 and user_dups == 0 and 0 < user_embedded <= 40

    contents, matrix = asyncio.run(store.sample_embeddings(GUILD, limit=50))
    assert len(contents) == 50 and matrix.shape == (50, 384)
    since = BASE + timedelta(hours=200)
    contents, matrix = asyncio.run(store.sample_embeddings(GUILD, since=since, limit=1000))
    assert 0 < len(contents) <= 40
    _, matrix = asyncio.run(store.sample_embeddings(GUILD, limit=10, with_content=False))
    assert matrix.shape == (10, 384)


def test_centroids_match_numpy(loaded):
    mirror, store, idx, vectors, _ = loaded
    snap = mirror.snapshot()
    result = asyncio.run(store.centroids(GUILD))
    for user, centroid, count in zip(result.user_ids, result.matrix, result.counts):
        rows = [k for k, i in enumerate(idx) if snap.guild_id[i] == GUILD and snap.user_id[i] == user]
        assert count == len(rows) >= 30
        assert np.allclose(centroid, vectors[rows].mean(axis=0), atol=1e-5)
    matches = asyncio.run(store.top_style_matches(GUILD, result.matrix[0], limit=3))
    assert matches[0][0] == int(result.user_ids[0])
    assert all(m[0] != 105 for m in matches)
    assert asyncio.run(store.style_percentile(GUILD, 101)) is not None


def test_dedup(loaded):
    mirror, _, idx, vectors, _ = loaded
    snap = mirror.snapshot()

    async def add():
        rows = [
            (5000, GUILD, 101, 50, "message number 1 says hello world", BASE),
            (5001, GUILD, 101, 50, "brand new words entirely here", BASE),
            (5002, GUILD, 102, 50, "near copy of an old message text", BASE),
            (5003, GUILD, 102, 50, "near copy inside this batch only", BASE),
            (5004, OTHER_GUILD, 102, 50, "message number 1 says hello world", BASE),
            (900, GUILD, 102, 50, "older than everything else here", BASE),
        ]
        await mirror.add_messages(rows)

    asyncio.run(add())
    snap = mirror.snapshot()
    new = np.array(mirror.indices_of([900, 5000, 5001, 5002, 5003, 5004]))
    texts = [usable(c) for c in mirror.contents(new)]
    hashes = [content_hash(t) for t in texts]
    rng = np.random.default_rng(5)
    batch = unit(rng, len(new))
    target_old = idx[np.flatnonzero(snap.guild_id[idx] == GUILD)[3]]
    batch[3] = snap.embeddings[target_old].astype(np.float32)  # 5002 ~ old
    batch[4] = batch[2]  # 5003 ~ 5001 (same batch, earlier)
    batch[0] = snap.embeddings[target_old].astype(np.float32)  # 900 is older
    result = find_duplicates(mirror, snap, new, batch, hashes, 0.97, "cpu")
    assert result[0] is None  # older than its near-twin: never a duplicate
    assert result[1] == 1001  # exact text of message 1001
    assert result[2] is None
    assert result[3] == int(snap.message_id[target_old])
    assert result[4] == 5001
    assert result[5] is None  # same text, other guild


def test_edit_and_soft_delete(loaded, tmp_path):
    mirror, store, idx, _, _ = loaded
    snap = mirror.snapshot()
    target = int(snap.message_id[idx[0]])
    before = asyncio.run(store.counts())

    assert asyncio.run(mirror.update_content(target, "an entirely new edited text here"))
    snap = mirror.snapshot()
    row = int(mirror.indices_of([target])[0])
    assert snap.state[row] == 0 and snap.usable[row]
    assert mirror.contents([row]) == ["an entirely new edited text here"]
    chain = mirror.corpus.build_chain([row])
    assert chain.successors(["entirely", "new"]) == [("edited", 1)]
    assert not asyncio.run(mirror.update_content(424242, "unknown message"))

    assert asyncio.run(mirror.mark_deleted([target, 424242])) == 1
    snap = mirror.snapshot()
    assert snap.deleted[row]
    assert asyncio.run(store.counts())[0] == before[0] - 1  # neither embedded nor counted
    rows = asyncio.run(store.search(GUILD, np.ones(384, dtype=np.float32), limit=300))
    assert target not in [r[0] for r in rows]

    again = Mirror(make_config(tmp_path), db=None)
    asyncio.run(again.start())
    reloaded = again.snapshot()
    assert reloaded.deleted[row] and again.contents([row]) == ["an entirely new edited text here"]
    assert again.corpus.build_chain([row]).successors(["entirely", "new"]) == [("edited", 1)]
    again.close()


def test_style_models_build_in_background(loaded):
    mirror, store, *_ = loaded

    async def run():
        models, building = await store.style_models(GUILD)
        assert models is None and building  # first call only schedules
        await store._style_tasks[GUILD]
        models, building = await store.style_models(GUILD)
        assert not building
        # 105 is ignored; the other five users have >= 30 messages here.
        assert sorted(models.attribution.user_ids.tolist()) == [100, 101, 102, 103, 104]
        assert sorted(models.alts.user_ids.tolist()) == [100, 101, 102, 103, 104]
        ranked = models.attribution.rank("message number 3 says hello world")
        assert len(ranked) == 3 and abs(sum(p for _, p, _ in ranked)) <= 1.0
        # Fresh models are not rebuilt; growth past the threshold is.
        assert await store.style_models(GUILD) == (models, False)
        models.rows = int(models.rows / 1.2)
        assert (await store.style_models(GUILD))[1]
        await store._style_tasks[GUILD]
        assert store._style[GUILD] is not models

    asyncio.run(run())


def test_style_build_failure_backs_off(loaded, monkeypatch):
    mirror, store, *_ = loaded

    def broken(snap, guild_id):
        raise RuntimeError("boom")

    monkeypatch.setattr(store, "_build_style", broken)

    async def run():
        await store.style_models(GUILD)
        await store._style_tasks[GUILD]
        # No retry right away after a failure.
        assert await store.style_models(GUILD) == (None, False)

    asyncio.run(run())
