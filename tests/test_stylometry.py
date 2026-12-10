import numpy as np
from scipy.sparse import csr_matrix

from markovbot.semantic.stylometry import (
    HABIT_KEYS,
    build_alt_index,
    build_attribution,
    centered_cosine,
    habits,
    hubness_corrected,
    similar_messages,
)

# Three writers with distinct habits, on shared topics.
TOPICS = ["the game", "dinner", "the exam", "my cat", "the weather", "that movie",
          "the bus", "work", "the match", "music"]


def _writer_a(topic, i):  # lowercase, no punctuation, "lol"
    return f"lol i think {topic} was kinda mid ngl {i % 7}"


def _writer_b(topic, i):  # formal, capitalized, full stops
    return f"Honestly, I believe {topic} was rather disappointing. Number {i % 5}."


def _writer_c(topic, i):  # shouting, exclamation marks, repeated letters
    return f"OMG {topic.upper()} WAS SOOOO GOOD!!! {i % 3}"


WRITERS = {101: _writer_a, 202: _writer_b, 303: _writer_c}


def _corpus(per_writer=60, writers=WRITERS):
    user_ids, texts = [], []
    for user, write in writers.items():
        for i in range(per_writer):
            user_ids.append(user)
            texts.append(write(TOPICS[i % len(TOPICS)], i))
    return np.array(user_ids, dtype=np.int64), texts


def test_attribution_names_the_writer_and_sums_to_one():
    user_ids, texts = _corpus()
    model = build_attribution(user_ids, texts, min_messages=30, jobs=1)
    assert sorted(model.user_ids.tolist()) == [101, 202, 303]
    probs = model.probabilities(["lol i think the party was kinda mid ngl"])
    assert np.isclose(probs.sum(), 1.0)
    ranked = model.rank("Honestly, I believe the concert was rather disappointing.")
    assert ranked[0][0] == 202 and ranked[0][2] == 60
    assert model.rank("OMG THE PARTY WAS SOOOO GOOD!!!")[0][0] == 303


def test_attribution_binary_and_candidate_limits():
    user_ids, texts = _corpus(writers={101: _writer_a, 202: _writer_b})
    model = build_attribution(user_ids, texts, min_messages=30, jobs=1)
    assert model.rank("lol i think the bus was kinda mid ngl")[0][0] == 101
    assert model.rank("Honestly, I believe work was rather disappointing.")[0][0] == 202
    # Too few messages, or a single eligible user: no model.
    assert build_attribution(user_ids, texts, min_messages=61, jobs=1) is None
    # Only the most active members become candidates.
    extra = np.concatenate([user_ids, np.full(70, 303)])
    model = build_attribution(
        extra, texts + [_writer_c(t, i) for i, t in enumerate(TOPICS * 7)],
        min_messages=30, max_candidates=2, jobs=1,
    )
    assert model.user_ids[0] == 303 and len(model.user_ids) == 2


def test_centered_cosine_sparse_matches_dense():
    rng = np.random.default_rng(0)
    dense = rng.random((6, 20)) * (rng.random((6, 20)) > 0.5)
    centered = dense - dense.mean(axis=0)
    unit = centered / np.linalg.norm(centered, axis=1, keepdims=True)
    expected = unit @ unit.T
    assert np.allclose(centered_cosine(dense), expected)
    assert np.allclose(centered_cosine(csr_matrix(dense)), expected)


def test_hubness_correction_discounts_users_close_to_everyone():
    # User 0 is a hub: 0.6 with everyone. Users 1 and 2 are 0.55 with
    # each other; every other pair is unrelated.
    s = np.eye(8)
    s[0, 1:] = s[1:, 0] = 0.6
    s[1, 2] = s[2, 1] = 0.55
    assert s[0, 1] > s[1, 2]
    corrected = hubness_corrected(s, k=3)
    assert corrected[1, 2] > corrected[0, 1]


def test_habits_shape_and_markers():
    rows = habits(["Hello there.", "lol", "OMG!!! <@123> https://x.y", ""])
    assert rows.shape == (4, 18)
    assert rows[0, 3] == 1 and rows[0, 4] == 1  # capitalized, ends with a stop
    assert rows[1, 9] == 1 and rows[1, 12] == 1  # all lowercase, laughs
    assert rows[2, 8] == 1 and rows[2, 13] == 1 and rows[2, 14] == 1


def test_alt_index_pairs_a_split_account():
    # Writer A posts from two accounts (101 and 102); B, C, D are others.
    def writer_d(topic, i):
        return f"Well... {topic} - hmm; maybe? idk {i % 4}"

    writers = {101: _writer_a, 202: _writer_b, 303: _writer_c, 404: writer_d}
    user_ids, texts = _corpus(per_writer=80, writers=writers)
    user_ids = user_ids.copy()
    user_ids[np.flatnonzero(user_ids == 101)[40:]] = 102
    rng = np.random.default_rng(1)
    centers = {u: rng.normal(size=8) for u in (101, 202, 303, 404)}
    embeddings = np.array([
        centers[101 if u == 102 else u] + rng.normal(scale=0.3, size=8) for u in user_ids
    ], dtype=np.float32)
    index = build_alt_index(user_ids, texts, embeddings, min_messages=30)
    pairs = index.pairs(min_score=-1e9, limit=1)
    assert {pairs[0].user_a, pairs[0].user_b} == {101, 102}
    assert pairs[0].mutual and pairs[0].count_a == 40 and pairs[0].count_b == 40
    # Excluding one of them removes the pair.
    assert all(102 not in (p.user_a, p.user_b)
               for p in index.pairs(min_score=-1e9, limit=10, exclude=[102]))
    # Chunked embedding reads give the same result.
    chunked = build_alt_index(
        user_ids, texts, embeddings, min_messages=30, chunk_rows=7,
        embedding_rows=np.arange(len(user_ids)),
    )
    assert np.allclose(chunked.scores, index.scores)


def test_alt_index_needs_three_profiles():
    user_ids, texts = _corpus(writers={101: _writer_a, 202: _writer_b})
    embeddings = np.ones((len(user_ids), 4), dtype=np.float32)
    assert build_alt_index(user_ids, texts, embeddings, min_messages=30) is None


def _split_writer_index():
    """Writer A posts from 101 (40 messages) and 102 (40 messages); B, C
    and D are other people."""
    def writer_d(topic, i):
        return f"Well... {topic} - hmm; maybe? idk {i % 4}"

    writers = {101: _writer_a, 202: _writer_b, 303: _writer_c, 404: writer_d}
    user_ids, texts = _corpus(per_writer=80, writers=writers)
    user_ids = user_ids.copy()
    user_ids[np.flatnonzero(user_ids == 101)[40:]] = 102
    rng = np.random.default_rng(1)
    centers = {u: rng.normal(size=8) for u in (101, 202, 303, 404)}
    embeddings = np.array([
        centers[101 if u == 102 else u] + rng.normal(scale=0.3, size=8) for u in user_ids
    ], dtype=np.float32)
    return build_alt_index(user_ids, texts, embeddings, min_messages=30), texts, embeddings, user_ids


def test_matches_and_message_threshold():
    index, *_ = _split_writer_index()
    [match] = index.matches(101, min_score=-1e9, limit=1)
    assert match.user_b == 102 and match.mutual and match.count_b == 40
    # Nobody clears an impossible bar; an unprofiled user has no answer.
    assert index.matches(101, min_score=1e9, limit=3) == []
    assert index.matches(999, min_score=0, limit=3) is None
    # The threshold drops accounts with too few messages from both views.
    assert all(102 != m.user_b for m in index.matches(101, min_score=-1e9, limit=3, min_messages=41))
    assert all(102 not in (p.user_a, p.user_b)
               for p in index.pairs(min_score=-1e9, limit=10, min_messages=41))


def test_evidence_explains_the_split_account():
    index, texts, embeddings, user_ids = _split_writer_index()
    breakdown = index.signal_breakdown(101, 102)
    assert set(breakdown) == {"overall", "chars", "words", "topics", "habits"}
    assert all(1 <= rank <= total == 10 for _, rank, total in breakdown.values())
    assert breakdown["overall"][1] == 1  # the most alike pair of all
    habits = index.shared_habits(101, 102, min_z=0.5)
    assert habits and all(h.key in HABIT_KEYS and h.key != "words" for h in habits)
    assert "lowercase" in {h.key for h in habits}
    words = index.shared_words(101, 102)
    assert {"lol", "ngl", "kinda"} & set(words)
    assert all(not w.isdigit() for w in words)

    a = np.flatnonzero(user_ids == 101)
    b = np.flatnonzero(user_ids == 102)
    examples = similar_messages(
        [texts[i] for i in a], embeddings[a], [texts[i] for i in b], embeddings[b],
        index.chars, limit=2,
    )
    assert len(examples) == 2
    (first_a, first_b, similarity), (second_a, second_b, _) = examples
    assert first_a.startswith("lol") and first_b.startswith("lol") and similarity > 0.5
    assert first_a != second_a and first_b != second_b


def test_similar_messages_skips_short_messages():
    index, *_ = _split_writer_index()
    vectors = np.ones((2, 8), dtype=np.float32)
    assert similar_messages(["ok", "lol"], vectors, ["ok", "yes"], vectors, index.chars) == []
