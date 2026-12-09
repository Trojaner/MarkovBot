"""Embedding and dedup inputs are padded to a bounded set of shapes."""

from types import SimpleNamespace

import numpy as np
import pytest

from markovbot.semantic import dedup
from markovbot.semantic.embedder import (
    EMBEDDING_DIMENSIONS,
    Embedder,
    bucket_length,
    bucket_rows,
)


def test_bucket_length():
    assert bucket_length(1, 512) == 16
    assert bucket_length(16, 512) == 16
    assert bucket_length(17, 512) == 32
    assert bucket_length(300, 512) == 512
    assert bucket_length(512, 512) == 512
    assert bucket_length(100, 100) == 100


def test_bucket_rows():
    assert bucket_rows(1, 512) == 1
    assert bucket_rows(3, 512) == 4
    assert bucket_rows(300, 512) == 512
    assert bucket_rows(300, 400) == 400


class FakeModel:
    """Tokens are whitespace words plus two specials; the embedding of a
    text is a one-hot of its word count, so rows can be checked."""

    max_seq_length = 512

    def __init__(self):
        self.shapes = []

    def tokenizer(self, texts, add_special_tokens, truncation, max_length):
        return {"input_ids": [[0] * min(len(t.split()) + 2, max_length) for t in texts]}

    def encode(self, texts, batch_size, processing_kwargs, **_):
        length = processing_kwargs["text"]["max_length"]
        assert processing_kwargs["text"]["padding"] == "max_length"
        assert batch_size == len(texts)
        for t in texts:
            assert len(t.split()) + 2 <= length
        self.shapes.append((len(texts), length))
        out = np.zeros((len(texts), EMBEDDING_DIMENSIONS), dtype=np.float32)
        for i, t in enumerate(texts):
            out[i, len(t.split())] = 1.0
        return out


def test_encode_uses_bucketed_shapes():
    config = SimpleNamespace(
        embedding_model="fake",
        embedding_token_budget=4096,
        embedding_batch_size=512,
    )
    embedder = Embedder(config)
    model = FakeModel()
    rng = np.random.default_rng(1)
    word_counts = np.concatenate([rng.integers(1, 40, 3000), rng.integers(100, 300, 40)])
    texts = [" ".join(["w"] * int(c)) for c in word_counts]
    out = embedder._encode_sync(model, texts)

    assert (out.argmax(axis=1) == word_counts).all()
    for rows, length in model.shapes:
        assert length & (length - 1) == 0 and length >= 16
        assert rows & (rows - 1) == 0
        assert rows * length <= 4096
    # Free-form shapes would give one per batch; buckets stay few.
    assert len(set(model.shapes)) <= 12

    out = embedder._encode_sync(model, ["one two three"])
    assert out.argmax() == 3 and model.shapes[-1] == (1, 16)


@pytest.mark.parametrize("n", [1, 3, 5, 8, 33])
def test_near_targets_matches_brute_force(monkeypatch, n):
    monkeypatch.setattr(dedup, "TILE_ELEMENTS", 1 << 12)
    rng = np.random.default_rng(n)
    total = 2500
    snap = SimpleNamespace(
        embeddings=rng.standard_normal((total, 16)).astype(np.float16),
        message_id=np.arange(total, dtype=np.int64) * 10,
    )
    candidates = np.sort(rng.choice(total, 1700, replace=False))
    batch = rng.standard_normal((n, 16)).astype(np.float32)
    batch_ids = rng.integers(0, total * 10, n).astype(np.int64)
    batch_ids[0] = -5  # older than every candidate

    sims, idx = dedup._near_targets(snap, candidates, batch, batch_ids, "cpu")

    vecs = snap.embeddings[candidates].astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    q = batch / np.linalg.norm(batch, axis=1, keepdims=True)
    full = vecs @ q.T
    full[snap.message_id[candidates][:, None] >= batch_ids[None, :]] = -np.inf
    assert sims.shape == (n,) and idx.shape == (n,)
    assert sims[0] == -np.inf and idx[0] == -1
    for i in range(1, n):
        j = int(full[:, i].argmax())
        assert idx[i] == candidates[j]
        assert sims[i] == pytest.approx(full[j, i], abs=1e-5)
