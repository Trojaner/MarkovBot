"""Duplicate detection for newly embedded messages, run locally against
the mirror instead of probing an HNSW index in Postgres.

A message is a duplicate of an earlier message (lower message_id) in
the same guild when it has the same content hash (earliest such message
wins, resolved to the root of its duplicate chain), or otherwise when an
earlier non-duplicate message's embedding is at least
``duplicate_similarity`` cosine-similar (the most similar one wins).
The near-duplicate search is exact: a chunked matrix product over the
guild's embeddings on the embedding model's device."""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

import numpy as np

from ..mirror import STATE_EMBEDDED

if TYPE_CHECKING:
    from ..mirror import Mirror, Snapshot

# Upper bound on one similarity tile (candidates x batch), in floats.
TILE_ELEMENTS = 1 << 25
# Upper bound on candidate rows per tile (1 << 18 rows of float32 x 384
# is 384 MiB).
MAX_CHUNK_ROWS = 1 << 18


def _near_targets(
    snap: "Snapshot",
    candidates: np.ndarray,
    batch: np.ndarray,
    batch_ids: np.ndarray,
    device,
) -> tuple[np.ndarray, np.ndarray]:
    """Best earlier candidate per batch row: (similarity, candidate idx),
    -inf / -1 where no candidate has a lower message_id."""
    import torch

    n = len(batch)
    if len(candidates) == 0:
        return np.full(n, -np.inf, dtype=np.float32), np.full(n, -1, dtype=np.int64)

    # Pad to fixed shapes (queries to a power of two, every candidate
    # chunk to the full tile) so the MPS backend reuses a handful of
    # compiled graphs instead of building one per batch size. Padded
    # queries get the lowest id and padded candidates the highest, so
    # the id mask hides every pair that involves padding.
    padded_n = 1 << max(n - 1, 0).bit_length()
    chunk_rows = min(
        max(1024, TILE_ELEMENTS // padded_n),
        MAX_CHUNK_ROWS,
        max(1024, 1 << (len(candidates) - 1).bit_length()),
    )
    dim = batch.shape[1]
    lowest, highest = np.iinfo(np.int64).min, np.iinfo(np.int64).max

    query_np = np.zeros((padded_n, dim), dtype=np.float32)
    query_np[:n] = batch
    ids_np = np.full(padded_n, lowest, dtype=np.int64)
    ids_np[:n] = batch_ids
    queries = torch.from_numpy(query_np).to(device)
    queries = queries / queries.norm(dim=1, keepdim=True).clamp_min(1e-12)
    row_ids = torch.from_numpy(ids_np).to(device)
    best_sim = torch.full((padded_n,), -float("inf"), device=device)
    best_idx = torch.full((padded_n,), -1, dtype=torch.int64, device=device)

    cand_ids_all = snap.message_id[candidates]
    for start in range(0, len(candidates), chunk_rows):
        chunk = candidates[start : start + chunk_rows]
        k = len(chunk)
        vector_np = np.zeros((chunk_rows, dim), dtype=np.float32)
        vector_np[:k] = snap.embeddings[chunk]
        cand_np = np.full(chunk_rows, highest, dtype=np.int64)
        cand_np[:k] = cand_ids_all[start : start + k]
        chunk_np = np.full(chunk_rows, -1, dtype=np.int64)
        chunk_np[:k] = chunk
        vectors = torch.from_numpy(vector_np).to(device)
        vectors = vectors / vectors.norm(dim=1, keepdim=True).clamp_min(1e-12)
        sims = vectors @ queries.T  # (chunk_rows, padded_n)
        cand_ids = torch.from_numpy(cand_np).to(device)
        sims = sims.masked_fill(cand_ids[:, None] >= row_ids[None, :], -float("inf"))
        values, positions = sims.max(dim=0)
        better = values > best_sim
        best_sim = torch.where(better, values, best_sim)
        chunk_idx = torch.from_numpy(chunk_np).to(device)
        best_idx = torch.where(better, chunk_idx[positions], best_idx)
    return best_sim[:n].cpu().numpy(), best_idx[:n].cpu().numpy()


def find_duplicates(
    mirror: "Mirror",
    snap: "Snapshot",
    indices: np.ndarray,
    vectors: np.ndarray,
    hashes: Sequence[str],
    threshold: float,
    device,
) -> list[int | None]:
    """duplicate_of (a message_id) or None for each embedded batch row.
    ``indices`` must be sorted by message_id; the rows themselves are not
    yet marked embedded in ``snap``."""
    result: list[int | None] = [None] * len(indices)
    guilds, kinds = snap.guild_id[indices], snap.kind[indices]
    # Only messages of one kind repeat each other: a person saying what a
    # bot said before would otherwise drop out of the person's messages.
    for guild_id, kind in sorted(set(zip(guilds.tolist(), kinds.tolist()))):
        rows = np.flatnonzero((guilds == guild_id) & (kinds == kind))
        idx = indices[rows]
        ids = snap.message_id[idx]

        # Exact content: earliest earlier copy, resolved to its root.
        earlier = mirror.hash_targets(
            guild_id, [(hashes[r], int(m)) for r, m in zip(rows, ids)], kind
        )
        first_in_batch: dict[str, tuple[int, int | None]] = {}
        for r, mid in zip(rows, ids):
            mid = int(mid)
            digest = hashes[r]
            target = earlier.get(mid)
            in_batch = first_in_batch.get(digest)
            if in_batch is not None and (target is None or in_batch[0] < target[0]):
                target = in_batch
            if target is not None:
                root = target[1] if target[1] is not None else target[0]
                result[r] = root
            if digest not in first_in_batch:
                first_in_batch[digest] = (mid, result[r])

        # Near-identical meaning: exact nearest earlier non-duplicate.
        pending = [i for i, r in enumerate(rows) if result[r] is None]
        if not pending:
            continue
        candidates = np.flatnonzero(
            (snap.guild_id == guild_id)
            & (snap.kind == kind)
            & (snap.state == STATE_EMBEDDED)
            & ~snap.duplicate
            & ~snap.deleted
        )
        batch = np.ascontiguousarray(vectors[rows], dtype=np.float32)
        best_sim, best_idx = _near_targets(snap, candidates, batch, ids, device)

        # Earlier rows of this batch are candidates too, in order, once
        # they are known not to be duplicates themselves.
        normed = batch / np.maximum(np.linalg.norm(batch, axis=1, keepdims=True), 1e-12)
        is_dup = np.array([result[r] is not None for r in rows])
        for i in range(len(rows)):
            r = rows[i]
            if result[r] is not None:
                continue
            sim, target = float(best_sim[i]), (
                int(snap.message_id[best_idx[i]]) if best_idx[i] >= 0 else None
            )
            if i:
                earlier_rows = np.flatnonzero(~is_dup[:i])
                if len(earlier_rows):
                    within = normed[earlier_rows] @ normed[i]
                    best = int(np.argmax(within))
                    if within[best] > sim:
                        sim, target = float(within[best]), int(ids[earlier_rows[best]])
            if target is not None and sim >= threshold:
                result[r] = target
                is_dup[i] = True
    return result
