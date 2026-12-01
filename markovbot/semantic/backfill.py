"""Embedding backfill worker.

Work comes from the local mirror (messages whose embedding state is
unprocessed), so no message content crosses the network. Per batch:
encode (token-budgeted, overlapped with the previous batch's upload),
detect duplicates locally, write to Postgres in one transaction, then
mark the rows in the mirror. Every message gets a message_embeddings row
(embedded or skipped), so an interrupted run resumes where it stopped."""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING

import aiohttp
import asyncpg
import discord
import numpy as np

from .. import _native, embeds
from ..markov import generator
from ..mirror import STATE_UNPROCESSED, content_hash
from ..util import try_message
from .dedup import find_duplicates
from .embedder import get_embedder

if TYPE_CHECKING:
    from ..bot import MarkovBot

BACKFILL_BATCH_SIZE = 4096
BACKFILL_MAX_RETRIES = 8
PROGRESS_EDIT_BATCHES = 5

TRANSIENT_ERRORS = (
    TimeoutError,
    OSError,
    RuntimeError,
    asyncpg.PostgresError,
)


def _log_task_failure(task: asyncio.Task) -> None:
    if task.cancelled() or task.exception() is None:
        return
    print(f"/embed: backfill task failed: {task.exception()!r}")


def kick(bot: "MarkovBot") -> None:
    """Schedule a backfill; if one is running, request another pass so
    rows below the running pass's cursor are not lost."""
    if bot.semantic_backfill_running:
        bot.semantic_backfill_pending = True
        return
    task = asyncio.create_task(run_backfill(bot))
    task.add_done_callback(_log_task_failure)


def has_unprocessed(bot: "MarkovBot") -> bool:
    snap = bot.mirror.snapshot()
    return bool((snap.state == STATE_UNPROCESSED).any())


async def run_backfill(
    bot: "MarkovBot", ctx: "discord.ApplicationContext | None" = None
) -> None:
    if bot.semantic_backfill_running:
        if ctx:
            await try_message(
                ctx.followup.send(
                    "An embedding backfill is already running.",
                    ephemeral=True,
                ),
                "send 'already embedding' notice",
            )
        return
    if not bot.semantic.available:
        print("/embed: semantic schema unavailable, backfill skipped.")
        return
    if not bot.mirror.embeddings_ready.is_set():
        print("/embed: local mirror still seeding, backfill deferred.")
        if ctx:
            await try_message(
                ctx.followup.send(bot.semantic.warming_up_notice(), ephemeral=True),
                "send 'mirror seeding' notice",
            )
        return

    bot.semantic_backfill_running = True
    try:
        while True:
            bot.semantic_backfill_pending = False
            await _run_backfill(bot, ctx)
            if not bot.semantic_backfill_pending:
                break
            # A kick arrived mid-run; rescan from the start for rows
            # the finished pass's cursor had already moved past.
            ctx = None
    finally:
        bot.semantic_backfill_running = False
        get_embedder(bot.config).release_memory()


async def _prepare_batch(bot: "MarkovBot", after_id: int):
    """Select and encode the next unprocessed rows (message_id order)
    after ``after_id``; None when caught up. Returns (last message_id,
    embedded indices, vectors, hashes, skipped indices)."""
    mirror = bot.mirror
    snap = mirror.snapshot()

    def select():
        pending = np.flatnonzero(
            (snap.state == STATE_UNPROCESSED) & (snap.message_id > after_id)
        )
        if len(pending) == 0:
            return None
        if len(pending) > BACKFILL_BATCH_SIZE:
            nearest = np.argpartition(snap.message_id[pending], BACKFILL_BATCH_SIZE - 1)
            pending = pending[nearest[:BACKFILL_BATCH_SIZE]]
        pending = pending[np.argsort(snap.message_id[pending], kind="stable")]
        contents = mirror.contents(pending)
        texts = [_native.usable(content) for content in contents]
        return pending, texts

    selected = await asyncio.to_thread(select)
    if selected is None:
        return None
    pending, texts = selected
    usable_mask = np.array([text is not None for text in texts], dtype=bool)
    embedded_idx = pending[usable_mask]
    usable_texts = [text for text in texts if text is not None]
    if usable_texts:
        vectors = await get_embedder(bot.config).encode_passages(usable_texts)
    else:
        vectors = np.empty((0, 384), dtype=np.float32)
    hashes = [content_hash(text) for text in usable_texts]
    last_id = int(snap.message_id[pending[-1]])
    return last_id, embedded_idx, vectors, hashes, pending[~usable_mask]


async def _commit_batch(bot: "MarkovBot", prepared) -> int:
    """Dedup, write to Postgres, then apply to the mirror; returns the
    number of duplicates."""
    _, embedded_idx, vectors, hashes, skipped_idx = prepared
    mirror = bot.mirror
    snap = mirror.snapshot()
    device = get_embedder(bot.config).device
    # Postgres stores halfvec; dedup and the mirror see the same values.
    vectors16 = np.asarray(vectors, dtype=np.float16)
    duplicate_of = await asyncio.to_thread(
        find_duplicates,
        mirror,
        snap,
        embedded_idx,
        vectors16.astype(np.float32),
        hashes,
        bot.config.duplicate_similarity,
        device,
    )

    def row(i):
        return (
            int(snap.message_id[i]),
            int(snap.guild_id[i]),
            int(snap.user_id[i]),
            int(snap.channel_id[i]),
        )

    embedded_rows = [
        (*row(i), vectors16[k], hashes[k], duplicate_of[k])
        for k, i in enumerate(embedded_idx)
    ]
    skipped_rows = [row(i) for i in skipped_idx]
    await bot.semantic.write_batch(embedded_rows, skipped_rows)
    await mirror.apply_embedded(
        embedded_idx, vectors16, hashes, duplicate_of, skipped_idx
    )
    return sum(target is not None for target in duplicate_of)


async def _run_backfill(
    bot: "MarkovBot", ctx: "discord.ApplicationContext | None"
) -> None:
    store = bot.semantic
    embedder = get_embedder(bot.config)
    if not await embedder.available():
        print(
            "/embed: embedding model unavailable, backfill skipped"
            " (missing dependencies or bad EMBEDDING_MODEL)."
        )
        if ctx:
            failure = embeds.error()
            failure.description = (
                "The embedding model could not be loaded; check the logs."
            )
            await try_message(
                ctx.followup.send(embed=failure), "send embed failure notice"
            )
        return

    base_embedded = base_skipped = base_duplicates = 0
    status_message: discord.Message | None = None
    if ctx:
        base_embedded, base_skipped, base_duplicates = await store.counts()
        notice = embeds.info()
        notice.description = "Starting embedding backfill."
        await try_message(
            ctx.followup.send(embed=notice), "send embed notice"
        )
        # The interaction webhook token expires after 15 minutes, far
        # less than a large backfill takes; progress and completion go
        # through a plain channel message instead.
        if ctx.channel is not None:
            try:
                status_message = await ctx.channel.send(embed=notice)
            except (
                discord.HTTPException,
                aiohttp.ClientError,
                OSError,
            ) as exc:
                print(f"Could not send embed status message: {exc}")

    committed_id = 0
    embedded = skipped = duplicates = 0
    guild_ids: set[int] = set()
    batches = 0
    retries = 0
    started = time.monotonic()

    async def retry_or_stop(exc: BaseException) -> bool:
        nonlocal retries
        retries += 1
        if retries > BACKFILL_MAX_RETRIES:
            print(
                f"/embed: giving up after {retries - 1} retries"
                f" ({exc!r}); {embedded} embedded so far. The next"
                " auto-embed pass resumes where this one stopped."
            )
            return False
        delay = min(2**retries, 60)
        print(
            f"/embed: batch failed ({exc!r}); retrying in {delay}s"
            f" (attempt {retries}/{BACKFILL_MAX_RETRIES})"
        )
        await asyncio.sleep(delay)
        return True

    # Encoding the next batch overlaps with committing the current one;
    # commits stay strictly in message_id order, and duplicate detection
    # runs at commit time, after the previous batch is in the mirror.
    prepare_task = asyncio.create_task(_prepare_batch(bot, committed_id))
    while True:
        try:
            prepared = await prepare_task
        except TRANSIENT_ERRORS as exc:
            if not await retry_or_stop(exc):
                return
            prepare_task = asyncio.create_task(_prepare_batch(bot, committed_id))
            continue
        if prepared is None:
            break
        fetched_id = prepared[0]
        prepare_task = asyncio.create_task(_prepare_batch(bot, fetched_id))

        try:
            duplicates += await _commit_batch(bot, prepared)
        except TRANSIENT_ERRORS as exc:
            prepare_task.cancel()
            if not await retry_or_stop(exc):
                return
            prepare_task = asyncio.create_task(_prepare_batch(bot, committed_id))
            continue

        snap = bot.mirror.snapshot()
        guild_ids.update(int(g) for g in np.unique(snap.guild_id[prepared[1]]))
        guild_ids.update(int(g) for g in np.unique(snap.guild_id[prepared[4]]))
        embedded += len(prepared[1])
        skipped += len(prepared[4])
        committed_id = fetched_id
        batches += 1
        retries = 0

        rate = (embedded + skipped) / max(time.monotonic() - started, 0.001)
        print(
            f"/embed: embedded {embedded}, skipped {skipped},"
            f" duplicates {duplicates} ({rate:.0f} msg/s)"
        )
        if ctx and batches % PROGRESS_EDIT_BATCHES == 0:
            progress = embeds.info("Embedding...")
            progress.description = (
                f"Embedded: {base_embedded + embedded}\n"
                f"Skipped: {base_skipped + skipped}\n"
                f"Duplicates: {base_duplicates + duplicates}"
            )
            if status_message is not None:
                await try_message(
                    status_message.edit(embed=progress),
                    "update embed progress",
                )
            else:
                await try_message(
                    ctx.edit(embed=progress), "update embed progress"
                )

    if guild_ids:
        # refresh_centroids is an idempotent upsert, so retrying the
        # whole guild loop after a transient error is safe.
        for attempt in range(1, BACKFILL_MAX_RETRIES + 1):
            try:
                for guild_id in sorted(guild_ids):
                    refreshed = await store.refresh_centroids(guild_id)
                    print(
                        f"/embed: refreshed {refreshed} style centroids"
                        f" for guild {guild_id}"
                    )
                break
            except TRANSIENT_ERRORS as exc:
                if attempt == BACKFILL_MAX_RETRIES:
                    print(
                        f"/embed: centroid refresh failed after {attempt}"
                        f" attempts ({exc!r}); run /embed again to retry."
                    )
                    break
                delay = min(2**attempt, 60)
                print(
                    f"/embed: centroid refresh failed ({exc!r});"
                    f" retrying in {delay}s"
                    f" (attempt {attempt}/{BACKFILL_MAX_RETRIES})"
                )
                await asyncio.sleep(delay)
        generator.invalidate_cache()

    total = (
        f" ({base_embedded + embedded} embedded in total)" if ctx else ""
    )
    print(
        f"/embed: done, embedded {embedded}, skipped {skipped},"
        f" duplicates {duplicates}{total}"
    )
    if ctx:
        done = embeds.success()
        done.description = (
            f"Done: Embedded {embedded} messages"
            f" ({skipped} skipped, {duplicates} duplicates,"
            f" {base_embedded + embedded} embedded in total)"
        )
        # The interaction webhook is likely expired by now; prefer the
        # channel and fall back to the followup.
        sent = False
        if ctx.channel is not None:
            sent = await try_message(
                ctx.channel.send(embed=done),
                "send embed completion notice",
            )
        if not sent:
            await try_message(
                ctx.followup.send(embed=done),
                "send embed completion notice",
            )
