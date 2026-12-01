"""Channel import worker.

State is persisted in the ``pending_imports`` table, so an interrupted
import resumes automatically (see MarkovBot._resume_pending_imports)."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import aiohttp
import discord

from . import embeds
from .markov import generator 
from .semantic import backfill as semantic_backfill
from .util import try_message

if TYPE_CHECKING:
    from .bot import MarkovBot

IMPORT_BATCH_SIZE = 200
IMPORT_MAX_RETRIES = 30

IMPORT_PAGE_SIZE = 100
IMPORT_PAGE_INTERVAL = 1.05

TRANSIENT_ERRORS = (
    TimeoutError,
    aiohttp.ClientError,
    OSError,
    discord.DiscordServerError,
)


async def run_import(
    bot: "MarkovBot",
    channel: discord.TextChannel,
    user_id: int | None = None,
    ctx: discord.ApplicationContext | None = None,
) -> None:
    """Import a channel's history. ``ctx`` is present only when started
    interactively; resumed imports report to the logs alone."""
    if channel.id in bot.active_imports:
        if ctx:
            await try_message(
                ctx.followup.send(
                    "An import for this channel is already running.",
                    ephemeral=True,
                ),
                "send 'already importing' notice",
            )
        return

    bot.active_imports.add(channel.id)
    try:
        await _run_import(bot, channel, user_id, ctx)
    except TRANSIENT_ERRORS:
        raise
    except Exception:
        if bot.import_state_ok:
            try:
                await bot.db.remove_pending_import(channel.id)
            except Exception as exc:
                print(f"/import: could not clear pending state: {exc}")
        raise
    finally:
        bot.active_imports.discard(channel.id)


async def _run_import(
    bot: "MarkovBot",
    channel: discord.TextChannel,
    user_id: int | None,
    ctx: discord.ApplicationContext | None,
) -> None:
    latest_message_id = await bot.db.latest_message_id(channel.id, user_id)
    count = await bot.db.message_count(channel.id, user_id)

    if bot.import_state_ok:
        await bot.db.add_pending_import(channel.id, user_id)

    notice = embeds.info()
    if latest_message_id is not None:
        notice.description = (
            f"Continuing to import after message #{latest_message_id}"
        )
    else:
        latest_message_id = channel.id
        notice.description = "Starting initial import."

    print(
        f"/import: #{channel.name}: starting after message"
        f" {latest_message_id} ({count} already in database)"
    )
    if ctx:
        await try_message(
            ctx.followup.send(embed=notice), "send import notice"
        )

    batch: list[tuple] = []

    async def flush() -> None:
        nonlocal batch, count
        if not batch:
            return
        await bot.db.insert_messages(batch)
        await bot.mirror.loaded.wait()
        await bot.mirror.add_messages(batch)
        count += len(batch)
        batch = []
        print(f"/import: #{channel.name}: imported messages: {count}")
        if ctx:
            progress = embeds.info("Importing...")
            progress.description = f"Imported messages: {count}"
            await try_message(
                ctx.edit(embed=progress), "update import progress"
            )

    last_seen = latest_message_id
    retries = 0
    event_loop = asyncio.get_running_loop()
    next_fetch_at = 0.0

    while True:
        try:
            fetched = 0
            async for message in channel.history(
                limit=None,
                after=discord.Object(id=last_seen),
                oldest_first=True,
            ):
                last_seen = message.id

                fetched += 1
                page_position = fetched % IMPORT_PAGE_SIZE
                if page_position == 1:
                    next_fetch_at = event_loop.time() + IMPORT_PAGE_INTERVAL
                elif page_position == 0:
                    delay = next_fetch_at - event_loop.time()
                    if delay > 0:
                        await asyncio.sleep(delay)

                if message.author.bot or message.author.system:
                    continue

                batch.append(
                    (
                        message.id,
                        message.guild.id,
                        message.author.id,
                        message.channel.id,
                        message.content,
                        message.created_at.replace(tzinfo=None),
                    )
                )

                if len(batch) >= IMPORT_BATCH_SIZE:
                    await flush()
                    retries = 0
            break
        except TRANSIENT_ERRORS as exc:
            await flush()
            retries += 1
            if retries > IMPORT_MAX_RETRIES:
                print(
                    f"/import: #{channel.name}: connection unstable,"
                    f" pausing after {count} imported messages. The import"
                    " resumes automatically once the connection recovers."
                )
                if ctx:
                    paused = embeds.error("Import paused")
                    paused.description = (
                        f"Connection unstable after {count} imported"
                        " messages. The import resumes automatically."
                    )
                    await try_message(
                        ctx.followup.send(embed=paused),
                        "send import paused notice",
                    )
                return
            delay = min(2**retries, 60)
            print(
                f"/import: #{channel.name}: fetch failed ({exc!r});"
                f" retrying in {delay}s"
                f" (attempt {retries}/{IMPORT_MAX_RETRIES})"
            )
            await asyncio.sleep(delay)

    await flush()
    generator.invalidate_cache()

    # Best-effort: imports must never fail because of semantic issues.
    try:
        if bot.config.semantic_auto_embed:
            semantic_backfill.kick(bot)
    except Exception as exc:
        print(f"/import: could not start embedding backfill: {exc}")

    if bot.import_state_ok:
        await bot.db.remove_pending_import(channel.id)

    print(f"/import: #{channel.name}: done, {count} messages in database")
    if ctx:
        done = embeds.success()
        done.description = f"Done: Imported {count} messages"
        await try_message(
            ctx.followup.send(embed=done), "send import completion notice"
        )
