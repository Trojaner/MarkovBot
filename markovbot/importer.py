"""Channel import worker.

State is persisted in the ``pending_imports`` table, so an interrupted
import resumes automatically (see MarkovBot._resume_pending_imports).
Reading a period of a channel again keeps its position in
``import_rereads`` instead, since the newest stored message says nothing
about how far that got. One that failed keeps its position there too and
goes on when /import is run with ``continue``.

Bots' and Discord's own messages are stored too, marked as such. So are
the people in the messages, and each author's whole profile is read once
per import. Stored messages that Discord no longer has in the stretch an
import read are marked as deleted."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import TYPE_CHECKING

import aiohttp
import discord

from . import embeds, i18n, messages, reactions
from .i18n import Strings
from .markov import generator
from .profiles import fetch_details
from .semantic import backfill as semantic_backfill
from .util import try_message

if TYPE_CHECKING:
    from .bot import MarkovBot
    from .insights.periods import Period

IMPORT_BATCH_SIZE = 200
IMPORT_MAX_RETRIES = 30

IMPORT_PAGE_SIZE = 100
IMPORT_PAGE_INTERVAL = 1.05

T = Strings({
    "already_running": (
        "An import for this channel is already running.",
        "Bu kanal için zaten bir içe aktarma sürüyor.",
    ),
    "continuing": (
        "Continuing to import after message #{id}",
        "İçe aktarma #{id} numaralı mesajın ardından devam ediyor.",
    ),
    "starting": ("Starting initial import.", "İlk içe aktarma başlıyor."),
    "rereading": (
        "Reading {label} again to add missing messages and reactions.",
        "{label} yeniden okunuyor, eksik mesajlar ve tepkiler ekleniyor.",
    ),
    "period_first": (
        "This channel has no imported messages yet. Run /import without a period first.",
        "Bu kanaldan henüz mesaj alınmamış. Önce /import komutunu dönem vermeden çalıştır.",
    ),
    "period_empty": (
        "No imported messages to read again for {label}.",
        "Yeniden okunacak mesaj yok ({label}).",
    ),
    "continuing_period": (
        "Continuing {label} where it stopped ({time}).",
        "{label} kaldığı yerden devam ediyor ({time}).",
    ),
    "nothing_to_continue": (
        "No unfinished period import in this channel. Run /import with a period to start one.",
        "Bu kanalda yarım kalan bir dönem yok. Başlatmak için /import komutunu dönem vererek çalıştır.",
    ),
    "the_period": ("the period", "Dönem"),
    "reread_stopped": (
        "The import stopped. To go on from there, run /import for this channel with `continue` set to True.",
        "İçe aktarma durdu. Kaldığı yerden sürdürmek için /import komutunu bu kanal için `continue` seçeneğini True yaparak çalıştır.",
    ),
    "progress_title": ("Importing...", "İçe aktarılıyor..."),
    "progress": ("Imported messages: {count}", "İçe aktarılan mesaj sayısı: {count}"),
    "paused_title": ("Import paused", "İçe aktarma duraklatıldı"),
    "paused": (
        "Connection unstable after {count} imported messages. The import resumes automatically.",
        "{count} mesaj içe aktarıldıktan sonra bağlantı kararsızlaştı. İçe aktarma kendiliğinden devam edecek.",
    ),
    "reread_progress": ("Messages read: {count}", "Okunan mesaj sayısı: {count}"),
    "reread_done": (
        "Done: Read {count} messages again, {new} of them new",
        "Tamamlandı: {count} mesaj yeniden okundu, {new} tanesi yeni",
    ),
    "done": ("Done: Imported {count} messages", "Tamamlandı: {count} mesaj içe aktarıldı"),
})

TRANSIENT_ERRORS = (
    TimeoutError,
    aiohttp.ClientError,
    OSError,
    discord.DiscordServerError,
)


async def post(ctx: discord.ApplicationContext, what: str, **kwargs) -> discord.Message | None:
    """Send a message to the channel the command ran in. An import outlasts
    the interaction token's 15 minutes, so everything after the first
    answer is a normal message of the bot's own."""
    try:
        return await ctx.channel.send(**kwargs)
    except (discord.HTTPException, aiohttp.ClientError, OSError) as exc:
        print(f"Could not {what}: {exc}")
        return None


async def run_import(
    bot: "MarkovBot",
    channel: discord.TextChannel,
    user_id: int | None = None,
    ctx: discord.ApplicationContext | None = None,
    after_id: int | None = None,
    quiet: bool = False,
    until_id: int | None = None,
    label: str = "",
    continued: bool = False,
) -> None:
    """Import a channel's history. ``ctx`` is present only when started
    interactively; resumed imports report to the logs alone.
    ``after_id`` starts after that message instead of the newest stored
    one (gap fill after downtime, while live ingestion already stores
    newer messages); ``quiet`` logs only when something was imported.
    With ``until_id`` this is a re-read of stored history for what it
    lacks (reactions): from after ``after_id`` up to that message,
    ``label`` naming the period (see import_period); ``continued`` when
    an earlier one got as far as ``after_id``."""
    if channel.id in bot.active_imports:
        if ctx:
            await try_message(
                ctx.followup.send(
                    T(i18n.of(bot, ctx), "already_running"), ephemeral=True
                ),
                "send 'already importing' notice",
            )
        return

    bot.active_imports.add(channel.id)
    try:
        await _run_import(bot, channel, user_id, ctx, after_id, quiet, until_id, label, continued)
    except TRANSIENT_ERRORS:
        raise
    except Exception:
        if until_id is not None:
            try:
                await bot.db.stop_reread(channel.id)
            except Exception as exc:
                print(f"/import: could not mark the re-read as stopped: {exc}")
            if ctx:
                await post(ctx, "send import stopped notice", content=T(i18n.of(bot, ctx), "reread_stopped"))
        elif bot.import_state_ok:
            try:
                await bot.db.remove_pending_import(channel.id)
            except Exception as exc:
                print(f"/import: could not clear pending state: {exc}")
        raise
    finally:
        bot.active_imports.discard(channel.id)


async def import_period(
    bot: "MarkovBot",
    channel: discord.TextChannel,
    period: "Period",
    ctx: discord.ApplicationContext,
) -> None:
    """Read a period of an imported channel again. It ends at the newest
    stored message at the latest: storing newer ones would make the next
    import skip whatever lies in between."""
    lang = i18n.of(bot, ctx)
    newest = await bot.db.latest_message_id(channel.id)
    if newest is None:
        await try_message(ctx.followup.send(T(lang, "period_first"), ephemeral=True), "send import notice")
        return
    first, end = period.message_ids()
    after_id = max((first or 0) - 1, channel.id)
    until_id = newest + 1 if end is None else min(end, newest + 1)
    if after_id + 1 >= until_id:
        notice = T(lang, "period_empty", label=period.label)
        await try_message(ctx.followup.send(notice, ephemeral=True), "send import notice")
        return
    await run_import(bot, channel, ctx=ctx, after_id=after_id, until_id=until_id, label=period.label)


async def continue_period(
    bot: "MarkovBot",
    channel: discord.TextChannel,
    ctx: discord.ApplicationContext,
) -> None:
    """Go on with the channel's unfinished re-read from where it stopped."""
    lang = i18n.of(bot, ctx)
    saved = await bot.db.get_reread(channel.id)
    if saved is None:
        await try_message(ctx.followup.send(T(lang, "nothing_to_continue"), ephemeral=True), "send import notice")
        return
    after_id, until_id, label = saved
    await run_import(bot, channel, ctx=ctx, after_id=after_id, until_id=until_id, label=label, continued=True)


async def _run_import(
    bot: "MarkovBot",
    channel: discord.TextChannel,
    user_id: int | None,
    ctx: discord.ApplicationContext | None,
    after_id: int | None = None,
    quiet: bool = False,
    until_id: int | None = None,
    label: str = "",
    continued: bool = False,
) -> None:
    reread = until_id is not None
    if reread:
        await bot.db.save_reread(channel.id, after_id, until_id, label)
    if after_id is not None:
        latest_message_id, count = after_id, 0
    else:
        latest_message_id = await bot.db.latest_message_id(channel.id, user_id)
        count = await bot.db.message_count(channel.id, user_id)
    imported = 0

    if bot.import_state_ok and not reread:
        await bot.db.add_pending_import(channel.id, user_id)

    lang = i18n.language(bot, channel.guild)
    notice = embeds.info(lang=lang)
    if continued:
        notice.description = T(
            lang,
            "continuing_period",
            label=label or T(lang, "the_period"),
            time=discord.utils.format_dt(discord.utils.snowflake_time(after_id), "D"),
        )
    elif reread:
        notice.description = T(lang, "rereading", label=label)
    elif latest_message_id is not None:
        notice.description = T(lang, "continuing", id=latest_message_id)
    else:
        latest_message_id = channel.id
        notice.description = T(lang, "starting")

    if not quiet:
        print(
            f"/import: #{channel.name}: starting after message"
            f" {latest_message_id} ({count} already in database)"
        )
    if ctx:
        await try_message(
            ctx.followup.send(embed=notice), "send import notice"
        )

    batch: list[messages.MessageRow] = []
    people: dict[int, object] = {}  # this batch's authors and mentions
    authors: set[int] = set()  # whose profiles this import read
    swept = latest_message_id  # the channel is compared up to here
    present: list[int] = []  # everything Discord returned since
    began: datetime | None = None
    if not quiet and (reread or bot.import_state_ok):
        began = await bot.db.import_started(channel.id, reread)
    reacted: list[reactions.ReactionEvent] = []
    counted: list[reactions.ReactionCount] = []
    progress_message: discord.Message | None = None

    async def flush() -> None:
        nonlocal batch, reacted, counted, count, imported, swept, present, people, progress_message
        if not batch:
            return
        imported += await messages.store(bot, batch)
        # Removals first: they would otherwise split the write in two per emoji.
        await reactions.store(bot, sorted(reacted, key=lambda event: not event.removed), counted)
        reacted, counted = [], []
        await messages.remove_missing(bot, channel.id, swept, batch[-1].message_id, present)
        swept, present = batch[-1].message_id, []
        count += len(batch)
        await bot.profiles.save_objects(people.values())
        people = {}
        if not quiet:
            new = [row.user_id for row in batch if row.user_id not in authors and row.message_id not in webhooks]
            new = list(dict.fromkeys(new))
            authors.update(new)
            await fetch_details(bot, channel.guild, new, began)
        if reread:
            await bot.db.save_reread(channel.id, batch[-1][0], until_id, label)
        batch = []
        print(f"/import: #{channel.name}: imported messages: {count}")
        if ctx:
            progress = embeds.info(T(lang, "progress_title"), lang=lang)
            progress.description = T(lang, "reread_progress" if reread else "progress", count=i18n.num(lang, count))
            if progress_message is None:
                progress_message = await post(ctx, "post import progress", embed=progress)
            else:
                await try_message(progress_message.edit(embed=progress), "update import progress")

    last_seen = latest_message_id
    retries = 0
    event_loop = asyncio.get_running_loop()
    next_fetch_at = 0.0
    # When the last page with messages arrived. An account that may not
    # read the history gets empty pages rather than an error, so those
    # prove nothing.
    page_at: datetime | None = None
    webhooks: set[int] = set()

    while True:
        try:
            fetched = 0
            page_at = None
            async for message in channel.history(
                limit=None,
                after=discord.Object(id=last_seen),
                oldest_first=True,
            ):
                if fetched % IMPORT_PAGE_SIZE == 0:
                    page_at = datetime.now(timezone.utc)
                if reread and message.id >= until_id:
                    break
                row = messages.row_of(message)
                person = row.kind == messages.PERSON
                # Before last_seen moves on, so that a message whose
                # reactions failed to load is read again.
                if person and message.reactions:
                    known = await bot.db.known_reactions(reactions.counts_of(message))
                    found = await reactions.fetch(message, {emoji for _, emoji, _ in known})
                    reacted += found[0]
                    counted += found[1]
                last_seen = message.id

                fetched += 1
                page_position = fetched % IMPORT_PAGE_SIZE
                if page_position == 1:
                    next_fetch_at = event_loop.time() + IMPORT_PAGE_INTERVAL
                elif page_position == 0:
                    delay = next_fetch_at - event_loop.time()
                    if delay > 0:
                        await asyncio.sleep(delay)

                batch.append(row)
                present.append(message.id)
                for who in getattr(message, "mentions", None) or []:
                    people[who.id] = who
                if getattr(message, "webhook_id", None) is None:
                    people[message.author.id] = message.author
                else:
                    webhooks.add(message.id)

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
                    paused = embeds.error(T(lang, "paused_title"), lang=lang)
                    paused.description = T(
                        lang, "paused", count=i18n.num(lang, count)
                    )
                    await post(ctx, "send import paused notice", embed=paused)
                return
            delay = min(2**retries, 60)
            print(
                f"/import: #{channel.name}: fetch failed ({exc!r});"
                f" retrying in {delay}s"
                f" (attempt {retries}/{IMPORT_MAX_RETRIES})"
            )
            await asyncio.sleep(delay)

    await flush()
    if page_at is not None:
        # The last page ended with the newest message, so stored ones
        # after it are gone too, up to when the page was read.
        end = messages.snowflake_at(page_at - messages.DELETION_MARGIN)
        await messages.remove_missing(
            bot, channel.id, swept, end if until_id is None else min(end, until_id - 1), ()
        )
    generator.invalidate_cache()

    # Best-effort: imports must never fail because of semantic issues.
    try:
        if bot.config.semantic_auto_embed:
            semantic_backfill.kick(bot)
    except Exception as exc:
        print(f"/import: could not start embedding backfill: {exc}")

    if reread:
        await bot.db.finish_reread(channel.id)
    elif bot.import_state_ok:
        await bot.db.remove_pending_import(channel.id)

    if not quiet or imported:
        print(
            f"/import: #{channel.name}: done, {imported} new messages"
            + (f", {count} in database" if after_id is None else "")
        )
    if ctx:
        done = embeds.success(lang=lang)
        done.description = T(
            lang,
            "reread_done" if reread else "done",
            count=i18n.num(lang, count),
            new=i18n.num(lang, imported),
        )
        await post(ctx, "send import completion notice", embed=done)
