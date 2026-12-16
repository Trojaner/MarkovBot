"""Live ingestion and the "said before" detector.

New messages and reactions are buffered and written in small batches
(Postgres, then the mirror for messages), with what came along about the
people in them. Edits re-tokenize and re-embed, deletes soft-delete. After
downtime, channels are gap-filled from the newest message the mirror had
before live messages started arriving.

The detector replies when someone repeats something that was said in the
guild before. To stay rare and meaningful it needs: an informative
message (summed IDF of its words above a guild-adaptive percentile, which
filters "ok", "lol", "bu ne amk" without a hand-made list), earlier
messages that are both semantically close and share most of the same
words, and no recent trigger for that user or guild."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import discord
import numpy as np

from . import _native, embeds, i18n, importer, messages, reactions
from .i18n import Strings
from .mirror import PERSON, STATE_EMBEDDED
from .profiles import from_message
from .reactions import ReactionEvent, emoji_fields
from .semantic import backfill as semantic_backfill
from .semantic.embedder import get_embedder
from .util import snippet

if TYPE_CHECKING:
    from .bot import MarkovBot

FLUSH_INTERVAL = 5.0
FLUSH_ROWS = 100
RECYCLE = "♻️"

IDF_TTL = 3600.0
IDF_SAMPLE = 4000
CANDIDATES = 300
MIN_WORDS = 3
SAMPLES_SHOWN = 3
SELF_REPEAT_WINDOW_US = 3600 * 1_000_000
SNIPPET = 110

T = Strings({
    "said_before_once": ("{icon} Said before once", "{icon} Daha önce bir kez söylendi"),
    "said_before_times": (
        "{icon} Said before {count} times",
        "{icon} Daha önce {count} kez söylendi",
    ),
    "jump": ("Jump", "Mesaja git"),
})


@dataclass
class IdfTable:
    ids: np.ndarray  # sorted canonical word ids
    df: np.ndarray
    total: int
    threshold: float
    expires: float


class LiveCog(discord.Cog):
    def __init__(self, bot: "MarkovBot") -> None:
        self.bot = bot
        self.mode = bot.config.live_ingest
        self._buffer: dict[int, messages.MessageRow] = {}
        self._reactions: list[ReactionEvent] = []
        self._flush_lock = asyncio.Lock()
        self._flusher: asyncio.Task | None = None
        self._gap_task: asyncio.Task | None = None
        self._idf: dict[int, IdfTable] = {}
        self._idf_locks: dict[int, asyncio.Lock] = {}
        self._user_cooldown: dict[tuple[int, int], float] = {}
        self._guild_cooldown: dict[int, float] = {}
        self._detecting: set[int] = set()

    # ------------------------------------------------------------ scope

    def _ingests(self, message: discord.Message) -> bool:
        if self.mode == "off" or message.guild is None:
            return False
        if message.flags.value & messages.EPHEMERAL:
            return False
        return self._covers(message.guild.id, message.channel.id)

    def _covers(self, guild_id: int, channel_id: int) -> bool:
        return self.mode == "all" or (guild_id, channel_id) in self.bot.mirror.channels

    # ------------------------------------------------------- ingestion

    @discord.Cog.listener()
    async def on_message(self, message: discord.Message) -> None:
        if not self._ingests(message):
            return
        row = messages.row_of(message)
        self._buffer[message.id] = row
        self._schedule(len(self._buffer))
        people = [*message.mentions]
        if message.webhook_id is None:
            people.append(message.author)
        await self.bot.profiles.save_objects(people)
        if self.bot.config.said_before and row.kind == PERSON:
            asyncio.create_task(self._said_before(message))

    def _schedule(self, waiting: int = 0) -> None:
        if self._flusher is None or self._flusher.done():
            self._flusher = asyncio.create_task(self._flush_later())
        if waiting >= FLUSH_ROWS:
            asyncio.create_task(self.flush())

    async def _flush_later(self) -> None:
        await asyncio.sleep(FLUSH_INTERVAL)
        await self.flush()

    async def flush(self) -> None:
        async with self._flush_lock:
            await self._flush_reactions()
            if not self._buffer:
                return
            await self.bot.mirror.loaded.wait()
            rows = list(self._buffer.values())
            try:
                await messages.store(self.bot, rows)
            except Exception as exc:
                print(f"Live ingest: write failed ({exc!r}); retrying later")
                if self._flusher is None or self._flusher.done():
                    self._flusher = asyncio.create_task(self._flush_later())
                return
            for row in rows:
                # An edit may have replaced it meanwhile.
                if self._buffer.get(row[0]) is row:
                    del self._buffer[row[0]]
            if self._buffer:
                self._flusher = asyncio.create_task(self._flush_later())
        if self.bot.config.semantic_auto_embed and self.bot.semantic.ready:
            semantic_backfill.kick(self.bot)

    async def _flush_reactions(self) -> None:
        events = list(self._reactions)
        if not events:
            return
        try:
            await reactions.store(self.bot, events)
        except Exception as exc:
            print(f"Live ingest: reactions not written ({exc!r}); retrying later")
            asyncio.get_running_loop().call_later(FLUSH_INTERVAL, self._schedule)
            return
        del self._reactions[: len(events)]

    def _reacted(self, payload, *, user_id: int | None = None, emoji=None, removed: bool) -> None:
        if self.mode == "off" or payload.guild_id is None:
            return
        if (
            self.mode != "all"
            and (payload.guild_id, payload.channel_id) not in self.bot.mirror.channels
        ):
            return
        self._reactions.append(
            ReactionEvent(
                payload.message_id,
                payload.guild_id,
                payload.channel_id,
                user_id,
                removed=removed,
                **(emoji_fields(emoji) if emoji is not None else {}),
            )
        )
        self._schedule(len(self._reactions))

    @discord.Cog.listener()
    async def on_raw_reaction_add(self, payload: discord.RawReactionActionEvent) -> None:
        if payload.member is not None:
            if payload.member.bot:
                return
            if self.mode != "off" and self._covers(payload.guild_id, payload.channel_id):
                await self.bot.profiles.save_objects([payload.member])
        self._reacted(payload, user_id=payload.user_id, emoji=payload.emoji, removed=False)

    @discord.Cog.listener()
    async def on_raw_reaction_remove(self, payload: discord.RawReactionActionEvent) -> None:
        self._reacted(payload, user_id=payload.user_id, emoji=payload.emoji, removed=True)

    @discord.Cog.listener()
    async def on_raw_reaction_clear(self, payload: discord.RawReactionClearEvent) -> None:
        self._reacted(payload, removed=True)

    @discord.Cog.listener()
    async def on_raw_reaction_clear_emoji(
        self, payload: discord.RawReactionClearEmojiEvent
    ) -> None:
        self._reacted(payload, emoji=payload.emoji, removed=True)

    @discord.Cog.listener()
    async def on_raw_message_edit(self, payload: discord.RawMessageUpdateEvent) -> None:
        data = payload.data or {}
        content = data.get("content")
        if content is None or payload.guild_id is None or self.mode == "off":
            return
        buffered = self._buffer.get(payload.message_id)
        if data.get("author") and data.get("timestamp"):
            # The whole message as it is now. Discord sends this for edits,
            # and also when it adds a link's embed or a bot's final answer.
            stored = buffered is not None or (
                self.bot.mirror.loaded.is_set() and self.bot.mirror.indices_of([payload.message_id])[0] >= 0
            )
            if not stored or data.get("flags", 0) & messages.EPHEMERAL:
                return
            self._buffer[payload.message_id] = messages.MessageRow(
                payload.message_id, payload.guild_id, int(data["author"]["id"]), payload.channel_id, content,
                discord.utils.snowflake_time(payload.message_id).replace(tzinfo=None),
                data.get("type", 0), messages.kind_of(data), messages.metadata_of(data),
            )
            self._schedule(len(self._buffer))
            await self.bot.profiles.try_save(*from_message(payload.guild_id, data))
            return
        if buffered is not None:
            self._buffer[payload.message_id] = buffered._replace(content=content)
            return
        if not self.bot.mirror.loaded.is_set():
            return
        idx = int(self.bot.mirror.indices_of([payload.message_id])[0])
        if idx < 0 or self.bot.mirror.contents([idx])[0] == content:
            return
        try:
            await self.bot.db.update_content(payload.message_id, content)
            await self.bot.mirror.update_content(payload.message_id, content)
            await self.bot.expressions.from_text(content)
        except Exception as exc:
            print(f"Live ingest: edit of {payload.message_id} failed: {exc!r}")
            return
        if self.bot.config.semantic_auto_embed and self.bot.semantic.ready:
            semantic_backfill.kick(self.bot)

    async def _deleted(self, message_ids: list[int]) -> None:
        if not self.bot.mirror.loaded.is_set():
            for message_id in message_ids:
                self._buffer.pop(message_id, None)
            return
        if any(message_id in self._buffer for message_id in message_ids):
            await self.flush()  # stored first, then marked
        known = [
            mid
            for mid, idx in zip(message_ids, self.bot.mirror.indices_of(message_ids))
            if idx >= 0
        ]
        if not known:
            return
        try:
            await self.bot.db.mark_deleted(known)
            await self.bot.mirror.mark_deleted(known)
        except Exception as exc:
            print(f"Live ingest: delete of {len(known)} messages failed: {exc!r}")

    @discord.Cog.listener()
    async def on_raw_message_delete(self, payload: discord.RawMessageDeleteEvent) -> None:
        if payload.guild_id is not None:
            await self._deleted([payload.message_id])

    @discord.Cog.listener()
    async def on_raw_bulk_message_delete(
        self, payload: discord.RawBulkMessageDeleteEvent
    ) -> None:
        if payload.guild_id is not None:
            await self._deleted(list(payload.message_ids))

    # --------------------------------------------------------- gap fill

    def start_gap_fill(self) -> None:
        """Import what was missed while offline. The starting points are
        taken now, before live messages (newer) reach the mirror."""
        if self.mode == "off":
            return
        snap = self.bot.mirror.snapshot()
        targets = []
        for guild_id, channel_id in sorted(self.bot.mirror.channels):
            channel = self.bot.get_channel(channel_id)
            if not isinstance(channel, discord.TextChannel):
                continue
            mask = snap.channel_id == channel_id
            if not mask.any():
                continue
            targets.append((channel, int(snap.message_id[mask].max())))
        if self._gap_task is None or self._gap_task.done():
            self._gap_task = asyncio.create_task(self._gap_fill(targets))

    async def _gap_fill(self, targets) -> None:
        for channel, after_id in targets:
            if channel.id in self.bot.active_imports:
                continue
            try:
                await importer.run_import(
                    self.bot, channel, after_id=after_id, quiet=True
                )
            except Exception as exc:
                print(f"Gap fill for #{channel.name} failed: {exc!r}")

    # ---------------------------------------------------- said before

    async def _idf_table(self, guild_id: int) -> IdfTable:
        lock = self._idf_locks.setdefault(guild_id, asyncio.Lock())
        async with lock:
            table = self._idf.get(guild_id)
            if table is not None and table.expires > time.monotonic():
                return table
            mirror = self.bot.mirror
            snap = mirror.snapshot()

            def build() -> IdfTable:
                rows = np.flatnonzero(
                    (snap.guild_id == guild_id) & snap.usable & snap.visible()
                )
                ids, df = mirror.corpus.word_frequencies(rows.astype(np.uint32).tolist())
                order = np.argsort(ids)
                ids = np.asarray(ids, dtype=np.int64)[order]
                df = np.asarray(df, dtype=np.float64)[order]
                total = max(len(rows), 1)
                sample = rows
                if len(rows) > IDF_SAMPLE:
                    sample = np.random.default_rng().choice(rows, IDF_SAMPLE, replace=False)
                infos = [
                    _information(words, ids, df, total)
                    for words in mirror.corpus.row_canonical_ids(
                        sample.astype(np.uint32).tolist()
                    )
                ]
                threshold = float(
                    np.percentile(infos, self.bot.config.said_before_info_percentile)
                ) if infos else 0.0
                return IdfTable(ids, df, total, threshold, time.monotonic() + IDF_TTL)

            table = await asyncio.to_thread(build)
            self._idf[guild_id] = table
            return table

    async def _said_before(self, message: discord.Message) -> None:
        config = self.bot.config
        guild_id, user_id = message.guild.id, message.author.id
        now = time.monotonic()
        if now < self._guild_cooldown.get(guild_id, 0.0):
            return
        if now < self._user_cooldown.get((guild_id, user_id), 0.0):
            return
        if guild_id in self._detecting or not self.bot.semantic.ready:
            return
        text = _native.usable(message.content)
        if text is None or text.startswith(">") or "\n>" in text:
            return
        words = self.bot.mirror.corpus.canonical_ids(text)
        if len(words) < MIN_WORDS:
            return

        self._detecting.add(guild_id)
        try:
            table = await self._idf_table(guild_id)
            if _information(words, table.ids, table.df, table.total) <= table.threshold:
                return
            embedder = get_embedder(config)
            if not await embedder.available():
                return
            vector = (await embedder.encode_passages([text]))[0]
            matches = await asyncio.to_thread(
                self._find_repeats, message, vector, words
            )
        finally:
            self._detecting.discard(guild_id)
        if not matches:
            return

        # Re-check: another message may have triggered meanwhile.
        now = time.monotonic()
        if now < self._guild_cooldown.get(guild_id, 0.0):
            return
        self._guild_cooldown[guild_id] = now + config.said_before_guild_cooldown
        self._user_cooldown[(guild_id, user_id)] = now + config.said_before_user_cooldown
        await self._announce(message, matches)

    def _find_repeats(self, message: discord.Message, vector, words: list[int]):
        """Earlier messages in the guild that say the same thing: close
        in embedding space and sharing most of the words."""
        config = self.bot.config
        mirror = self.bot.mirror
        snap = mirror.snapshot()
        candidates = np.flatnonzero(
            (snap.guild_id == message.guild.id)
            & (snap.state == STATE_EMBEDDED)
            & snap.visible()
            & (snap.message_id < message.id)
        )
        if len(candidates) == 0:
            return []
        from .semantic.store import _scan

        top, sims = _scan(snap, candidates, np.asarray(vector, dtype=np.float32), top=CANDIDATES)
        keep = sims >= config.said_before_similarity
        top, sims = top[keep], sims[keep]
        if len(top) == 0:
            return []
        reference = message.reference.message_id if message.reference else None
        created = int(message.created_at.timestamp() * 1_000_000)
        own = set(words)
        result = []
        for idx, sim, other in zip(
            top, sims, mirror.corpus.row_canonical_ids(top.astype(np.uint32).tolist())
        ):
            if int(snap.message_id[idx]) == reference:
                continue
            union = own | set(other)
            if not union or len(own & set(other)) / len(union) < config.said_before_overlap:
                continue
            if (
                int(snap.user_id[idx]) == message.author.id
                and created - int(snap.time[idx]) < SELF_REPEAT_WINDOW_US
            ):
                continue  # re-sending one's own message is not a repeat
            result.append((int(idx), float(sim)))
        return result

    async def _announce(self, message: discord.Message, matches) -> None:
        lang = i18n.language(self.bot, message.guild)
        mirror = self.bot.mirror
        snap = mirror.snapshot()
        count = len(matches)
        shown = []
        seen_texts = set()
        best = sorted(matches, key=lambda item: -item[1])
        contents = mirror.contents([idx for idx, _ in best[: SAMPLES_SHOWN * 4]])
        for (idx, _), content in zip(best, contents):
            flat = " ".join(content.split())
            if flat.lower() in seen_texts:
                continue
            seen_texts.add(flat.lower())
            shown.append((idx, flat))
            if len(shown) == SAMPLES_SHOWN:
                break
        lines = []
        for idx, flat in shown:
            excerpt = snippet(flat, SNIPPET)
            unix = int(snap.time[idx] // 1_000_000)
            url = (
                f"https://discord.com/channels/{message.guild.id}"
                f"/{int(snap.channel_id[idx])}/{int(snap.message_id[idx])}"
            )
            lines.append(
                f"<@{int(snap.user_id[idx])}> <t:{unix}:R>: {excerpt}"
                f" · [{T(lang, 'jump')}]({url})"
            )
        if count == 1:
            title = T(lang, "said_before_once", icon=RECYCLE)
        else:
            shown_count = i18n.num(lang, count) + ("+" if count >= CANDIDATES else "")
            title = T(lang, "said_before_times", icon=RECYCLE, count=shown_count)
        embed = embeds.info(title, lang=lang)
        embed.description = "\n".join(lines)
        print(
            f"Said before: {message.author.name} in #{message.channel.name}"
            f" repeated {count} earlier message(s)"
        )
        try:
            await message.add_reaction(RECYCLE)
        except discord.HTTPException as exc:
            print(f"Could not react to repeat: {exc}")
        try:
            await message.reply(
                embed=embed,
                mention_author=False,
                allowed_mentions=discord.AllowedMentions.none(),
                silent=True,
            )
        except discord.HTTPException as exc:
            print(f"Could not reply to repeat: {exc}")


def _information(words, ids: np.ndarray, df: np.ndarray, total: int) -> float:
    """Summed IDF of distinct words; unseen words count as rarest."""
    if not len(words):
        return 0.0
    words = np.asarray(words, dtype=np.int64)
    pos = np.minimum(np.searchsorted(ids, words), max(len(ids) - 1, 0))
    known = (ids[pos] == words) if len(ids) else np.zeros(len(words), dtype=bool)
    counts = np.where(known, df[pos] if len(ids) else 1.0, 1.0)
    return float(np.log(total / counts).sum())
