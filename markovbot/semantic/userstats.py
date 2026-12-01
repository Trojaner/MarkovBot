"""Semantic user profile behind /stats: message counts, top topics,
style distinctiveness and topical affinity, with a plain n-gram
fallback when the semantic features are not set up."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import discord

from .. import embeds
from ..markov import generator
from ..util import try_message
from .embedder import get_embedder
from .topics import _cluster

if TYPE_CHECKING:
    from ..bot import MarkovBot

TOPIC_SIMILARITY = 0.78
PROFILE_SAMPLE_LIMIT = 5000
BASELINE_SAMPLE_LIMIT = 10000
MIN_CLUSTER_MESSAGES = 60
TOP_TOPICS = 4
TOP_PHRASES = 5
QUOTE_MAX_CHARS = 150


def _phrase_lines(pairs, message_count: int) -> str:
    lines = []
    for ngram, frequency in pairs:
        if not ngram:
            continue
        share = frequency / message_count * 100
        lines.append(f"{ngram} — {frequency} ({share:.1f}%)")
    return "\n".join(lines)


def _snippet(text: str, length: int) -> str:
    flat = " ".join(text.split())
    if len(flat) > length:
        flat = flat[: length - 1] + "…"
    return discord.utils.escape_markdown(flat)


async def _semantic_ok(bot: "MarkovBot") -> bool:
    if not bot.semantic.ready:
        return False
    return await get_embedder(bot.config).available()


async def generate_stats(
    bot: "MarkovBot",
    ctx: discord.ApplicationContext,
    member: discord.Member,
    topic: str | None = None,
) -> None:
    guild = ctx.guild
    if guild is None:
        await try_message(
            ctx.followup.send("Cannot run command here.", ephemeral=True),
            "send 'cannot run here' notice",
        )
        return

    result = await generator.build_chain(bot, ctx, user_id=member.id)
    if result is None:
        return
    chain, message_count = result

    semantic_ok = await _semantic_ok(bot)
    if topic:
        embed = embeds.info(
            f"{member.display_name} · “{_snippet(topic, 60)}”"
        )
    else:
        embed = embeds.info(member.display_name)
    embed.set_thumbnail(url=member.display_avatar.url)

    if topic:
        await _topic_stats(
            bot, embed, guild, member, chain, message_count, topic,
            semantic_ok,
        )
    else:
        await _profile_stats(
            bot, embed, guild, member, chain, message_count, semantic_ok
        )

    if not semantic_ok:
        embed.set_footer(
            text="Semantic insights unavailable — run /embed to enable."
        )

    await try_message(ctx.edit(embed=embed), "update stats message")


async def _profile_stats(
    bot: "MarkovBot",
    embed: discord.Embed,
    guild: discord.Guild,
    member: discord.Member,
    chain,
    message_count: int,
    semantic_ok: bool,
) -> None:
    store = bot.semantic

    if semantic_ok:
        total, embedded, duplicates = await store.user_counts(
            guild.id, member.id
        )
        lines = [
            f"{total} imported · {message_count} parsable"
            f" · {embedded} embedded"
        ]
        if embedded + duplicates:
            repeated = duplicates / (embedded + duplicates)
            lines.append(
                f"{duplicates} duplicates ({repeated:.1%} repeated)"
            )
        embed.add_field(
            name="Messages", value="\n".join(lines), inline=False
        )

        contents, matrix = await store.sample_embeddings(
            guild.id, user_id=member.id, limit=PROFILE_SAMPLE_LIMIT
        )
        if len(contents) >= MIN_CLUSTER_MESSAGES:
            stopwords = generator.load_stopwords(
                bot.config.tokenizer_languages
            )
            clusters = await asyncio.to_thread(
                _cluster, contents, matrix, stopwords
            )
            lines = [
                f"{count / len(contents):.0%} · {label}"
                for label, count, _ in clusters[:TOP_TOPICS]
            ]
            embed.add_field(
                name="Top topics", value="\n".join(lines), inline=False
            )

        centroid = await store.user_centroid(guild.id, member.id)
        if centroid is not None:
            lines = []
            matches = await store.top_style_matches(
                guild.id, centroid, limit=1, exclude_user_id=member.id
            )
            if matches:
                match_id, similarity, _ = matches[0]
                match = guild.get_member(match_id)
                # A mention renders clickable in field values and never
                # pings from an embed.
                who = match.mention if match else f"<@{match_id}>"
                lines.append(
                    f"Closest style: {who}"
                    f" ({max(similarity, 0.0):.0%} match)"
                )
            percentile = await store.style_percentile(guild.id, member.id)
            if percentile is not None:
                lines.append(
                    "More distinctive than"
                    f" {percentile:.0f}% of profiled users"
                )
            if lines:
                embed.add_field(
                    name="Style", value="\n".join(lines), inline=False
                )
    else:
        embed.add_field(
            name="Messages",
            value=f"{message_count} parsable messages",
            inline=False,
        )

    phrases = _phrase_lines(
        chain.top_ngram_frequency(
            TOP_PHRASES,
            stopwords=generator.load_stopwords(bot.config.tokenizer_languages),
        ),
        message_count,
    )
    if phrases:
        embed.add_field(
            name="Signature phrases", value=phrases, inline=False
        )


async def _topic_stats(
    bot: "MarkovBot",
    embed: discord.Embed,
    guild: discord.Guild,
    member: discord.Member,
    chain,
    message_count: int,
    topic: str,
    semantic_ok: bool,
) -> None:
    store = bot.semantic

    if semantic_ok:
        import numpy as np

        embedder = get_embedder(bot.config)
        vec = await embedder.encode_query(topic)

        # Absolute similarity floors do not transfer between corpora
        # (short colloquial chat scores high against everything), so
        # "on topic" is calibrated per query: above the 95th percentile
        # of the query's similarity to a guild-wide sample.
        _, matrix = await store.sample_embeddings(
            guild.id, limit=BASELINE_SAMPLE_LIMIT, with_content=False
        )
        threshold = TOPIC_SIMILARITY
        guild_share = None
        if len(matrix) >= MIN_CLUSTER_MESSAGES:
            query = np.asarray(vec, dtype=np.float32)
            similarities = matrix @ query
            threshold = float(np.quantile(similarities, 0.95))
            guild_share = float((similarities >= threshold).mean())

        _, embedded, _ = await store.user_counts(guild.id, member.id)
        on_topic = await store.user_topic_count(
            guild.id, member.id, vec, threshold
        )
        if embedded and on_topic:
            share = on_topic / embedded
            lines = [
                f"{on_topic} messages"
                f" · {share:.1%} of their messages"
            ]
            if guild_share:
                lines.append(
                    f"{share / guild_share:.1f}× the server average"
                )
            embed.add_field(
                name="On this topic",
                value="\n".join(lines),
                inline=False,
            )
            best = await store.user_topic_messages(
                guild.id, member.id, vec, limit=1
            )
            if best:
                content, similarity = best[0]
                embed.add_field(
                    name="Closest message",
                    value=(
                        f"_{_snippet(content, QUOTE_MAX_CHARS)}_"
                        f" ({similarity:.0%})"
                    ),
                    inline=False,
                )
        else:
            embed.add_field(
                name="On this topic",
                value=(
                    f"Nothing on this topic from {member.display_name}."
                ),
                inline=False,
            )

    needle = topic.split(" ")[0]
    phrases = _phrase_lines(
        chain.top_ngram_frequency(
            TOP_PHRASES,
            needle,
            generator.load_stopwords(bot.config.tokenizer_languages),
        ),
        message_count,
    )
    if phrases:
        embed.add_field(
            name=f"Phrases with “{_snippet(needle, 30)}”",
            value=phrases,
            inline=False,
        )
