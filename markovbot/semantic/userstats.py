"""/stats: without a topic, a rendered profile card (see
insights.profile for the analysis and insights.card for the image);
with a topic, the member's affinity to it as an embed."""

from __future__ import annotations

import asyncio
import io
from datetime import datetime, timezone
from typing import TYPE_CHECKING

import discord

from .. import embeds, i18n, people
from ..i18n import Strings
from ..insights import card, emojis, poster
from ..insights.profile import ProfileEngine
from ..markov import generator
from ..util import try_message
from .embedder import get_embedder

if TYPE_CHECKING:
    from ..bot import MarkovBot

TOPIC_SIMILARITY = 0.78
BASELINE_SAMPLE_LIMIT = 10000
MIN_CLUSTER_MESSAGES = 60
TOP_PHRASES = 5
QUOTE_MAX_CHARS = 150

T = Strings({
    "server_only": ("Cannot run command here.", "Bu komut burada çalışmaz."),
    "cache_loading": (
        "The message cache is still loading — try again in a minute.",
        "Mesaj önbelleği hâlâ yükleniyor — bir dakika sonra tekrar dene.",
    ),
    "no_messages": (
        "No messages from {name} yet.",
        "Henüz mesaj yok (kullanıcı: {name}).",
    ),
    "semantic_footer": (
        "Semantic insights unavailable — run /embed to enable.",
        "Anlamsal analizler kullanılamıyor — açmak için /embed çalıştır.",
    ),
    "on_topic": ("On this topic", "Bu konuda"),
    "on_topic_count": (
        "{count} messages · {share} of their messages",
        "{count} mesaj · tüm mesajlarına oranı {share}",
    ),
    "vs_server": (
        "{ratio}× the server average",
        "Sunucu ortalamasının {ratio} katı",
    ),
    "closest": ("Closest message", "En yakın mesaj"),
    "nothing_on_topic": (
        "Nothing on this topic from {name}.",
        "Bu konuda hiç mesaj yok (kullanıcı: {name}).",
    ),
    "phrases": ("Phrases with “{needle}”", "“{needle}” geçen ifadeler"),
})


def _phrase_lines(pairs, message_count: int, lang: str = "en") -> str:
    lines = []
    for ngram, frequency in pairs:
        if not ngram:
            continue
        share = frequency / message_count
        lines.append(
            f"{ngram} — {i18n.num(lang, frequency)} ({i18n.pct(lang, share, 1)})"
        )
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


def profile_engine(bot: "MarkovBot") -> ProfileEngine:
    engine = getattr(bot, "_profile_engine", None)
    if engine is None:
        engine = ProfileEngine(
            bot.mirror,
            generator.load_stopwords(bot.config.tokenizer_languages),
            bot.config.tokenizer_languages,
        )
        bot._profile_engine = engine
    return engine


async def warm_profiles(bot: "MarkovBot") -> None:
    """Build the per-guild caches ahead of the first /stats (the style
    markers of every message are the slow part)."""
    await bot.mirror.messages_ready.wait()
    engine = profile_engine(bot)
    for guild in list(bot.guilds):
        try:
            await asyncio.to_thread(engine.warm, guild.id, bot.semantic.ready)
        except Exception as exc:  # warming is an optimization only
            print(f"Profile warm-up failed for {guild.id}: {exc!r}")


async def _profile_card(
    bot: "MarkovBot",
    ctx: discord.ApplicationContext,
    member: discord.Member,
    lang: str,
) -> None:
    guild = ctx.guild
    if not bot.mirror.messages_ready.is_set():
        await try_message(
            ctx.followup.send(T(lang, "cache_loading"), ephemeral=True),
            "send cache-loading notice",
        )
        return
    ignored = frozenset(int(u) for u in bot.config.semantic_ignored_user_ids)
    profile = await asyncio.to_thread(
        profile_engine(bot).build,
        guild.id,
        member.id,
        bot.config.display_timezone,
        semantic=bot.semantic.ready,
        ignored=ignored,
    )
    if profile is None:
        await try_message(
            ctx.edit(
                embed=embeds.info(
                    T(lang, "no_messages", name=member.display_name), lang=lang
                )
            ),
            "send empty stats",
        )
        return

    wanted = [p.user_id for p in profile.partners]
    if profile.twin:
        wanted.append(profile.twin[0])
    wanted = list(dict.fromkeys(wanted))
    names = await poster.readable_names(bot, guild, wanted)
    channel_names = {}
    for channel_id, _ in profile.channels:
        channel = guild.get_channel_or_thread(channel_id)
        if channel is not None:
            channel_names[channel_id] = channel.name
    try:
        avatar = await member.display_avatar.with_size(256).read()
    except (discord.HTTPException, discord.NotFound):
        avatar = None

    try:
        reactions = await bot.db.user_reactions(guild.id, member.id)
    except Exception as exc:  # the card still has the emojis in messages
        print(f"/stats: could not read reactions: {exc!r}")
        reactions = []
    profile.emojis = emojis.top(profile.written_emojis, reactions)
    custom = [use.key for use in profile.emojis if use.custom]
    images = await asyncio.gather(*(people.custom_emoji(bot, key) for key in custom))

    png = await asyncio.to_thread(
        card.render,
        profile,
        display_name=poster.readable(member.display_name, poster.handle_of(member)),
        guild_name=guild.name,
        names=names,
        channel_names=channel_names,
        avatar=avatar,
        emoji_images={key: data for key, data in zip(custom, images) if data},
        generated=datetime.now(timezone.utc),
        lang=lang,
    )
    file = discord.File(io.BytesIO(png), filename=f"stats-{member.id}.png")
    await try_message(
        ctx.edit(content=None, embed=None, file=file), "send stats card"
    )


async def generate_stats(
    bot: "MarkovBot",
    ctx: discord.ApplicationContext,
    member: discord.Member,
    topic: str | None = None,
) -> None:
    lang = i18n.of(bot, ctx)
    guild = ctx.guild
    if guild is None:
        await try_message(
            ctx.followup.send(T(lang, "server_only"), ephemeral=True),
            "send 'cannot run here' notice",
        )
        return

    if not topic:
        await _profile_card(bot, ctx, member, lang)
        return

    result = await generator.build_chain(bot, ctx, user_id=member.id)
    if result is None:
        return
    chain, message_count = result

    semantic_ok = await _semantic_ok(bot)
    embed = embeds.info(
        f"{member.display_name} · “{_snippet(topic, 60)}”", lang=lang
    )
    embed.set_thumbnail(url=member.display_avatar.url)
    await _topic_stats(
        bot, embed, guild, member, chain, message_count, topic, semantic_ok,
        lang,
    )

    if not semantic_ok:
        embed.set_footer(text=T(lang, "semantic_footer"))

    await try_message(ctx.edit(embed=embed), "update stats message")


async def _topic_stats(
    bot: "MarkovBot",
    embed: discord.Embed,
    guild: discord.Guild,
    member: discord.Member,
    chain,
    message_count: int,
    topic: str,
    semantic_ok: bool,
    lang: str = "en",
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
                T(
                    lang,
                    "on_topic_count",
                    count=i18n.num(lang, on_topic),
                    share=i18n.pct(lang, share, 1),
                )
            ]
            if guild_share:
                lines.append(
                    T(
                        lang,
                        "vs_server",
                        ratio=i18n.num(lang, share / guild_share, 1),
                    )
                )
            embed.add_field(
                name=T(lang, "on_topic"),
                value="\n".join(lines),
                inline=False,
            )
            best = await store.user_topic_messages(
                guild.id, member.id, vec, limit=1
            )
            if best:
                content, similarity = best[0]
                embed.add_field(
                    name=T(lang, "closest"),
                    value=(
                        f"_{_snippet(content, QUOTE_MAX_CHARS)}_"
                        f" ({i18n.pct(lang, similarity)})"
                    ),
                    inline=False,
                )
        else:
            embed.add_field(
                name=T(lang, "on_topic"),
                value=T(lang, "nothing_on_topic", name=member.display_name),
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
        lang,
    )
    if phrases:
        embed.add_field(
            name=T(lang, "phrases", needle=_snippet(needle, 30)),
            value=phrases,
            inline=False,
        )
