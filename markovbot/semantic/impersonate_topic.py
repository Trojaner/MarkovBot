"""Impersonation constrained to a topic: the corpus is the user's
messages nearest to the topic embedding instead of their full history."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import discord

from .. import i18n
from ..i18n import Strings
from ..markov import generator
from ..markov.generator import MAX_ORDER, MIN_ORDER, _require_text_channel
from ..util import is_blocked, normalize, safe_defer, try_message, usable
from .embedder import get_embedder

if TYPE_CHECKING:
    from ..bot import MarkovBot

TOPIC_SIMILARITY = 0.78
TOPIC_MESSAGE_LIMIT = 1500
MIN_TOPIC_MESSAGES = 25

T = Strings({
    "server_only": ("Cannot run command here.", "Bu komut burada çalışmaz."),
    "semantic_unavailable": (
        "Semantic features are not set up on this server's database"
        " — ask the bot owner to run /embed.",
        "Anlamsal özellikler bu sunucunun veritabanında kurulu değil"
        " — bot sahibinden /embed çalıştırmasını iste.",
    ),
    "embedder_missing": (
        "Semantic features are unavailable — the embedding model"
        " dependencies are missing.",
        "Anlamsal özellikler kullanılamıyor — gömme modelinin"
        " bağımlılıkları eksik.",
    ),
    "no_embeddings": (
        "No embedded messages yet — ask the bot owner to run /embed.",
        "Henüz gömülmüş mesaj yok — bot sahibinden /embed çalıştırmasını iste.",
    ),
    "not_enough": (
        "Not enough on-topic messages from {name} about that.",
        "Bu konuda yeterli mesaj yok (kullanıcı: {name}).",
    ),
    "failed": (
        "Failed to generate a message about that topic.",
        "Bu konu hakkında mesaj üretilemedi.",
    ),
})


class TopicImpersonateCog(discord.Cog):
    def __init__(self, bot: "MarkovBot") -> None:
        self.bot = bot

    @discord.slash_command(
        name="impersonate-topic",
        description="Impersonate a user about a specific topic",
    )
    @discord.option("user", discord.Member, description="User to impersonate.")
    @discord.option("topic", str, description="Topic to talk about.")
    async def impersonate_topic(
        self,
        ctx: discord.ApplicationContext,
        user: discord.Member,
        topic: str,
    ) -> None:
        if not await safe_defer(ctx, ephemeral=True):
            return
        if is_blocked(self.bot, ctx):
            await try_message(ctx.delete(), "delete deferred reply")
            return

        lang = i18n.of(self.bot, ctx)
        guild = ctx.guild
        if guild is None:
            await try_message(
                ctx.followup.send(T(lang, "server_only"), ephemeral=True),
                "send 'cannot run here' notice",
            )
            return

        if not self.bot.semantic.available:
            await try_message(
                ctx.followup.send(
                    T(lang, "semantic_unavailable"), ephemeral=True
                ),
                "send 'semantic unavailable' notice",
            )
            return
        if not self.bot.semantic.ready:
            await try_message(
                ctx.followup.send(
                    self.bot.semantic.warming_up_notice(lang), ephemeral=True
                ),
                "send 'semantic warming up' notice",
            )
            return

        embedder = get_embedder(self.bot.config)
        if not await embedder.available():
            await try_message(
                ctx.followup.send(T(lang, "embedder_missing"), ephemeral=True),
                "send 'embedder unavailable' notice",
            )
            return

        channel = _require_text_channel(ctx)
        if channel is None:
            await try_message(
                ctx.followup.send(T(lang, "server_only"), ephemeral=True),
                "send 'cannot run here' notice",
            )
            return

        vec = await embedder.encode_query(topic)
        rows = await self.bot.semantic.user_topic_messages(
            guild.id, user.id, vec, limit=TOPIC_MESSAGE_LIMIT
        )
        if not rows:
            await try_message(
                ctx.followup.send(T(lang, "no_embeddings"), ephemeral=True),
                "send 'no embeddings' notice",
            )
            return

        messages = [
            normalized
            for content, similarity in rows
            if similarity >= TOPIC_SIMILARITY
            and (normalized := usable(content))
        ]
        if len(messages) < MIN_TOPIC_MESSAGES:
            await try_message(
                ctx.followup.send(
                    T(lang, "not_enough", name=user.display_name),
                    ephemeral=True,
                ),
                "send 'not enough on-topic' notice",
            )
            return

        # Topic corpora are query-specific; the chain cache would never
        # be hit, so build fresh every time (milliseconds natively).
        chain = await asyncio.to_thread(
            self.bot.mirror.corpus.chain_from_texts,
            messages,
            min_order=MIN_ORDER,
            max_order=MAX_ORDER,
        )

        seed_tokens = (
            normalize(topic).split(" ") if topic and topic.strip() else None
        )
        text = await asyncio.to_thread(
            generator.generate_message, chain, seed_tokens
        )
        if seed_tokens and (not text or text == " ".join(seed_tokens)):
            text = await asyncio.to_thread(
                generator.generate_message, chain, None
            )

        if not text:
            await try_message(
                ctx.followup.send(T(lang, "failed"), ephemeral=True),
                "send 'failed to generate' notice",
            )
            return

        print(
            f"{ctx.author.name} impersonates {user.display_name}"
            f" in {channel.name} about topic {topic}"
            f" ({len(messages)} on-topic messages)"
        )

        await try_message(ctx.delete(), "delete deferred reply")

        await generator.send_impersonation(channel, text, member=user, lang=lang)
