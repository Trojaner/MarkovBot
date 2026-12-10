from __future__ import annotations

from datetime import timezone
from typing import TYPE_CHECKING

import discord

from .. import i18n
from ..i18n import Strings
from ..insights import poster
from ..util import is_blocked, safe_defer, try_message
from .embedder import get_embedder

if TYPE_CHECKING:
    from ..bot import MarkovBot

SIMILARITY_THRESHOLD = 0.72
SNIPPET_LENGTH = 120
MAX_RESULTS = 6

T = Strings({
    "server_only": ("Cannot run command here.", "Bu komut burada çalışmaz."),
    "semantic_unavailable": (
        "Semantic features are not set up on this server's database"
        " — ask the bot owner to run /embed.",
        "Anlamsal özellikler bu sunucunun veritabanında kurulu değil"
        " — bot sahibinden /embed çalıştırmasını iste.",
    ),
    "embedder_missing": (
        "The embedding model dependencies are missing"
        " — ask the bot owner to check the logs.",
        "Gömme modelinin bağımlılıkları eksik"
        " — bot sahibinden logları kontrol etmesini iste.",
    ),
    "no_embeddings": (
        "No embedded messages yet — ask the bot owner to run /embed.",
        "Henüz gömülmüş mesaj yok — bot sahibinden /embed çalıştırmasını iste.",
    ),
    "no_matches": ("No matching messages found.", "Eşleşen mesaj bulunamadı."),
    "kicker": ("Search", "Arama"),
    "results": ("Results", "Sonuçlar"),
})


class SearchCog(discord.Cog):
    def __init__(self, bot: "MarkovBot") -> None:
        self.bot = bot

    @discord.slash_command(
        name="search", description="Semantically search imported messages"
    )
    @discord.option("query", str, description="What to search for.")
    @discord.option(
        "user",
        discord.Member,
        description="Only search this user's messages.",
        required=False,
        default=None,
    )
    @discord.option(
        "channel",
        discord.TextChannel,
        description="Only search this channel.",
        required=False,
        default=None,
    )
    async def search(
        self,
        ctx: discord.ApplicationContext,
        query: str,
        user: discord.Member | None,
        channel: discord.TextChannel | None,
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

        print(
            f"{ctx.author.name} searches {guild.name} for query {query}"
            f" (user {user.display_name if user else '<any>'},"
            f" channel {channel.name if channel else '<any>'})"
        )

        query_vec = await embedder.encode_query(query)
        rows = await self.bot.semantic.search(
            guild.id,
            query_vec,
            user_id=user.id if user else None,
            channel_id=channel.id if channel else None,
            limit=8,
        )

        if not rows:
            await try_message(
                ctx.followup.send(T(lang, "no_embeddings"), ephemeral=True),
                "send 'no embeddings' notice",
            )
            return

        hits = [
            row for row in rows if row[5] >= SIMILARITY_THRESHOLD
        ]
        if not hits:
            await try_message(
                ctx.followup.send(T(lang, "no_matches"), ephemeral=True),
                "send 'no matches' notice",
            )
            return

        hits = hits[:MAX_RESULTS]
        found = await poster.people(self.bot, guild, [row[2] for row in hits], lang)
        quotes = [
            poster.Quote(
                poster.plain(content, guild, lang)[:SNIPPET_LENGTH * 2],
                found[user_id],
                f"{poster.channel_name(guild, channel_id)}  ·  "
                f"{i18n.fmt_date(lang, when.replace(tzinfo=timezone.utc))}",
                i18n.pct(lang, sim),
            )
            for message_id, channel_id, user_id, content, when, sim in hits
        ]
        card = poster.Poster(
            "search",
            f"{T(lang, 'kicker')}  ·  {guild.name}",
            poster.plain(query, guild, lang)[:160],
            title_style="quote",
            subtitle=" · ".join(
                part for part in (
                    user.display_name if user else "",
                    f"#{channel.name}" if channel else "",
                ) if part
            ),
            blocks=[poster.Quotes(T(lang, "results"), quotes)],
            lang=lang,
        )
        await poster.send(ctx, card, "send search results", followup=True, ephemeral=True)
