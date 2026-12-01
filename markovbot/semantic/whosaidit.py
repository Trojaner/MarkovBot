"""Style-matching games built on the user_style centroids: guess who
would say a phrase and find writing-style soulmates."""

from __future__ import annotations

from typing import TYPE_CHECKING

import discord

from .. import embeds, i18n
from ..i18n import Strings
from ..util import ephemeral_notice, is_blocked, safe_defer, try_message
from .embedder import get_embedder

if TYPE_CHECKING:
    from ..bot import MarkovBot

T = Strings({
    "server_only": ("Cannot run command here.", "Bu komut burada çalışmaz."),
    "semantic_unavailable": (
        "Semantic features are not set up on this server's database"
        " — ask the bot owner to run /embed.",
        "Anlamsal özellikler bu sunucunun veritabanında kurulu değil"
        " — bot sahibinden /embed çalıştırmasını iste.",
    ),
    "embedder_missing": (
        "The embedding model dependencies are missing — ask the bot owner"
        " to install them and run /embed.",
        "Gömme modelinin bağımlılıkları eksik — bot sahibinden bunları"
        " kurup /embed çalıştırmasını iste.",
    ),
    "unknown_user": ("User {id}", "Kullanıcı {id}"),
    "match_line": (
        "**{rank}.** {who} — {similarity} match · {count} messages",
        "**{rank}.** {who} — {similarity} benzerlik · {count} mesaj",
    ),
    "no_profiles": (
        "No style profiles yet — ask the bot owner to run /embed.",
        "Henüz üslup profili yok — bot sahibinden /embed çalıştırmasını iste.",
    ),
    "not_enough": (
        "Not enough embedded messages from {name} yet.",
        "Henüz yeterince gömülmüş mesaj yok (kullanıcı: {name}).",
    ),
    "soulmates_title": (
        "Style soulmates · {name}",
        "Üslup ruh eşleri · {name}",
    ),
    "no_pairs": (
        "No user pairs above {threshold} style match"
        " (or fewer than 3 style profiles yet).",
        "Üslup benzerliği {threshold} üzerinde olan kullanıcı çifti yok"
        " (ya da henüz 3'ten az üslup profili var).",
    ),
    "pair_line": (
        "**{rank}.** {a} ↔ {b} — {similarity} match · {count_a}/{count_b} messages",
        "**{rank}.** {a} ↔ {b} — {similarity} benzerlik · {count_a}/{count_b} mesaj",
    ),
    "alts_title": ("Possible alts", "Olası yan hesaplar"),
    "alts_footer": (
        "Style similarity is a hint, not proof.",
        "Üslup benzerliği bir ipucudur, kanıt değil.",
    ),
})


def _truncate(text: str, length: int) -> str:
    return text if len(text) <= length else text[: length - 1] + "…"


class StyleCog(discord.Cog):
    def __init__(self, bot: "MarkovBot") -> None:
        self.bot = bot

    async def _guard(self, ctx: discord.ApplicationContext, lang: str) -> bool:
        if is_blocked(self.bot, ctx):
            await try_message(ctx.delete(), "delete deferred reply")
            return False
        if ctx.guild is None:
            await ephemeral_notice(ctx, T(lang, "server_only"))
            return False
        if not self.bot.semantic.available:
            await ephemeral_notice(ctx, T(lang, "semantic_unavailable"))
            return False
        if not self.bot.semantic.ready:
            await ephemeral_notice(ctx, self.bot.semantic.warming_up_notice(lang))
            return False
        if not await get_embedder(self.bot.config).available():
            await ephemeral_notice(ctx, T(lang, "embedder_missing"))
            return False
        return True

    async def _user_link(
        self, ctx: discord.ApplicationContext, user_id: int, lang: str
    ) -> str:
        """A clickable reference: a mention for guild members (embeds
        never ping), a masked profile link for users who left. The
        member cache misses users without the members intent, hence
        the fetch fallbacks (top-3 only)."""
        member = ctx.guild.get_member(user_id)
        if member is None:
            try:
                member = await ctx.guild.fetch_member(user_id)
            except discord.HTTPException:
                member = None
        if member is not None:
            return member.mention
        user = self.bot.get_user(user_id)
        if user is None:
            try:
                user = await self.bot.fetch_user(user_id)
            except discord.HTTPException:
                return T(lang, "unknown_user", id=user_id)
        name = discord.utils.escape_markdown(user.display_name)
        return f"[{name}](https://discord.com/users/{user_id})"

    async def _ranked_embed(
        self,
        ctx: discord.ApplicationContext,
        title: str,
        matches: list[tuple[int, float, int]],
        lang: str,
    ) -> discord.Embed:
        # Mentions and links only render in the description and field
        # values, not in field names, so the ranking is one description.
        embed = embeds.info(title, lang=lang)
        lines = []
        for rank, (user_id, similarity, message_count) in enumerate(
            matches, start=1
        ):
            who = await self._user_link(ctx, user_id, lang)
            lines.append(
                T(
                    lang,
                    "match_line",
                    rank=rank,
                    who=who,
                    similarity=i18n.pct(lang, max(similarity, 0.0)),
                    count=i18n.num(lang, message_count),
                )
            )
        embed.description = "\n".join(lines)
        return embed

    @discord.slash_command(
        name="whosaidit",
        description="Guess which user would say a phrase",
    )
    @discord.option("phrase", str, description="Phrase to attribute.")
    async def whosaidit(
        self, ctx: discord.ApplicationContext, phrase: str
    ) -> None:
        if not await safe_defer(ctx):
            return
        lang = i18n.of(self.bot, ctx)
        if not await self._guard(ctx, lang):
            return

        # A hypothetical message is compared against message centroids,
        # so it embeds on the passage side, not the query side.
        embedder = get_embedder(self.bot.config)
        vec = (await embedder.encode_passages([phrase]))[0]
        matches = await self.bot.semantic.top_style_matches(
            ctx.guild.id, vec, limit=3
        )
        if not matches:
            await ephemeral_notice(ctx, T(lang, "no_profiles"))
            return

        print(
            f"{ctx.author.name} plays whosaidit in {ctx.guild.name}"
            f" with phrase {phrase}"
        )
        embed = await self._ranked_embed(
            ctx, _truncate(phrase, 80), matches, lang
        )
        await try_message(ctx.edit(embed=embed), "send whosaidit results")

    @discord.slash_command(
        name="soulmate",
        description="Find whose writing style matches a user's",
    )
    @discord.option("user", discord.Member, description="User to match.")
    async def soulmate(
        self, ctx: discord.ApplicationContext, user: discord.Member
    ) -> None:
        if not await safe_defer(ctx):
            return
        lang = i18n.of(self.bot, ctx)
        if not await self._guard(ctx, lang):
            return

        centroid = await self.bot.semantic.user_centroid(
            ctx.guild.id, user.id
        )
        if centroid is None:
            await ephemeral_notice(
                ctx, T(lang, "not_enough", name=user.display_name)
            )
            return

        matches = await self.bot.semantic.top_style_matches(
            ctx.guild.id, centroid, limit=3, exclude_user_id=user.id
        )
        if not matches:
            await ephemeral_notice(ctx, T(lang, "no_profiles"))
            return

        print(
            f"{ctx.author.name} finds soulmates for {user.display_name}"
            f" in {ctx.guild.name}"
        )
        embed = await self._ranked_embed(
            ctx,
            T(lang, "soulmates_title", name=user.display_name),
            matches,
            lang,
        )
        await try_message(ctx.edit(embed=embed), "send soulmate results")

    @discord.slash_command(
        name="altdetector",
        description="Find users with suspiciously similar writing styles",
    )
    @discord.option(
        "threshold",
        int,
        description="Minimum style match percentage.",
        required=False,
        default=90,
        min_value=50,
        max_value=99,
    )
    async def altdetector(
        self, ctx: discord.ApplicationContext, threshold: int
    ) -> None:
        if not await safe_defer(ctx):
            return
        lang = i18n.of(self.bot, ctx)
        if not await self._guard(ctx, lang):
            return

        pairs = await self.bot.semantic.style_pairs(
            ctx.guild.id, min_similarity=threshold / 100
        )
        if not pairs:
            await ephemeral_notice(
                ctx,
                T(lang, "no_pairs", threshold=i18n.pct(lang, threshold / 100)),
            )
            return

        print(
            f"{ctx.author.name} runs altdetector in {ctx.guild.name}"
            f" (threshold {threshold}%)"
        )
        lines = []
        for rank, (user_a, user_b, similarity, count_a, count_b) in (
            enumerate(pairs, start=1)
        ):
            link_a = await self._user_link(ctx, user_a, lang)
            link_b = await self._user_link(ctx, user_b, lang)
            lines.append(
                T(
                    lang,
                    "pair_line",
                    rank=rank,
                    a=link_a,
                    b=link_b,
                    similarity=i18n.pct(lang, similarity),
                    count_a=i18n.num(lang, count_a),
                    count_b=i18n.num(lang, count_b),
                )
            )
        embed = embeds.info(T(lang, "alts_title"), lang=lang)
        embed.description = "\n".join(lines)
        embed.set_footer(text=T(lang, "alts_footer"))
        await try_message(ctx.edit(embed=embed), "send altdetector results")
