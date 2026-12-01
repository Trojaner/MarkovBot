"""Style-matching games built on the user_style centroids: guess who
would say a phrase and find writing-style soulmates."""

from __future__ import annotations

from typing import TYPE_CHECKING

import discord

from .. import embeds
from ..util import ephemeral_notice, is_blocked, safe_defer, try_message
from .embedder import get_embedder

if TYPE_CHECKING:
    from ..bot import MarkovBot


def _truncate(text: str, length: int) -> str:
    return text if len(text) <= length else text[: length - 1] + "…"


class StyleCog(discord.Cog):
    def __init__(self, bot: "MarkovBot") -> None:
        self.bot = bot

    async def _guard(self, ctx: discord.ApplicationContext) -> bool:
        if is_blocked(self.bot, ctx):
            await try_message(ctx.delete(), "delete deferred reply")
            return False
        if ctx.guild is None:
            await ephemeral_notice(ctx, "Cannot run command here.")
            return False
        if not self.bot.semantic.available:
            await ephemeral_notice(
                ctx,
                "Semantic features are not set up on this server's"
                " database — ask the bot owner to run /embed.",
            )
            return False
        if not self.bot.semantic.ready:
            await ephemeral_notice(ctx, self.bot.semantic.warming_up_notice())
            return False
        if not await get_embedder(self.bot.config).available():
            await ephemeral_notice(
                ctx,
                "The embedding model dependencies are missing — ask the"
                " bot owner to install them and run /embed.",
            )
            return False
        return True

    async def _user_link(
        self, ctx: discord.ApplicationContext, user_id: int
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
                return f"User {user_id}"
        name = discord.utils.escape_markdown(user.display_name)
        return f"[{name}](https://discord.com/users/{user_id})"

    async def _ranked_embed(
        self,
        ctx: discord.ApplicationContext,
        title: str,
        matches: list[tuple[int, float, int]],
    ) -> discord.Embed:
        # Mentions and links only render in the description and field
        # values, not in field names, so the ranking is one description.
        embed = embeds.info(title)
        lines = []
        for rank, (user_id, similarity, message_count) in enumerate(
            matches, start=1
        ):
            who = await self._user_link(ctx, user_id)
            lines.append(
                f"**{rank}.** {who} — {max(similarity, 0.0):.0%} match"
                f" · {message_count} messages"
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
        if not await self._guard(ctx):
            return

        # A hypothetical message is compared against message centroids,
        # so it embeds on the passage side, not the query side.
        embedder = get_embedder(self.bot.config)
        vec = (await embedder.encode_passages([phrase]))[0]
        matches = await self.bot.semantic.top_style_matches(
            ctx.guild.id, vec, limit=3
        )
        if not matches:
            await ephemeral_notice(
                ctx,
                "No style profiles yet — ask the bot owner to run"
                " /embed.",
            )
            return

        print(
            f"{ctx.author.name} plays whosaidit in {ctx.guild.name}"
            f" with phrase {phrase}"
        )
        embed = await self._ranked_embed(ctx, _truncate(phrase, 80), matches)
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
        if not await self._guard(ctx):
            return

        centroid = await self.bot.semantic.user_centroid(
            ctx.guild.id, user.id
        )
        if centroid is None:
            await ephemeral_notice(
                ctx,
                "Not enough embedded messages from"
                f" {user.display_name} yet.",
            )
            return

        matches = await self.bot.semantic.top_style_matches(
            ctx.guild.id, centroid, limit=3, exclude_user_id=user.id
        )
        if not matches:
            await ephemeral_notice(
                ctx,
                "No style profiles yet — ask the bot owner to run"
                " /embed.",
            )
            return

        print(
            f"{ctx.author.name} finds soulmates for {user.display_name}"
            f" in {ctx.guild.name}"
        )
        embed = await self._ranked_embed(
            ctx, f"{user.display_name}'s style soulmates", matches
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
        if not await self._guard(ctx):
            return

        pairs = await self.bot.semantic.style_pairs(
            ctx.guild.id, min_similarity=threshold / 100
        )
        if not pairs:
            await ephemeral_notice(
                ctx,
                f"No user pairs above {threshold}% style match"
                " (or fewer than 3 style profiles yet).",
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
            link_a = await self._user_link(ctx, user_a)
            link_b = await self._user_link(ctx, user_b)
            lines.append(
                f"**{rank}.** {link_a} ↔ {link_b}"
                f" — {similarity:.0%} match"
                f" · {count_a}/{count_b} messages"
            )
        embed = embeds.info("Possible alts")
        embed.description = "\n".join(lines)
        embed.set_footer(
            text="Style similarity is a hint, not proof."
        )
        await try_message(ctx.edit(embed=embed), "send altdetector results")
