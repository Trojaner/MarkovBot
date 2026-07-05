from __future__ import annotations

import asyncio
import time
import traceback
from typing import TYPE_CHECKING

import aiohttp
import discord

from . import embeds, generator, importer
from .util import try_message

if TYPE_CHECKING:
    from .bot import MarkovBot


class MarkovCog(discord.Cog):
    def __init__(self, bot: "MarkovBot") -> None:
        self.bot = bot

    def _blocked(self, ctx: discord.ApplicationContext) -> bool:
        return str(ctx.author.id) in self.bot.config.blocked_user_ids

    @staticmethod
    async def _safe_defer(
        ctx: discord.ApplicationContext, ephemeral: bool = False
    ) -> bool:
        """Defer, tolerating interactions that expired in transit.

        Discord gives 3 seconds to acknowledge; on a slow gateway path the
        defer can fail with 10062 Unknown interaction.
        """
        name = ctx.command.qualified_name if ctx.command else "<unknown>"
        age = (
            discord.utils.utcnow() - ctx.interaction.created_at
        ).total_seconds()
        started = time.perf_counter()
        try:
            await ctx.defer(ephemeral=ephemeral)
        except discord.NotFound:
            rest = time.perf_counter() - started
            print(
                f"/{name}: interaction expired before it could be"
                f" acknowledged (was already {age:.2f}s old when received;"
                f" defer attempt took {rest:.2f}s). The gateway or REST"
                " path (proxy?) is too slow."
            )
            return False
        except (discord.HTTPException, aiohttp.ClientError, OSError) as exc:
            print(
                f"/{name}: could not acknowledge interaction"
                f" (age {age:.2f}s): {exc}"
            )
            return False

        took = time.perf_counter() - started
        if age + took > 1.5:
            print(
                f"/{name}: slow interaction path - event age {age:.2f}s,"
                f" defer round-trip {took:.2f}s."
            )
        return True

    @discord.slash_command(name="impersonate", description="Impersonate a user")
    @discord.option("user", discord.Member, description="User to impersonate.")
    @discord.option(
        "query", str, description="Markov query.", required=False, default=None
    )
    async def impersonate(
        self,
        ctx: discord.ApplicationContext,
        user: discord.Member,
        query: str | None,
    ) -> None:
        if not await self._safe_defer(ctx, ephemeral=True):
            return
        if self._blocked(ctx):
            await try_message(ctx.delete(), "delete deferred reply")
            return

        await generator.impersonate(self.bot, ctx, member=user, query=query)

    @discord.slash_command(
        name="hive",
        description="Impersonate with the hive mind of the whole guild",
    )
    @discord.option(
        "query", str, description="Markov query.", required=False, default=None
    )
    async def hive(
        self, ctx: discord.ApplicationContext, query: str | None
    ) -> None:
        if not await self._safe_defer(ctx, ephemeral=True):
            return
        if self._blocked(ctx):
            await try_message(ctx.delete(), "delete deferred reply")
            return

        await generator.impersonate(self.bot, ctx, query=query, limit=50000)

    @discord.slash_command(name="stats", description="Get stats about a user")
    @discord.option("user", discord.Member, description="User to impersonate.")
    @discord.option(
        "query", str, description="The token to lookup.", required=False, default=None
    )
    async def stats(
        self,
        ctx: discord.ApplicationContext,
        user: discord.Member,
        query: str | None,
    ) -> None:
        if not await self._safe_defer(ctx):
            return
        if self._blocked(ctx):
            await try_message(ctx.delete(), "delete deferred reply")
            return

        await generator.generate_stats(self.bot, ctx, member=user, query=query)

    @discord.slash_command(
        name="import", description="Import messages to database."
    )
    @discord.option(
        "channel", discord.TextChannel, description="Channel to import from."
    )
    @discord.option(
        "user",
        discord.Member,
        description="User to import from.",
        required=False,
        default=None,
    )
    async def import_messages(
        self,
        ctx: discord.ApplicationContext,
        channel: discord.TextChannel,
        user: discord.Member | None,
    ) -> None:
        if not await self._safe_defer(ctx):
            return

        if str(ctx.author.id) != (self.bot.config.bot_owner_id or ""):
            denied = embeds.error()
            denied.description = "Permission denied."
            await try_message(ctx.edit(embed=denied), "send permission notice")
            return

        user_id = user.id if user else None
        await importer.run_import(self.bot, channel, user_id=user_id, ctx=ctx)

    @discord.Cog.listener()
    async def on_unknown_application_command(
        self, interaction: discord.Interaction
    ) -> None:
        # Ack interactions with stale command ids so the user does not see
        # "Application did not respond"; the sync in on_ready cleans them up.
        name = (interaction.data or {}).get("name", "<unknown>")
        print(f"Unknown application command invoked: {name}")
        await try_message(
            interaction.response.send_message(
                "This command registration was outdated and has been"
                " refreshed - please try again.",
                ephemeral=True,
            ),
            "acknowledge unknown command",
        )

    @discord.Cog.listener()
    async def on_application_command_error(
        self,
        ctx: discord.ApplicationContext,
        error: discord.DiscordException,
    ) -> None:
        command_name = ctx.command.qualified_name if ctx.command else "<unknown>"
        print(f"An error occurred in '{command_name}' command.")
        traceback.print_exception(type(error), error, error.__traceback__)

        failure = embeds.error()
        failure.description = "An error occurred, please try again later."

        if ctx.interaction.response.is_done():
            sent = await try_message(
                ctx.edit(embed=failure), "send error notice"
            )
        else:
            sent = await try_message(
                ctx.respond(embed=failure, ephemeral=True), "send error notice"
            )
        if not sent:
            return

        await asyncio.sleep(2.5)
        await try_message(ctx.delete(), "delete error notice")
