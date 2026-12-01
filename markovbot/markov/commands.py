from __future__ import annotations

import asyncio
import traceback
from typing import TYPE_CHECKING

import discord

from . import generator
from .. import embeds, importer
from ..semantic import userstats
from ..util import is_blocked, safe_defer, try_message

if TYPE_CHECKING:
    from ..bot import MarkovBot


class MarkovCog(discord.Cog):
    def __init__(self, bot: "MarkovBot") -> None:
        self.bot = bot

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
        if not await safe_defer(ctx, ephemeral=True):
            return
        if is_blocked(self.bot, ctx):
            await try_message(ctx.delete(), "delete deferred reply")
            return

        await generator.impersonate(self.bot, ctx, member=user, query=query)

    @discord.slash_command(
        name="impersonate-reply",
        description="Impersonate a user, replying to a message",
    )
    @discord.option("user", discord.Member, description="User to impersonate.")
    @discord.option(
        "message",
        str,
        description="Link or ID of the message to reply to."
        " Defaults to the newest message in the channel.",
        required=False,
        default=None,
    )
    @discord.option(
        "query", str, description="Markov query.", required=False, default=None
    )
    async def impersonate_reply(
        self,
        ctx: discord.ApplicationContext,
        user: discord.Member,
        message: str | None,
        query: str | None,
    ) -> None:
        if not await safe_defer(ctx, ephemeral=True):
            return
        if is_blocked(self.bot, ctx):
            await try_message(ctx.delete(), "delete deferred reply")
            return

        channel = ctx.channel
        if not isinstance(channel, discord.TextChannel):
            await try_message(
                ctx.followup.send("Cannot run command here.", ephemeral=True),
                "send 'cannot run here' notice",
            )
            return

        target = await generator.resolve_reply_target(channel, message)
        if isinstance(target, str):
            await try_message(
                ctx.followup.send(target, ephemeral=True),
                "send reply target notice",
            )
            return

        await generator.impersonate(
            self.bot, ctx, member=user, query=query, reply_to=target
        )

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
        if not await safe_defer(ctx, ephemeral=True):
            return
        if is_blocked(self.bot, ctx):
            await try_message(ctx.delete(), "delete deferred reply")
            return

        await generator.impersonate(self.bot, ctx, query=query, limit=50000)

    @discord.slash_command(name="stats", description="Get stats about a user")
    @discord.option("user", discord.Member, description="User to profile.")
    @discord.option(
        "topic",
        str,
        description="Topic or word to analyze.",
        required=False,
        default=None,
    )
    async def stats(
        self,
        ctx: discord.ApplicationContext,
        user: discord.Member,
        topic: str | None,
    ) -> None:
        if not await safe_defer(ctx):
            return
        if is_blocked(self.bot, ctx):
            await try_message(ctx.delete(), "delete deferred reply")
            return

        await userstats.generate_stats(self.bot, ctx, member=user, topic=topic)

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
        if not await safe_defer(ctx):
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
