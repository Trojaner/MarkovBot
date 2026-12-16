from __future__ import annotations

import asyncio
import traceback
from typing import TYPE_CHECKING

import discord

from . import generator
from .. import embeds, i18n, importer
from ..i18n import Strings
from ..insights.commands import PERIOD_HELP, period_option
from ..insights.periods import PeriodError, parse_period
from ..semantic import userstats
from ..util import ephemeral_notice, is_blocked, safe_defer, try_message

if TYPE_CHECKING:
    from ..bot import MarkovBot


T = Strings({
    "permission_denied": ("Permission denied.", "Bu komutu kullanma yetkin yok."),
    "server_only": ("This only works in a server.", "Bu komut yalnızca sunucularda çalışır."),
    "language_set_title": ("Language updated", "Dil güncellendi"),
    "language_set": (
        "I will answer in **{name}** on this server from now on.",
        "Bu sunucuda artık **{name}** yanıt vereceğim.",
    ),
    "cannot_run_here": ("Cannot run command here.", "Bu komut burada kullanılamaz."),
    "outdated_command": (
        "This command registration was outdated and has been refreshed - please try again.",
        "Bu komutun kaydı eskimişti ve yenilendi, lütfen tekrar dene.",
    ),
    "period_error": ("{error}\nFormats: {help}", "{error}\nÖrnek biçimler: {help}"),
    "period_or_continue": (
        "Use either `period` or `continue`. `continue` picks up the last period where it stopped.",
        "`period` ya da `continue` seçeneklerinden birini kullan. `continue` son dönemi kaldığı yerden sürdürür.",
    ),
    "command_error": (
        "An error occurred, please try again later.",
        "Bir hata oluştu, lütfen daha sonra tekrar dene.",
    ),
})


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

        lang = i18n.of(self.bot, ctx)
        channel = ctx.channel
        if not isinstance(channel, discord.TextChannel):
            await try_message(
                ctx.followup.send(T(lang, "cannot_run_here"), ephemeral=True),
                "send 'cannot run here' notice",
            )
            return

        target = await generator.resolve_reply_target(channel, message, lang)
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
    @discord.option(
        "period",
        str,
        description=period_option("new messages"),
        required=False,
        default=None,
    )
    @discord.option(
        "continue",
        bool,
        parameter_name="resume",
        description="Continue the channel's last period import where it stopped.",
        required=False,
        default=False,
    )
    async def import_messages(
        self,
        ctx: discord.ApplicationContext,
        channel: discord.TextChannel,
        user: discord.Member | None,
        period: str | None,
        resume: bool,
    ) -> None:
        if not await safe_defer(ctx):
            return

        if str(ctx.author.id) != (self.bot.config.bot_owner_id or ""):
            lang = i18n.of(self.bot, ctx)
            denied = embeds.error(lang=lang)
            denied.description = T(lang, "permission_denied")
            await try_message(ctx.edit(embed=denied), "send permission notice")
            return

        if resume:
            if period:
                await ephemeral_notice(ctx, T(i18n.of(self.bot, ctx), "period_or_continue"))
                return
            await importer.continue_period(self.bot, channel, ctx)
            return

        if period:
            lang = i18n.of(self.bot, ctx)
            try:
                span = parse_period(period, self.bot.config.display_timezone, lang=lang)
            except PeriodError as exc:
                await ephemeral_notice(ctx, T(lang, "period_error", error=exc, help=PERIOD_HELP[lang]))
                return
            await importer.import_period(self.bot, channel, span, ctx)
            return

        user_id = user.id if user else None
        await importer.run_import(self.bot, channel, user_id=user_id, ctx=ctx)

    @discord.slash_command(
        name="language", description="Set the language the bot answers in on this server."
    )
    @discord.option(
        "language",
        str,
        description="Output language for this server.",
        choices=[
            discord.OptionChoice(name, value) for value, name in i18n.LANGUAGES.items()
        ],
    )
    async def set_language(
        self, ctx: discord.ApplicationContext, language: str
    ) -> None:
        if not await safe_defer(ctx, ephemeral=True):
            return
        lang = i18n.of(self.bot, ctx)
        # Same rule as /import: only the bot owner may change it.
        if str(ctx.author.id) != (self.bot.config.bot_owner_id or ""):
            denied = embeds.error(lang=lang)
            denied.description = T(lang, "permission_denied")
            await try_message(ctx.edit(embed=denied), "send permission notice")
            return
        if ctx.guild is None:
            await try_message(ctx.edit(content=T(lang, "server_only")), "send server-only notice")
            return
        language = i18n.normalize(language)
        await self.bot.db.set_guild_language(ctx.guild.id, language)
        self.bot.languages[ctx.guild.id] = language
        done = embeds.success(T(language, "language_set_title"), lang=language)
        done.description = T(language, "language_set", name=i18n.LANGUAGES[language])
        await try_message(ctx.edit(embed=done), "send language confirmation")
        print(f"{ctx.author.name} sets the language of {ctx.guild.name} to {language}")

    @discord.Cog.listener()
    async def on_unknown_application_command(
        self, interaction: discord.Interaction
    ) -> None:
        # Ack interactions with stale command ids so the user does not see
        # "Application did not respond"; the sync in on_ready cleans them up.
        name = (interaction.data or {}).get("name", "<unknown>")
        print(f"Unknown application command invoked: {name}")
        lang = i18n.language(self.bot, interaction.guild_id)
        await try_message(
            interaction.response.send_message(
                T(lang, "outdated_command"), ephemeral=True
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

        lang = i18n.of(self.bot, ctx)
        failure = embeds.error(lang=lang)
        failure.description = T(lang, "command_error")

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
