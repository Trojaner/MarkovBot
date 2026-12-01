from __future__ import annotations

from typing import TYPE_CHECKING

import discord

from .. import embeds
from ..util import safe_defer, try_message
from . import backfill
from .embedder import get_embedder

if TYPE_CHECKING:
    from ..bot import MarkovBot


class SemanticCog(discord.Cog):
    def __init__(self, bot: "MarkovBot") -> None:
        self.bot = bot

    @discord.slash_command(
        name="embed",
        description="Embed imported messages for semantic features.",
    )
    async def embed(self, ctx: discord.ApplicationContext) -> None:
        if not await safe_defer(ctx):
            return

        if str(ctx.author.id) != (self.bot.config.bot_owner_id or ""):
            denied = embeds.error()
            denied.description = "Permission denied."
            await try_message(ctx.edit(embed=denied), "send permission notice")
            return

        store = self.bot.semantic
        if not store.available and not await store.ensure_schema():
            failure = embeds.error("Semantic features unavailable")
            failure.description = (
                "The database is missing the pgvector extension"
                " (version >= 0.7). Run this as a superuser, then try"
                " again:\n```sql\nCREATE EXTENSION IF NOT EXISTS"
                " vector;\n```\nSee db/migration.sql for the full schema."
            )
            await try_message(
                ctx.edit(embed=failure), "send schema notice"
            )
            return

        embedder = get_embedder(self.bot.config)
        if not await embedder.available():
            failure = embeds.error("Embedding model unavailable")
            failure.description = (
                "The embedding model could not be loaded. Install the"
                " sentence-transformers dependencies and check the"
                " EMBEDDING_MODEL setting (a 384-dimension model is"
                " required); see the logs for details."
            )
            await try_message(
                ctx.edit(embed=failure), "send embedder notice"
            )
            return

        if self.bot.semantic_backfill_running:
            notice = embeds.info()
            notice.description = (
                "An embedding backfill is already running."
            )
            await try_message(
                ctx.edit(embed=notice), "send 'already embedding' notice"
            )
            return

        await backfill.run_backfill(self.bot, ctx)
