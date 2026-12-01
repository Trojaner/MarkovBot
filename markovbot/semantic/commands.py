from __future__ import annotations

from typing import TYPE_CHECKING

import discord

from .. import embeds, i18n
from ..i18n import Strings
from ..util import safe_defer, try_message
from . import backfill
from .embedder import get_embedder

if TYPE_CHECKING:
    from ..bot import MarkovBot

T = Strings({
    "permission_denied": ("Permission denied.", "Bu komutu kullanma yetkin yok."),
    "schema_title": (
        "Semantic features unavailable",
        "Anlamsal özellikler kullanılamıyor",
    ),
    "schema": (
        "The database is missing the pgvector extension (version >= 0.7)."
        " Run this as a superuser, then try again:\n```sql\nCREATE EXTENSION"
        " IF NOT EXISTS vector;\n```\nSee db/migration.sql for the full schema.",
        "Veritabanında pgvector eklentisi (sürüm >= 0.7) eksik. Bunu"
        " süper kullanıcı olarak çalıştırıp tekrar dene:\n```sql\nCREATE"
        " EXTENSION IF NOT EXISTS vector;\n```\nŞemanın tamamı için"
        " db/migration.sql dosyasına bak.",
    ),
    "embedder_title": ("Embedding model unavailable", "Gömme modeli kullanılamıyor"),
    "embedder": (
        "The embedding model could not be loaded. Install the"
        " sentence-transformers dependencies and check the EMBEDDING_MODEL"
        " setting (a 384-dimension model is required); see the logs for details.",
        "Gömme modeli yüklenemedi. sentence-transformers bağımlılıklarını"
        " kur ve EMBEDDING_MODEL ayarını kontrol et (384 boyutlu bir model"
        " gerekiyor); ayrıntılar için loglara bak.",
    ),
    "already_running": (
        "An embedding backfill is already running.",
        "Zaten devam eden bir gömme işlemi var.",
    ),
})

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
        lang = i18n.of(self.bot, ctx)

        if str(ctx.author.id) != (self.bot.config.bot_owner_id or ""):
            denied = embeds.error(lang=lang)
            denied.description = T(lang, "permission_denied")
            await try_message(ctx.edit(embed=denied), "send permission notice")
            return

        store = self.bot.semantic
        if not store.available and not await store.ensure_schema():
            failure = embeds.error(T(lang, "schema_title"), lang=lang)
            failure.description = T(lang, "schema")
            await try_message(
                ctx.edit(embed=failure), "send schema notice"
            )
            return

        embedder = get_embedder(self.bot.config)
        if not await embedder.available():
            failure = embeds.error(T(lang, "embedder_title"), lang=lang)
            failure.description = T(lang, "embedder")
            await try_message(
                ctx.edit(embed=failure), "send embedder notice"
            )
            return

        if self.bot.semantic_backfill_running:
            notice = embeds.info(lang=lang)
            notice.description = T(lang, "already_running")
            await try_message(
                ctx.edit(embed=notice), "send 'already embedding' notice"
            )
            return

        await backfill.run_backfill(self.bot, ctx)
