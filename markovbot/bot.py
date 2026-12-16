import asyncio

import aiohttp
import discord
import numpy as np

from . import importer, semantic
from .games import GuessCog
from .insights.commands import InsightsCog
from .live import LiveCog
from .markov.commands import MarkovCog
from .config import Config
from .db import Database
from .expressions import Expressions, run_images
from .mirror import Mirror
from .profiles import Profiles, run_avatars
from .semantic import backfill as semantic_backfill
from .semantic import userstats
from .semantic.embedder import get_embedder
from .semantic.store import SemanticStore

IMPORT_RESUME_INTERVAL = 300.0
AUTO_EMBED_INITIAL_DELAY = 60.0
AUTO_EMBED_INTERVAL = 900.0


def _proxy_kwargs(config: Config) -> dict:
    if not config.proxy_url:
        return {}

    scheme = config.proxy_url.split("://", 1)[0].lower()
    if scheme.startswith("socks"):
        try:
            from aiohttp_socks import ProxyConnector
        except ImportError:
            raise SystemExit(
                "PROXY_URL uses a SOCKS scheme but the aiohttp-socks"
                " package is not installed. Install it or use an"
                " http:// proxy."
            )
        return {"connector": ProxyConnector.from_url(config.proxy_raw)}

    auth = (
        aiohttp.BasicAuth(*config.proxy_auth) if config.proxy_auth else None
    )
    return {"proxy": config.proxy_url, "proxy_auth": auth}


class MarkovBot(discord.Bot):
    def __init__(self, config: Config) -> None:
        intents = discord.Intents.default()
        intents.message_content = True

        super().__init__(intents=intents, **_proxy_kwargs(config))

        self.config = config
        self.db = Database(config.connection_string)
        self.mirror = Mirror(config, self.db)
        self.profiles = Profiles(self.db)
        self.expressions = Expressions(self.db)
        self.semantic = SemanticStore(self.db, config, self.mirror)
        self._storage_started = False
        self._stale_commands_cleaned = False
        self._import_resumer_started = False
        self.active_imports: set[int] = set()
        self.import_state_ok = False
        self.semantic_backfill_running = False
        self.semantic_backfill_pending = False
        self.languages: dict[int, str] = {}  # guild id -> output language
        self.add_cog(MarkovCog(self))
        self.live = LiveCog(self)
        self.add_cog(self.live)
        self.add_cog(GuessCog(self))
        self.add_cog(InsightsCog(self))
        semantic.setup(self)

    async def _start_storage(self) -> None:
        """Schema check and migration, then the local mirror: load the
        local copy, then keep it synced in the background."""
        await self.semantic.ensure_schema()
        await self.db.migrate(semantic=self.semantic.available)
        try:
            self.languages = await self.db.guild_languages()
        except Exception as exc:  # keep English rather than not starting
            print(f"Could not load server languages: {exc!r}")
        try:
            await self.profiles.load()
        except Exception as exc:  # names are then looked up on Discord
            print(f"Could not load profiles: {exc!r}")
        asyncio.create_task(run_avatars(self))
        try:
            await self.expressions.load()
        except Exception as exc:  # known ones are then written again
            print(f"Could not load emojis and stickers: {exc!r}")
        asyncio.create_task(run_images(self))
        self.mirror.semantic = self.semantic.available
        await self.mirror.start()
        # Synchronously after loading, before buffered live messages can
        # reach the mirror: the gap fill starts from what was stored.
        self.live.start_gap_fill()
        asyncio.create_task(
            self.mirror.run_sync_loop(self.config.mirror_sync_interval)
        )
        asyncio.create_task(userstats.warm_profiles(self))
        asyncio.create_task(self._warm_style())
        if self.config.semantic_auto_embed and self.semantic.available:
            asyncio.create_task(self._auto_embed_loop())

    async def on_ready(self) -> None:
        print(f"Logged in as {self.user} ({self.user.id}).")
        if not self._storage_started:
            self._storage_started = True
            await self._start_storage()
        else:
            await self.live.flush()
            self.live.start_gap_fill()
        if self.latency == self.latency:  # not NaN once a heartbeat was acked
            print(f"Gateway latency: {self.latency * 1000:.0f} ms")

        if not self._stale_commands_cleaned:
            self._stale_commands_cleaned = True
            guild_ids = [guild.id for guild in self.guilds]
            if guild_ids:
                print(
                    "Removing stale guild-scoped commands in"
                    f" {len(guild_ids)} guild(s)..."
                )
                await self.sync_commands(check_guilds=guild_ids)
                print("Stale guild command cleanup finished.")

        if not self._import_resumer_started:
            self._import_resumer_started = True
            self.import_state_ok = await self.db.ensure_import_state_table()
            asyncio.create_task(self._import_resume_loop())
        else:
            asyncio.create_task(self._resume_pending_imports())

    async def _warm_style(self) -> None:
        """Train the /whosaidit and /altdetector style models ahead of
        the first command; commands also start a build when needed."""
        if not self.semantic.available:
            return
        await self.mirror.embeddings_ready.wait()
        # Every server in the mirror, not just self.guilds: servers fed
        # through the ingestion API can run commands without the bot.
        guild_ids = np.unique(self.mirror.snapshot().guild_id)
        await self.semantic.warm_style([int(g) for g in guild_ids])

    async def _auto_embed_loop(self) -> None:
        await asyncio.sleep(AUTO_EMBED_INITIAL_DELAY)
        while not self.is_closed():
            try:
                if not self.semantic.available:
                    await self.semantic.ensure_schema(verbose=False)
                if (
                    self.semantic.available
                    and self.mirror.embeddings_ready.is_set()
                    and not self.semantic_backfill_running
                    and semantic_backfill.has_unprocessed(self)
                    and await get_embedder(self.config).available()
                ):
                    semantic_backfill.kick(self)
            except Exception as exc:
                print(f"Auto-embed check failed: {exc}")
            await asyncio.sleep(AUTO_EMBED_INTERVAL)

    async def _import_resume_loop(self) -> None:
        while not self.is_closed():
            try:
                if not self.import_state_ok:
                    self.import_state_ok = (
                        await self.db.ensure_import_state_table(verbose=False)
                    )
                    if self.import_state_ok:
                        print(
                            "pending_imports table is now usable;"
                            " import auto-resume enabled."
                        )
                await self._resume_pending_imports()
            except Exception as exc:
                print(f"Import resume check failed: {exc}")
            await asyncio.sleep(IMPORT_RESUME_INTERVAL)

    async def _resume_pending_imports(self) -> None:
        for channel_id, after_id, until_id, label in await self.db.list_rereads():
            if channel_id in self.active_imports:
                continue
            channel = self.get_channel(channel_id)
            if not isinstance(channel, discord.TextChannel):
                print(f"Stopping the re-read of unavailable channel {channel_id}.")
                await self.db.stop_reread(channel_id)
                continue
            print(f"Resuming the re-read of #{channel.name}.")
            asyncio.create_task(
                importer.run_import(self, channel, after_id=after_id, until_id=until_id, label=label)
            )
        if not self.import_state_ok:
            return
        for channel_id, user_id in await self.db.list_pending_imports():
            if channel_id in self.active_imports:
                continue
            channel = self.get_channel(channel_id)
            if not isinstance(channel, discord.TextChannel):
                print(
                    f"Dropping pending import for unavailable channel"
                    f" {channel_id}."
                )
                await self.db.remove_pending_import(channel_id)
                continue
            print(f"Resuming interrupted import for #{channel.name}.")
            asyncio.create_task(importer.run_import(self, channel, user_id))

    async def on_guild_join(self, guild: discord.Guild) -> None:
        await self.sync_commands(check_guilds=[guild.id])

    async def on_interaction(self, interaction: discord.Interaction) -> None:
        name = (interaction.data or {}).get("name", "<n/a>")
        print(f"Interaction received: type={interaction.type.name}, name={name}")
        await self.process_application_commands(interaction)

    async def close(self) -> None:
        await self.db.close()
        self.mirror.close()
        await super().close()
