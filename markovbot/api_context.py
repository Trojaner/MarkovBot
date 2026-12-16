"""Stand-ins for the server, members, channels and messages an API command
works with, built from what the API client knows about them.

Commands run through the HTTP API work on markovbot's stored data for any
server ID, whether or not the bot is a member there: what the bot cannot
look up itself (names, avatars, channel names, the message to reply to)
comes from the client or, for people, from the stored profiles. Where the
bot does see the server, its own view fills in what the client did not
send.
"""

from __future__ import annotations

import re
from datetime import timezone
from typing import TYPE_CHECKING, Any, AsyncIterator

import aiohttp
import discord

from . import people

if TYPE_CHECKING:
    from .bot import MarkovBot

MAX_MEMBERS = 10_000
MAX_CHANNELS = 2_000
MAX_MESSAGES = 50
MAX_AVATAR_BYTES = 8 * 1024 * 1024
# Avatars and icons are read only from Discord's CDN.
_CDN = re.compile(r"^https://(cdn\.discordapp\.com|media\.discordapp\.net)/[\w./-]+(\?[\w=&.-]*)?$")


class ContextError(ValueError):
    pass


class _Missing(discord.NotFound):
    """discord.NotFound without an HTTP response, for lookups the context
    cannot answer; commands already handle NotFound and HTTPException."""

    def __init__(self, what: str) -> None:
        Exception.__init__(self, what)
        self.status = 404
        self.code = 0
        self.text = what
        self.response = None


def _snowflake(value: Any, name: str) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise ContextError(f"{name} must be a snowflake") from None
    if isinstance(value, bool) or not 0 < number < 2**63:
        raise ContextError(f"{name} must be a snowflake")
    return number


def _text(value: Any, name: str, limit: int = 200, required: bool = True) -> str | None:
    if value is None and not required:
        return None
    if not isinstance(value, str) or len(value) > limit:
        raise ContextError(f"{name} must be a string of at most {limit} characters")
    return value


class Asset:
    """An image on Discord's CDN, with the parts of discord.Asset commands use."""

    def __init__(self, url: str) -> None:
        if not _CDN.match(url):
            raise ContextError("avatar and icon URLs must be on Discord's CDN")
        self.url = url

    def __str__(self) -> str:
        return self.url

    def _query(self, **values: Any) -> "Asset":
        base, _, query = self.url.partition("?")
        params = dict(p.split("=", 1) for p in query.split("&") if "=" in p)
        params.update({k: str(v) for k, v in values.items()})
        return Asset(base + "?" + "&".join(f"{k}={v}" for k, v in params.items()))

    def with_size(self, size: int) -> "Asset":
        return self._query(size=size)

    def with_format(self, format: str) -> "Asset":
        base, _, query = self.url.partition("?")
        base = re.sub(r"\.(png|jpe?g|webp|gif)$", f".{format}", base)
        return Asset(base + (f"?{query}" if query else ""))

    def with_static_format(self, format: str) -> "Asset":
        return self.with_format(format)

    async def read(self) -> bytes:
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(self.url, timeout=aiohttp.ClientTimeout(total=15)) as response:
                    if response.status != 200:
                        raise _Missing(f"avatar answered {response.status}")
                    data = await response.content.read(MAX_AVATAR_BYTES + 1)
        except aiohttp.ClientError as exc:
            raise _Missing(f"avatar unavailable: {exc}") from None
        if len(data) > MAX_AVATAR_BYTES:
            raise _Missing("avatar too large")
        return data


class Member:
    """A server member as the client sees them (server nickname and avatar)."""

    system = False

    def __init__(self, guild: "Guild", data: dict) -> None:
        self.guild = guild
        self.bot = data.get("bot") is True
        self.discriminator = _text(data.get("discriminator"), "member discriminator", 8, required=False) or "0"
        self.id = _snowflake(data.get("id"), "member id")
        self.name = _text(data.get("name"), "member name", 64) or str(self.id)
        self.global_name = _text(data.get("global_name"), "member global_name", 64, required=False)
        self.nick = _text(data.get("nick"), "member nick", 64, required=False)
        self.display_name = self.nick or self.global_name or self.name
        avatar = _text(data.get("avatar_url"), "member avatar_url", 512, required=False)
        self.display_avatar = Asset(avatar) if avatar else Asset(
            f"https://cdn.discordapp.com/embed/avatars/{(self.id >> 22) % 6}.png"
        )
        self.avatar = self.display_avatar
        self.mention = f"<@{self.id}>"

    def __str__(self) -> str:
        return self.name

    def __eq__(self, other: object) -> bool:
        return getattr(other, "id", None) == self.id

    def __hash__(self) -> int:
        return hash(self.id)


class Message:
    def __init__(self, channel: "Channel", data: dict) -> None:
        self.id = _snowflake(data.get("id"), "message id")
        self.channel = channel
        self.guild = channel.guild
        self.content = _text(data.get("content"), "message content", 4000) or ""
        author_id = _snowflake(data.get("author_id"), "message author_id")
        self.author = channel.guild.get_member(author_id) or Member(channel.guild, {"id": author_id, "name": str(author_id)})
        self.created_at = discord.utils.snowflake_time(self.id).replace(tzinfo=timezone.utc)
        self.jump_url = f"https://discord.com/channels/{channel.guild.id}/{channel.id}/{self.id}"


class Channel:
    """A text channel as the client sees it. Reads the bot can do itself
    (history, fetching a message) go to the bot's channel when it sees it;
    otherwise they answer from the messages the client sent."""

    def __init__(self, guild: "Guild", data: dict, real: Any = None) -> None:
        self.guild = guild
        self.id = _snowflake(data.get("id"), "channel id")
        self.name = _text(data.get("name"), "channel name", 100) or str(self.id)
        self.type = discord.ChannelType.text
        self.mention = f"<#{self.id}>"
        self.jump_url = f"https://discord.com/channels/{guild.id}/{self.id}"
        self._real = real
        self._messages: list[Message] = []

    @property  # type: ignore[misc]
    def __class__(self):  # noqa: D105
        # Commands check isinstance(channel, discord.TextChannel).
        return discord.TextChannel

    def __eq__(self, other: object) -> bool:
        return getattr(other, "id", None) == self.id

    def __hash__(self) -> int:
        return hash(self.id)

    async def fetch_message(self, message_id: int) -> Message:
        for message in self._messages:
            if message.id == message_id:
                return message
        if self._real is not None:
            return await self._real.fetch_message(message_id)
        raise _Missing("message not found")

    async def history(self, *args: Any, **kwargs: Any) -> AsyncIterator[Any]:
        if self._real is not None:
            async for message in self._real.history(*args, **kwargs):
                yield message
            return
        limit = kwargs.get("limit", args[0] if args else 100)
        newest = sorted(self._messages, key=lambda m: m.id, reverse=True)
        for message in newest[: limit if limit is not None else None]:
            yield message

    def permissions_for(self, _: Any) -> discord.Permissions:
        return discord.Permissions.none()


class Guild:
    def __init__(self, bot: "MarkovBot", data: dict) -> None:
        self.id = _snowflake(data.get("id"), "guild id")
        self.name = _text(data.get("name"), "guild name", 100) or str(self.id)
        icon = _text(data.get("icon_url"), "guild icon_url", 512, required=False)
        self.icon = Asset(icon) if icon else None
        self.me = None
        self._real = bot.get_guild(self.id)
        self._bot = bot
        self._members: dict[int, Member] = {}
        self._channels: dict[int, Channel] = {}

    def __eq__(self, other: object) -> bool:
        return getattr(other, "id", None) == self.id

    def __hash__(self) -> int:
        return hash(self.id)

    def get_member(self, user_id: int) -> Member | None:
        found = self._members.get(user_id)
        if found is None and self._real is not None:
            found = self._real.get_member(user_id)
        if found is None:
            found = people.stored(self._bot, self, user_id)
        return found

    async def fetch_member(self, user_id: int) -> Any:
        found = self.get_member(user_id)
        if found is not None:
            return found
        if self._real is not None:
            member = await self._real.fetch_member(user_id)
            await self._bot.profiles.save_objects([member])
            return member
        raise _Missing("member not found")

    def get_channel(self, channel_id: int) -> Channel | None:
        return self._channels.get(channel_id)

    get_thread = get_channel
    get_channel_or_thread = get_channel


def build(bot: "MarkovBot", payload: dict) -> Guild:
    """The server from an API request's ``context``::

        {"guild": {"id", "name", "icon_url"},
         "channels": [{"id", "name"}],
         "members": [{"id", "name", "global_name", "nick", "avatar_url"}],
         "messages": [{"id", "channel_id", "author_id", "content"}]}

    ``members`` may be left out for people whose profile is stored.
    """
    if not isinstance(payload, dict) or not isinstance(payload.get("guild"), dict):
        raise ContextError("context.guild is required")
    lists = {key: payload.get(key) or [] for key in ("channels", "members", "messages")}
    for key, limit in (("channels", MAX_CHANNELS), ("members", MAX_MEMBERS), ("messages", MAX_MESSAGES)):
        if not isinstance(lists[key], list) or len(lists[key]) > limit:
            raise ContextError(f"context.{key} must be a list of at most {limit}")

    guild = Guild(bot, payload["guild"])
    for data in lists["members"]:
        if not isinstance(data, dict):
            raise ContextError("context.members must hold objects")
        member = Member(guild, data)
        guild._members[member.id] = member
    for data in lists["channels"]:
        if not isinstance(data, dict):
            raise ContextError("context.channels must hold objects")
        channel_id = _snowflake(data.get("id"), "channel id")
        real = bot.get_channel(channel_id) if guild._real is not None else None
        guild._channels[channel_id] = Channel(guild, data, real if isinstance(real, discord.TextChannel) else None)
    for data in lists["messages"]:
        if not isinstance(data, dict):
            raise ContextError("context.messages must hold objects")
        channel = guild.get_channel(_snowflake(data.get("channel_id"), "message channel_id"))
        if channel is None:
            raise ContextError("context.messages must be in context.channels")
        channel._messages.append(Message(channel, data))
    return guild
