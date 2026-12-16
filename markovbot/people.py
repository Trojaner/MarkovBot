"""Who a user id is in a server, for the names and avatars on cards.

The bot runs without the members intent, so its member cache stays
empty and every name used to cost a REST call per person, which Discord
serves one at a time per server (about 0.3 s each), and avatars looked
everyone up again. Here a command's people are looked up together: the
server's members in one gateway request by user id (up to 100, no
intent needed), the rest (people who left) as users in parallel. Results
and avatar images are kept for a while, so the next command showing the
same people needs no requests.

People the gateway does not know (they left, or the bot is not in the
server) come from the stored profiles, and Discord is only asked about
those never seen. Avatar images come from the stored ones
(``profiles``)."""

from __future__ import annotations

import asyncio
import re
import time
from collections import OrderedDict
from typing import TYPE_CHECKING, Any

import discord

from . import profiles

if TYPE_CHECKING:
    from .bot import MarkovBot

TTL = 600.0  # seconds a lookup or an avatar is reused
GATEWAY_TIMEOUT = 8.0
MAX_ENTRIES = 4096
MAX_AVATARS = 512
_AVATAR = re.compile(r"/(?:guilds/(\d+)/users/(\d+)/avatars|avatars/(\d+))/(\w+)\.\w+")

_found: OrderedDict[tuple[int, int], tuple[float, Any]] = OrderedDict()
_avatars: OrderedDict[str, tuple[float, bytes]] = OrderedDict()


def _remember(cache: OrderedDict, key, value, limit: int) -> None:
    cache[key] = (time.monotonic() + TTL, value)
    cache.move_to_end(key)
    while len(cache) > limit:
        cache.popitem(last=False)


def _recall(cache: OrderedDict, key):
    """(hit, value) for a key still within its TTL."""
    entry = cache.get(key)
    if entry is None or entry[0] < time.monotonic():
        return False, None
    return True, entry[1]


def _gateway_guild(guild: Any) -> discord.Guild | None:
    """The bot's own guild object behind ``guild`` (API servers wrap it),
    when the bot is a member there."""
    if isinstance(guild, discord.Guild):
        return guild
    real = getattr(guild, "_real", None)
    return real if isinstance(real, discord.Guild) else None


async def _members(guild: Any, ids: list[int]) -> dict[int, Any] | None:
    """Members among ``ids``, from one gateway request per 100; None when
    the gateway cannot answer, so the caller falls back to REST."""
    real = _gateway_guild(guild)
    if real is None:
        return {}
    found: dict[int, Any] = {}
    try:
        for start in range(0, len(ids), 100):
            chunk = ids[start:start + 100]
            members = await asyncio.wait_for(
                real.query_members(user_ids=chunk, limit=len(chunk), cache=False), GATEWAY_TIMEOUT
            )
            found.update((m.id, m) for m in members)
    except (asyncio.TimeoutError, discord.ClientException, discord.HTTPException, ValueError):
        return None
    return found


async def _fetch_member(guild: Any, user_id: int) -> Any:
    try:
        return await guild.fetch_member(user_id)
    except Exception:
        return None


async def _user(bot: "MarkovBot", user_id: int) -> Any:
    user = bot.get_user(user_id)
    if user is not None:
        return user
    try:
        return await bot.fetch_user(user_id)
    except Exception:
        return None


def stored(bot: "MarkovBot", guild: Any, user_id: int) -> Any:
    """Someone as their stored profile describes them, or None."""
    from .api_context import Member

    known = getattr(bot, "profiles", None)
    data = known.get(guild.id, user_id) if known is not None else None
    return Member(guild, data) if data else None


async def lookup_many(bot: "MarkovBot", guild: Any, user_ids) -> dict[int, Any]:
    """The member, else the user, for each id; None for ids Discord does
    not know."""
    ids = list(dict.fromkeys(int(u) for u in user_ids))
    out: dict[int, Any] = {}
    missing: list[int] = []
    for user_id in ids:
        # Members the request brought along (an API command's context)
        # are the freshest; then what earlier lookups found.
        member = guild.get_member(user_id)
        if member is not None:
            out[user_id] = member
            continue
        hit, value = _recall(_found, (guild.id, user_id))
        if hit:
            out[user_id] = value
        else:
            missing.append(user_id)
    if not missing:
        return out

    members = await _members(guild, missing)
    unanswered = members is None
    members = members or {}
    known = {u: stored(bot, guild, u) for u in missing if u not in members}
    left = [u for u, who in known.items() if who is None]
    if unanswered:
        fetched = await asyncio.gather(*(_fetch_member(guild, u) for u in left))
        members = {u: m for u, m in zip(left, fetched) if m is not None}
        left = [u for u in left if u not in members]
    users = await asyncio.gather(*(_user(bot, u) for u in left))
    if getattr(bot, "profiles", None) is not None:
        await bot.profiles.save_objects([*members.values(), *users])
    found = {**known, **members, **dict(zip(left, users))}
    for user_id in missing:
        out[user_id] = found.get(user_id)
        _remember(_found, (guild.id, user_id), out[user_id], MAX_ENTRIES)
    return out


async def lookup(bot: "MarkovBot", guild: Any, user_id: int) -> Any:
    return (await lookup_many(bot, guild, [user_id]))[int(user_id)]


async def avatar(bot: "MarkovBot", found: Any) -> bytes | None:
    """The avatar image (the server avatar for members), from the stored
    ones. Discord's default avatars belong to nobody and are only cached."""
    if found is None:
        return None
    try:
        asset = found.display_avatar.with_size(profiles.AVATAR_SIZE)
    except Exception:
        return None
    key = str(getattr(asset, "url", "") or "")
    hit, data = _recall(_avatars, key) if key else (False, None)
    if hit:
        return data
    own = _AVATAR.search(key)
    try:
        if own and getattr(bot, "profiles", None) is not None:
            guild_id, member_id, user_id, image = own.groups()
            data = await profiles.load_avatar(bot, int(member_id or user_id), int(guild_id or 0), image)
        else:
            data = await asset.read()
    except Exception:
        return None
    if key:
        _remember(_avatars, key, data, MAX_AVATARS)
    return data


async def custom_emoji(bot: "MarkovBot", emoji_id: str) -> bytes | None:
    """A custom emoji's image (an animated one's first frame), cached with
    the avatars; None when it is gone."""
    url = f"{discord.Asset.BASE}/emojis/{emoji_id}.png?size=128"
    hit, data = _recall(_avatars, url)
    if hit:
        return data
    try:
        data = await bot.http.get_from_cdn(url)
    except Exception:
        return None
    _remember(_avatars, url, data, MAX_AVATARS)
    return data
