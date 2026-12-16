"""Who people are: usernames, display names, avatars, banners, and what
they changed for a server (nickname, server avatar).

Everything here comes along with something else: message payloads, the
members the ingestion API's client has loaded, reactions, name lookups.
Only an import asks Discord for whole profiles, once per person
(``fetch_details``). All profiles are held in memory, so looking someone
up needs no request, and only changes are written.

Avatar images are downloaded and stored once per image (``run_avatars``)."""

from __future__ import annotations

import asyncio
import base64
import json
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Iterable

import aiohttp
import discord

if TYPE_CHECKING:
    from .bot import MarkovBot

TEXT = {
    "username": 64, "discriminator": 8, "global_name": 64, "nick": 64, "avatar": 64, "banner": 64,
    "bio": 1000, "pronouns": 80,
}
JSON = ("avatar_decoration", "primary_guild", "collectibles", "roles")
USER_FIELDS = (
    "username", "discriminator", "global_name", "avatar", "banner", "accent_color", "bio", "pronouns",
    "bot", "system", "public_flags", "avatar_decoration", "primary_guild", "collectibles",
)
SERVER_FIELDS = (
    "nick", "avatar", "banner", "bio", "pronouns", "avatar_decoration", "roles", "joined_at", "premium_since",
)
# A server profile is kept for people who set one of these.
CUSTOM = ("nick", "avatar", "banner", "bio", "pronouns", "avatar_decoration")
ALIASES = {"avatar_decoration": "avatar_decoration_data"}
MAX_JSON = 4096

REQUEST_INTERVAL = 1.05
AVATAR_SIZE = 256
IMAGE_INTERVAL = 0.25
IMAGE_IDLE = 60.0
IMAGE_RETRY = 900.0  # for images that could not be read
IMAGE_BATCH = 200
MAX_AVATAR_BYTES = 8 * 1024 * 1024
UNREACHABLE = (discord.HTTPException, aiohttp.ClientError, OSError, TimeoutError)


def _pick(value: Any, *names: str) -> dict | None:
    return {name: value.get(name) for name in names} if isinstance(value, dict) else None


def _same_shape(name: str, value: Any) -> Any:
    """What is kept of a nested field, equal whether it came with a
    message or from the client's own stores."""
    if name == "avatar_decoration":
        return _pick(value, "asset", "sku_id")
    if name == "primary_guild":
        found = _pick(value, "identity_guild_id", "identity_enabled", "tag", "badge")
        return found if found and any(found.values()) else None
    if name == "collectibles":
        nameplate = _pick(value.get("nameplate"), "asset", "sku_id", "label", "palette") if isinstance(value, dict) else None
        return {"nameplate": nameplate} if nameplate else None
    return sorted(str(role) for role in value) if isinstance(value, list) else None


def _moment(value: Any) -> str | None:
    try:
        at = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return (at.astimezone(timezone.utc) if at.tzinfo else at.replace(tzinfo=timezone.utc)).isoformat(timespec="seconds")


def _field(name: str, value: Any) -> Any:
    if value is None:
        return None
    if name in ("joined_at", "premium_since"):
        return _moment(value)
    if name in TEXT:
        return (str(value).replace("\0", "")[: TEXT[name]] or None) if isinstance(value, (str, int)) else None
    if name in JSON:
        value = _same_shape(name, value)
        if not value:
            return None
        text = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str).replace("\\u0000", "")
        return text if len(text) <= MAX_JSON else None
    if name in ("bot", "system"):
        return value is True
    limit = 2**31 if name == "accent_color" else 2**63
    return value if isinstance(value, int) and not isinstance(value, bool) and 0 <= value < limit else None


def _fields(raw: dict, names: Iterable[str]) -> dict:
    """The known fields ``raw`` has. One it does not have stays out, so
    that a short payload leaves what a longer one said alone."""
    found = {}
    for name in names:
        key = name if name in raw else ALIASES.get(name)
        if key in raw:
            found[name] = _field(name, raw[key])
    return found


def _id(value: Any) -> int | None:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number if 0 < number < 2**63 else None


def user_of(raw: Any) -> dict | None:
    """A profile from a user object as Discord sends it."""
    if not isinstance(raw, dict) or not raw.get("username"):
        return None
    user_id = _id(raw.get("id"))
    if user_id is None:
        return None
    # Discord leaves these out when they are false.
    return {"user_id": user_id, **_fields({"bot": False, "system": False, **raw}, USER_FIELDS)}


def member_of(guild_id: int, user_id: Any, raw: Any) -> dict | None:
    """A server profile from a member object as Discord sends it."""
    user_id = _id(user_id)
    if not isinstance(raw, dict) or user_id is None:
        return None
    found = _fields(raw, SERVER_FIELDS)
    return {"guild_id": guild_id, "user_id": user_id, **found} if found else None


def from_message(guild_id: int, raw: dict) -> tuple[list[dict], list[dict]]:
    """The profiles that came with a message: its author, the people it
    mentions and the author of the message it replies to."""
    people = []
    if not raw.get("webhook_id"):
        people.append((raw.get("author"), raw.get("member")))
    mentions = raw.get("mentions")
    for user in mentions if isinstance(mentions, list) else []:
        people.append((user, user.get("member") if isinstance(user, dict) else None))
    replied = raw.get("referenced_message")
    if isinstance(replied, dict) and not replied.get("webhook_id"):
        people.append((replied.get("author"), None))
    users, members = [], []
    for user, member in people:
        profile = user_of(user)
        if profile is None:
            continue
        users.append(profile)
        found = member_of(guild_id, profile["user_id"], member)
        if found is not None:
            members.append(found)
    return users, members


def from_object(who: Any) -> tuple[dict | None, dict | None]:
    """The profile, and the server profile for a member, of a Pycord user."""
    if not getattr(who, "name", None) or getattr(who, "id", None) is None:
        return None, None
    user = {
        "user_id": who.id,
        "username": who.name,
        "discriminator": str(getattr(who, "discriminator", "") or "") or None,
        "global_name": getattr(who, "global_name", None),
        "bot": bool(getattr(who, "bot", False)),
        "system": bool(getattr(who, "system", False)),
    }
    if isinstance(who, (discord.User, discord.Member, discord.ClientUser)):
        user["avatar"] = who.avatar.key if who.avatar else None
        # Pycord loses the flags of a message's author.
        if who.public_flags.value:
            user["public_flags"] = who.public_flags.value
    if not isinstance(who, discord.Member):
        return user, None
    return user, {
        "guild_id": who.guild.id,
        "user_id": who.id,
        "nick": who.nick,
        "avatar": who.guild_avatar.key if who.guild_avatar else None,
        "joined_at": _moment(who.joined_at.isoformat()) if who.joined_at else None,
    }


class Profiles:
    def __init__(self, db: Any) -> None:
        self._db = db
        self._users: dict[int, dict] = {}
        self._members: dict[tuple[int, int], dict] = {}
        self._lock = asyncio.Lock()
        self.avatars_due = asyncio.Event()

    async def load(self) -> None:
        users, members = await self._db.load_profiles()
        for row in users:
            user_id = int(row["user_id"])
            self._users[user_id] = {"user_id": user_id, **{f: row[f] for f in USER_FIELDS}}
        for row in members:
            key = int(row["guild_id"]), int(row["user_id"])
            self._members[key] = {"guild_id": key[0], "user_id": key[1], **{f: row[f] for f in SERVER_FIELDS}}
        # PostgreSQL writes JSON in its own spacing and key order.
        for row in (*self._users.values(), *self._members.values()):
            for name in JSON:
                if row.get(name) is not None:
                    row[name] = json.dumps(json.loads(row[name]), ensure_ascii=False, sort_keys=True)
        print(f"Profiles: {len(self._users)} people, {len(self._members)} with a server profile.")

    async def save(self, users: Iterable[dict | None], members: Iterable[dict | None] = ()) -> None:
        """Remember these profiles and write the ones that changed."""
        async with self._lock:
            changed_users, changed_members = {}, {}
            for user in users:
                if user is None:
                    continue
                key = user["user_id"]
                known = changed_users.get(key) or self._users.get(key, {})
                if any(known.get(f, ...) != v for f, v in user.items()):
                    changed_users[key] = {**known, **user}
            for member in members:
                if member is None:
                    continue
                key = member["guild_id"], member["user_id"]
                known = changed_members.get(key) or self._members.get(key)
                merged = {**(known or {}), **member}
                if known is None and not any(merged.get(f) for f in CUSTOM):
                    continue
                if merged != known:
                    changed_members[key] = merged
            if not changed_users and not changed_members:
                return
            await self._db.save_profiles(list(changed_users.values()), list(changed_members.values()))
            self._users.update(changed_users)
            for key, member in changed_members.items():
                if any(member.get(f) for f in CUSTOM):
                    self._members[key] = member
                else:
                    self._members.pop(key, None)
            self.avatars_due.set()

    async def try_save(self, users: Iterable[dict | None], members: Iterable[dict | None] = ()) -> None:
        """``save`` for profiles that only came along with something else:
        a failure is reported, and they are written the next time."""
        try:
            await self.save(users, members)
        except Exception as exc:
            print(f"Could not store profiles: {exc!r}")

    async def save_objects(self, people: Iterable[Any]) -> None:
        found = [from_object(who) for who in people if who is not None]
        await self.try_save([user for user, _ in found], [member for _, member in found])

    def user(self, user_id: int) -> dict | None:
        return self._users.get(user_id)

    def get(self, guild_id: int, user_id: int) -> dict | None:
        """Someone as a server shows them, in the shape api_context.Member
        takes; None for people never seen."""
        user = self._users.get(user_id)
        if user is None:
            return None
        member = self._members.get((guild_id, user_id), {})
        if member.get("avatar"):
            avatar = f"{discord.Asset.BASE}/guilds/{guild_id}/users/{user_id}/avatars/{member['avatar']}.png"
        elif user.get("avatar"):
            avatar = f"{discord.Asset.BASE}/avatars/{user_id}/{user['avatar']}.png"
        else:
            avatar = None
        return {
            "id": user_id, "name": user.get("username") or str(user_id), "global_name": user.get("global_name"),
            "nick": member.get("nick"), "avatar_url": avatar and f"{avatar}?size={AVATAR_SIZE}",
            "discriminator": user.get("discriminator"), "bot": bool(user.get("bot")),
        }


async def fetch_details(bot: "MarkovBot", guild: Any, user_ids: Iterable[int], since: datetime | None) -> None:
    """Ask Discord for the whole profile of each person (banner, accent
    colour, what they changed for the server), except for those an import
    already asked about at or after ``since``. A profile that cannot be
    read is left as it is."""
    for user_id in user_ids:
        if since is not None and (at := await bot.db.profile_fetched(user_id)) is not None and at >= since:
            continue
        users, members = [], []
        try:
            await asyncio.sleep(REQUEST_INTERVAL)
            users.append(user_of(await bot.http.get_user(user_id)))
            await asyncio.sleep(REQUEST_INTERVAL)
            members.append(member_of(guild.id, user_id, await bot.http.get_member(guild.id, user_id)))
        except discord.NotFound:
            pass  # a deleted account, or someone who left the server
        except UNREACHABLE as exc:
            print(f"/import: no profile for {user_id}: {exc!r}")
            continue
        await bot.profiles.try_save(users, members)
        if users:
            try:
                await bot.db.mark_profile_fetched(user_id)
            except Exception as exc:
                print(f"/import: could not note that {user_id} was read: {exc!r}")


def data_url(image: bytes | None) -> str | None:
    """An avatar for a client that shows it without asking Discord."""
    if not image:
        return None
    kind = "webp" if image[8:12] == b"WEBP" else "png"
    return f"data:image/{kind};base64,{base64.b64encode(image).decode()}"


def avatar_url(user_id: int, guild_id: int, key: str) -> str:
    place = f"guilds/{guild_id}/users/{user_id}/avatars" if guild_id else f"avatars/{user_id}"
    return f"{discord.Asset.BASE}/{place}/{key}.webp?size={AVATAR_SIZE}"


async def load_avatar(bot: "MarkovBot", user_id: int, guild_id: int, key: str) -> bytes | None:
    """An avatar from the stored ones, downloaded and stored if it is not
    there yet; None when Discord no longer has it."""
    stored, image = await bot.db.avatar(user_id, guild_id, key)
    return image if stored else await _download(bot, user_id, guild_id, key)


async def _download(bot: "MarkovBot", user_id: int, guild_id: int, key: str) -> bytes | None:
    try:
        image = await bot.http.get_from_cdn(avatar_url(user_id, guild_id, key))
    except (discord.NotFound, discord.Forbidden):
        image = None
    if image is not None and len(image) > MAX_AVATAR_BYTES:
        image = None
    await bot.db.save_avatar(user_id, guild_id, key, image)
    return image


async def run_avatars(bot: "MarkovBot") -> None:
    """Store the avatars of known people, a few a second."""

    async def download(user_id: int, guild_id: int, key: str) -> None:
        await _download(bot, user_id, guild_id, key)

    await store_images("Avatars", bot.profiles.avatars_due, bot.db.avatars_to_store, download)


async def store_images(
    what: str,
    wanted: asyncio.Event,
    find: Callable[[int], Awaitable[list[tuple]]],
    download: Callable[..., Awaitable[None]],
) -> None:
    """Download and store what ``find`` says is missing, and look again
    when ``wanted`` is set. Never returns."""
    while True:
        wanted.clear()
        due = []
        try:
            due = await find(IMAGE_BATCH)
            for item in due:
                try:
                    await download(*item)
                except UNREACHABLE as exc:
                    print(f"{what}: {item} could not be read: {exc!r}")
                await asyncio.sleep(IMAGE_INTERVAL)
        except Exception as exc:
            print(f"{what}: stopped for now ({exc!r})")
            due = []
        if len(due) < IMAGE_BATCH:
            await asyncio.sleep(IMAGE_IDLE)
            try:
                await asyncio.wait_for(wanted.wait(), IMAGE_RETRY)
            except asyncio.TimeoutError:
                pass
