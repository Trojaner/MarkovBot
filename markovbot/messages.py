"""What is stored about a message, from a Pycord object or from the JSON
Discord sends (the ingestion API passes that on), and storing it.

Every message is kept, with its ``kind``: written by a person, by a bot
(or webhook), or by Discord itself (joins, pins, boosts). Commands see
people's messages only, see ``mirror.Snapshot.visible``.

``metadata`` is what came with the text: attachments, embeds, stickers,
mentions, the reply target, polls and so on, in Discord's own field
names. Files are never downloaded."""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any, Iterable, NamedTuple, Sequence

from .mirror import BOT, PERSON, SYSTEM

if TYPE_CHECKING:
    from .bot import MarkovBot

# DEFAULT, REPLY and the answers to slash and context menu commands; every
# other type is written by Discord.
WRITTEN_TYPES = frozenset({0, 19, 20, 23})
EPHEMERAL = 1 << 6
MAX_METADATA_BYTES = 64 * 1024
# Messages this young may have been sent while a page was on its way, so a
# page without them says nothing.
DELETION_MARGIN = timedelta(minutes=1)
_DISCORD_EPOCH = datetime(2015, 1, 1, tzinfo=timezone.utc)

_KEPT = (
    "flags", "edited_timestamp", "pinned", "tts", "mention_everyone", "mention_roles",
    "mention_channels", "attachments", "embeds", "components", "poll", "activity", "application_id",
    "call", "role_subscription_data", "purchase_notification", "message_snapshots", "soundboard_sounds",
)
# Attachment links are signed for a day; the signature would make every
# reading of a message look like a change.
_SIGNED = re.compile(r"^(https://(?:cdn\.discordapp\.com|media\.discordapp\.net)/[^?]+)\?.*$")


class MessageRow(NamedTuple):
    message_id: int
    guild_id: int
    user_id: int
    channel_id: int
    content: str
    time: datetime
    type: int = 0
    kind: int = PERSON
    metadata: str | None = None  # JSON; None when it was not collected


def _clean(value: Any) -> Any:
    if isinstance(value, str):
        signed = _SIGNED.match(value)
        # PostgreSQL cannot store NUL characters.
        return (signed.group(1) if signed else value).replace("\0", "")
    if isinstance(value, dict):
        return {str(k).replace("\0", ""): _clean(v) for k, v in value.items() if v is not None}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, (bool, int, float)) or value is None:
        return value
    return str(value)


def _dict(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _list(value: Any) -> list:
    return [v for v in value if isinstance(v, dict)] if isinstance(value, list) else []


def kind_of(raw: dict) -> int:
    author = _dict(raw.get("author"))
    if author.get("system") or raw.get("type", 0) not in WRITTEN_TYPES:
        return SYSTEM
    return BOT if author.get("bot") or raw.get("webhook_id") else PERSON


def metadata_of(raw: dict) -> str:
    """The stored JSON for a message as Discord sends it."""
    found = {key: raw[key] for key in _KEPT if raw.get(key)}
    if raw.get("mentions"):
        found["mentions"] = [str(user.get("id")) for user in _list(raw["mentions"])]
    if raw.get("message_reference"):
        found["reference"] = raw["message_reference"]
    if raw.get("sticker_items"):
        found["stickers"] = raw["sticker_items"]
    if raw.get("reactions"):
        found["reactions"] = [
            {"emoji": r.get("emoji"), "count": r.get("count")} for r in _list(raw["reactions"])
        ]
    interaction = _dict(raw.get("interaction_metadata")) or _dict(raw.get("interaction"))
    if interaction:
        found["interaction"] = {
            "id": interaction.get("id"), "type": interaction.get("type"),
            "name": interaction.get("name") or _dict(raw.get("interaction")).get("name"),
            "user_id": _dict(interaction.get("user")).get("id"),
        }
    thread = _dict(raw.get("thread"))
    if thread:
        found["thread"] = {key: thread.get(key) for key in ("id", "name", "type")}
    if raw.get("webhook_id"):
        # A webhook picks a name for every message, so it has no profile.
        author = _dict(raw.get("author"))
        found["webhook"] = {
            "id": raw["webhook_id"], "name": author.get("username"), "avatar": author.get("avatar"),
        }
    found = _clean(found)
    text = json.dumps(found, ensure_ascii=False)
    while len(text.encode()) > MAX_METADATA_BYTES:
        largest = max(found, key=lambda key: len(json.dumps(found[key])))
        del found[largest]
        found["left_out"] = [*found.get("left_out", []), largest]
        text = json.dumps(found, ensure_ascii=False)
    return text


def _attachment(attachment: Any) -> dict:
    found = {**attachment.to_dict(), "id": str(attachment.id)}
    # Voice messages.
    for key in ("duration_secs", "waveform", "title"):
        if getattr(attachment, key, None) is not None:
            found[key] = getattr(attachment, key)
    return found


def _poll_media(media: Any) -> dict:
    found: dict[str, Any] = {"text": media.text}
    emoji = media.emoji
    if isinstance(emoji, (str, dict)):
        found["emoji"] = {"name": emoji} if isinstance(emoji, str) else emoji
    elif emoji is not None:
        found["emoji"] = {"name": emoji.name}
        if emoji.id:
            found["emoji"] |= {"id": str(emoji.id), "animated": emoji.animated}
    return found


def _poll(poll: Any) -> dict:
    """Pycord 2.8's own ``Poll.to_dict`` raises on a poll with results,
    puts answer ids in tuples and leaves out custom emojis' names."""
    return {
        "question": _poll_media(poll.question),
        "answers": [{"answer_id": a.id, "poll_media": _poll_media(a.media)} for a in poll.answers],
        "expiry": poll._expiry,  # as Discord sent it; ``expiry`` is parsed
        "allow_multiselect": poll.allow_multiselect,
        "layout_type": poll.layout_type.value,
        "results": poll.results and poll.results.to_dict(),
    }


def raw_of(message: Any) -> dict:
    """A Pycord message in the shape Discord sends."""

    def dicts(name: str) -> list[dict]:
        return [item.to_dict() for item in getattr(message, name, None) or []]

    def ids(name: str) -> list[str]:
        return [str(item.id) for item in getattr(message, name, None) or []]

    author = message.author
    kind = getattr(message, "type", None)
    raw: dict[str, Any] = {
        "type": getattr(kind, "value", 0),
        "author": {
            "bot": getattr(author, "bot", False), "system": getattr(author, "system", False),
            "username": getattr(author, "name", None),
            "avatar": getattr(getattr(author, "avatar", None), "key", None),
        },
        "webhook_id": getattr(message, "webhook_id", None) and str(message.webhook_id),
        "flags": getattr(getattr(message, "flags", None), "value", 0),
        "pinned": getattr(message, "pinned", False),
        "tts": getattr(message, "tts", False),
        "mention_everyone": getattr(message, "mention_everyone", False),
        "mentions": [{"id": i} for i in ids("mentions")],
        "mention_roles": list(dict.fromkeys([
            *ids("role_mentions"), *(str(i) for i in getattr(message, "raw_role_mentions", None) or []),
        ])),
        "mention_channels": ids("channel_mentions"),
        "attachments": [_attachment(a) for a in getattr(message, "attachments", None) or []],
        "embeds": dicts("embeds"),
        "components": dicts("components"),
        "sticker_items": [
            {"id": str(s.id), "name": s.name, "format_type": getattr(s.format, "value", None)}
            for s in getattr(message, "stickers", None) or []
        ],
        "reactions": [
            {"emoji": str(r.emoji), "count": getattr(r, "count", None)}
            for r in getattr(message, "reactions", None) or []
        ],
    }
    raw["reactions"] = [
        {"emoji": {"name": r["emoji"]}, "count": r["count"]} for r in raw["reactions"] if r["count"]
    ]
    edited = getattr(message, "edited_at", None)
    if edited:
        raw["edited_timestamp"] = edited.isoformat()
    reference = getattr(message, "reference", None)
    if reference is not None:
        raw["message_reference"] = {
            key: str(value) if key.endswith("_id") else getattr(value, "value", value)
            for key, value in reference.to_dict().items() if value is not None
        }
    poll = getattr(message, "poll", None)
    if poll is not None:
        raw["poll"] = _poll(poll)
    if getattr(message, "application_id", None):
        raw["application_id"] = str(message.application_id)
    interaction = getattr(message, "interaction_metadata", None)
    if interaction is not None:
        raw["interaction_metadata"] = {
            "id": str(interaction.id), "type": getattr(interaction.type, "value", None),
            "user": {"id": str(interaction.user.id)} if getattr(interaction, "user", None) else None,
        }
    snapshots = getattr(message, "snapshots", None) or []
    raw["message_snapshots"] = [
        {"message": {
            "content": s.message.content,
            "attachments": [_attachment(a) for a in s.message.attachments],
            "embeds": [e.to_dict() for e in s.message.embeds],
        }}
        for s in snapshots if getattr(s, "message", None) is not None
    ]
    return raw


def row_of(message: Any) -> MessageRow:
    """The row for a Pycord message in a server."""
    raw = raw_of(message)
    return MessageRow(
        message.id, message.guild.id, message.author.id, message.channel.id, message.content or "",
        message.created_at.replace(tzinfo=None), raw["type"], kind_of(raw), metadata_of(raw),
    )


def snowflake_at(at: datetime) -> int:
    return max((at - _DISCORD_EPOCH) // timedelta(milliseconds=1), 0) << 22


async def store(bot: "MarkovBot", rows: Sequence[MessageRow]) -> int:
    """Write messages to PostgreSQL and the mirror; returns how many were
    new. Known ones get what was missing or changed, and one that was only
    thought to be deleted comes back."""
    if not rows:
        return 0
    await bot.db.insert_messages(rows)
    await bot.expressions.from_messages(rows)
    await bot.mirror.loaded.wait()
    inserted = await bot.mirror.add_messages(rows)
    hidden = bot.mirror.deleted_among(row[0] for row in rows)
    if hidden:
        revived = await bot.db.revive(hidden)
        if revived:
            await bot.mirror.mark_deleted(revived, deleted=False)
    return inserted


async def remove_missing(
    bot: "MarkovBot", channel_id: int, after: int, until: int, present: Iterable[int]
) -> int:
    """Mark the channel's stored messages in (after, until] that Discord no
    longer has as deleted. ``present`` is every message it returned for
    that stretch, so this is only for stretches read without a gap."""
    if until <= after:
        return 0
    missing = bot.mirror.missing(channel_id, after, until, present)
    if missing:
        await bot.db.mark_deleted(missing, inferred=True)
        await bot.mirror.mark_deleted(missing)
        print(f"{len(missing)} stored messages are gone from channel {channel_id}; marked as deleted.")
    return len(missing)
