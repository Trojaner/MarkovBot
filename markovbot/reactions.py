"""Who reacted to which message with what, from the importer, the gateway
and the ingestion API.

Discord's message history only carries how many people used each emoji on a
message; who they are takes a request per emoji (per 100 people), which is
what ``fetch`` does for an import."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

import discord

# Seconds between two requests for who reacted.
REQUEST_INTERVAL = 1.05


@dataclass(frozen=True)
class ReactionEvent:
    """A reaction added or removed. A removal without ``user_id`` covers
    everyone, and without ``emoji`` every emoji on the message.

    ``emoji`` is the custom emoji's id, or the character itself."""

    message_id: int
    guild_id: int
    channel_id: int
    user_id: int | None = None
    emoji: str | None = None
    name: str | None = None
    animated: bool = False
    removed: bool = False


def emoji_fields(emoji: Any) -> dict:
    """``emoji``, ``name`` and ``animated`` for one of Pycord's emoji types
    or a plain character."""
    if isinstance(emoji, str):
        return {"emoji": emoji, "name": emoji}
    if emoji.id is None:
        return {"emoji": emoji.name, "name": emoji.name}
    return {
        "emoji": str(emoji.id),
        "name": emoji.name or "",
        "animated": bool(getattr(emoji, "animated", False)),
    }


async def fetch(message: discord.Message) -> list[ReactionEvent]:
    """Everyone (bots aside) who reacted to ``message``, normal and super
    reactions alike."""
    found: dict[tuple[int, str], ReactionEvent] = {}
    for reaction in message.reactions:
        fields = emoji_fields(reaction.emoji)
        details = reaction.count_details
        kinds = []
        if details.normal or not details.burst:
            kinds.append(discord.ReactionType.normal)
        if details.burst:
            kinds.append(discord.ReactionType.burst)
        for kind in kinds:
            await asyncio.sleep(REQUEST_INTERVAL)
            try:
                users = await reaction.users(type=kind).flatten()
            except discord.DiscordServerError:
                raise  # the importer retries these
            except discord.HTTPException as exc:
                # The message or the reaction is gone by now.
                print(f"/import: no reactions for message {message.id}: {exc}")
                continue
            for user in users:
                if user.bot:
                    continue
                found[user.id, fields["emoji"]] = ReactionEvent(
                    message.id, message.guild.id, message.channel.id, user.id, **fields
                )
    return list(found.values())
