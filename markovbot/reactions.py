"""Who reacted to which message with what, from the importer, the gateway
and the ingestion API.

Discord's message history only carries how many people used each emoji on a
message; who they are takes a request per emoji (per 100 people), which is
what ``fetch`` does for an import. When a channel is read again, emojis
whose stored people add up to Discord's count are not asked about."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Collection, NamedTuple, Sequence

import discord

if TYPE_CHECKING:
    from .bot import MarkovBot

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


class ReactionCount(NamedTuple):
    """How many reactions Discord counts for an emoji on a message, normal
    and super ones together."""

    message_id: int
    emoji: str
    count: int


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


async def fetch(
    message: discord.Message, known: Collection[str] = ()
) -> tuple[list[ReactionEvent], list[ReactionCount]]:
    """Everyone (bots aside) who reacted to ``message``, normal and super
    reactions alike, and how many reactions Discord counted. Each emoji
    comes as a removal of what is stored for it, then the people it has
    now. Emojis in ``known`` are left out."""
    events: list[ReactionEvent] = []
    counts: list[ReactionCount] = []
    place = message.id, message.guild.id, message.channel.id
    for reaction in message.reactions:
        fields = emoji_fields(reaction.emoji)
        if fields["emoji"] in known:
            continue
        details = reaction.count_details
        kinds = []
        if details.normal or not details.burst:
            kinds.append(discord.ReactionType.normal)
        if details.burst:
            kinds.append(discord.ReactionType.burst)
        people: dict[int, ReactionEvent] = {}
        try:
            for kind in kinds:
                await asyncio.sleep(REQUEST_INTERVAL)
                for user in await reaction.users(type=kind).flatten():
                    if not user.bot:
                        people[user.id] = ReactionEvent(*place, user.id, **fields)
        except discord.DiscordServerError:
            raise  # the importer retries these
        except discord.HTTPException as exc:
            # The message or the reaction is gone by now.
            print(f"/import: no reactions for message {message.id}: {exc}")
            continue
        events += [ReactionEvent(*place, **fields, removed=True), *people.values()]
        counts.append(ReactionCount(message.id, fields["emoji"], details.normal + details.burst))
    return events, counts


def counts_of(message: discord.Message) -> list[ReactionCount]:
    """What Discord counts on a message it returned."""
    return [
        ReactionCount(message.id, emoji_fields(r.emoji)["emoji"], r.count_details.normal + r.count_details.burst)
        for r in message.reactions
    ]


async def store(
    bot: "MarkovBot", events: Sequence[ReactionEvent], counts: Sequence[ReactionCount] = ()
) -> None:
    """Write reactions, and the custom emojis they were given with."""
    await bot.db.apply_reactions(events, counts)
    await bot.expressions.from_reactions(events)
