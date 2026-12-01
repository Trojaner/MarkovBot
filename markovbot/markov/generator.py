from __future__ import annotations

import asyncio
import functools
import re
import time
from collections import OrderedDict
from typing import TYPE_CHECKING

import discord
import numpy as np
import stopwordsiso

from ..util import normalize, try_message

if TYPE_CHECKING:
    from .._native import Chain
    from ..bot import MarkovBot

MIN_TEXT_LENGTH = 32
MAX_TEXT_LENGTH = 2000
MAX_GENERATED_TOKENS = 400
GENERATION_ATTEMPTS = 8
WEBHOOK_NAME = "Markov Bot"
REPLY_PREVIEW_LENGTH = 100
MIN_ORDER = 2
MAX_ORDER = 4

_message_reference = re.compile(
    r"(?:https?://(?:\w+\.)?discord(?:app)?\.com"
    r"/channels/(?:\d+|@me)/(\d+)/)?(\d+)/?$"
)

# Building a chain natively takes milliseconds, so the cache only spares
# repeated commands; it is small and short-lived to bound memory.
CACHE_TTL_SECONDS = 300
CACHE_MAX_CHAINS = 8
_chain_cache: "OrderedDict[tuple, tuple[float, Chain, int]]" = OrderedDict()

# TOKENIZER_LANGUAGE accepts both ISO 639-3 and ISO 639-1 codes;
# stopwordsiso wants ISO 639-1.
_ISO3_TO_ISO1 = {
    "eng": "en", "tur": "tr", "deu": "de", "ger": "de", "fra": "fr",
    "fre": "fr", "spa": "es", "ita": "it", "rus": "ru", "nld": "nl",
    "dut": "nl", "por": "pt", "pol": "pl", "swe": "sv", "ara": "ar",
    "jpn": "ja", "kor": "ko", "zho": "zh", "chi": "zh", "hin": "hi",
    "fin": "fi", "dan": "da", "nor": "no", "ell": "el", "gre": "el",
    "ces": "cs", "cze": "cs", "ukr": "uk", "ron": "ro", "rum": "ro",
    "hun": "hu", "ind": "id", "vie": "vi", "tha": "th", "heb": "he",
}


@functools.lru_cache(maxsize=8)
def load_stopwords(languages: tuple[str, ...]) -> frozenset[str]:
    codes = set()
    for language in languages or ("en",):
        code = language.strip().lower()
        code = _ISO3_TO_ISO1.get(code, code)
        if stopwordsiso.has_lang(code):
            codes.add(code)
    if not codes:
        return frozenset()
    return frozenset(stopwordsiso.stopwords(codes))


def invalidate_cache() -> None:
    _chain_cache.clear()


async def build_chain(
    bot: "MarkovBot",
    ctx: discord.ApplicationContext,
    user_id: int | None = None,
    limit: int | None = None,
) -> "tuple[Chain, int] | None":
    """Build (or reuse) a chain for the guild/user from the local mirror.
    Returns (chain, usable message count) or None after replying with an
    error. Duplicates found by the embedding backfill are left out so
    repeated spam does not dominate; ``limit`` takes a random subset."""
    guild = ctx.guild
    assert guild is not None

    mirror = bot.mirror
    if not mirror.messages_ready.is_set():
        progress = f" ({mirror.progress})" if mirror.progress else ""
        await try_message(
            ctx.followup.send(
                f"The message cache is still loading{progress} -"
                " try again in a minute.",
                ephemeral=True,
            ),
            "send 'cache loading' notice",
        )
        return None

    now = time.monotonic()
    cache_key = (guild.id, user_id, limit)
    cached = _chain_cache.get(cache_key)
    if cached and cached[0] > now:
        _chain_cache.move_to_end(cache_key)
        return cached[1], cached[2]

    snap = mirror.snapshot()

    def build():
        mask = (snap.guild_id == guild.id) & snap.usable & ~snap.duplicate
        if user_id is not None:
            mask &= snap.user_id == user_id
        rows = np.flatnonzero(mask)
        if limit and limit > 0 and len(rows) > limit:
            rows = np.random.default_rng().choice(rows, limit, replace=False)
        if len(rows) == 0:
            return None, 0
        chain = mirror.corpus.build_chain(
            rows.astype(np.uint32).tolist(),
            min_order=MIN_ORDER,
            max_order=MAX_ORDER,
        )
        return chain, len(rows)

    chain, count = await asyncio.to_thread(build)
    if chain is None:
        await try_message(
            ctx.followup.send(
                "No messages found. Import messages first.", ephemeral=True
            ),
            "send 'no messages found' notice",
        )
        return None

    _chain_cache[cache_key] = (now + CACHE_TTL_SECONDS, chain, count)
    while len(_chain_cache) > CACHE_MAX_CHAINS:
        _chain_cache.popitem(last=False)
    return chain, count


def generate_message(chain: "Chain", seed_tokens: list[str] | None) -> str | None:
    """Walk the chain until a natural stop, rejecting candidates that replay
    the corpus and retrying with shorter context lengths as needed."""
    return chain.generate(
        seed_tokens,
        min_length=MIN_TEXT_LENGTH,
        max_length=MAX_TEXT_LENGTH,
        max_tokens=MAX_GENERATED_TOKENS,
        attempts=GENERATION_ATTEMPTS,
    )


async def _get_webhook(channel: discord.TextChannel) -> discord.Webhook:
    for webhook in await channel.webhooks():
        if webhook.name == WEBHOOK_NAME and webhook.token:
            return webhook
    return await channel.create_webhook(
        name=WEBHOOK_NAME, reason="Markov user impersonation"
    )


async def resolve_reply_target(
    channel: discord.TextChannel, reference: str | None
) -> discord.Message | str:
    """Find the message to reply to: the given link/ID, or the newest
    message in the channel. Returns an error notice string on failure."""
    if reference is None or not reference.strip():
        async for message in channel.history(limit=1):
            return message
        return "There is no message to reply to in this channel."

    match = _message_reference.match(reference.strip())
    if not match:
        return "That does not look like a message link or ID."

    link_channel_id, message_id = match.groups()
    if link_channel_id and int(link_channel_id) != channel.id:
        return "The message to reply to must be in this channel."

    try:
        return await channel.fetch_message(int(message_id))
    except discord.NotFound:
        return "Message not found in this channel."
    except discord.HTTPException as exc:
        print(f"Could not fetch reply target: {exc}")
        return "Could not fetch that message, please try again."


def _reply_embed(reply_to: discord.Message) -> discord.Embed:
    """Webhooks cannot send native replies, so mimic one: a compact quote
    of the target message with a jump link, PluralKit style."""
    preview = normalize(reply_to.content)
    if len(preview) > REPLY_PREVIEW_LENGTH:
        preview = preview[: REPLY_PREVIEW_LENGTH - 1].rstrip() + "…"
    if not preview:
        preview = "*(no text content)*"

    embed = discord.Embed(
        description=f"**[Reply to:]({reply_to.jump_url})** {preview}"
    )
    embed.set_author(
        name=f"{reply_to.author.display_name} ↩",
        icon_url=reply_to.author.display_avatar.url,
    )
    return embed


async def send_impersonation(
    channel: discord.TextChannel,
    text: str,
    member: discord.Member | None = None,
    reply_to: discord.Message | None = None,
) -> None:
    """Send ``text`` through the impersonation webhook, as ``member`` or as
    the guild hive mind when ``member`` is None. With ``reply_to`` the
    message carries a quote embed linking to the target message."""
    webhook = await _get_webhook(channel)

    kwargs: dict = {"content": text}
    if reply_to is not None:
        kwargs["embed"] = _reply_embed(reply_to)

    if member is not None:
        try:
            await webhook.send(
                username=member.display_name,
                avatar_url=member.display_avatar.url,
                **kwargs,
            )
        except discord.HTTPException as exc:
            if "USERNAME_INVALID" in str(exc) or exc.code == 50035:
                await webhook.send(
                    username=member.name,
                    avatar_url=member.display_avatar.url,
                    **kwargs,
                )
            else:
                raise
    else:
        guild = channel.guild
        bot_member = guild.me
        avatar_url = (
            guild.icon.with_format("png").url
            if guild.icon
            else bot_member.display_avatar.url
        )
        await webhook.send(
            username=f"{guild.name} Hive Mind",
            avatar_url=avatar_url,
            **kwargs,
        )


def _require_text_channel(
    ctx: discord.ApplicationContext,
) -> discord.TextChannel | None:
    channel = ctx.channel
    if isinstance(channel, discord.TextChannel):
        return channel
    return None


async def impersonate(
    bot: "MarkovBot",
    ctx: discord.ApplicationContext,
    member: discord.Member | None = None,
    query: str | None = None,
    limit: int | None = None,
    reply_to: discord.Message | None = None,
) -> None:
    channel = _require_text_channel(ctx)
    if channel is None:
        await try_message(
            ctx.followup.send("Cannot run command here.", ephemeral=True),
            "send 'cannot run here' notice",
        )
        return

    result = await build_chain(
        bot, ctx, user_id=member.id if member else None, limit=limit
    )
    if result is None:
        return
    chain, _ = result

    seed_tokens = normalize(query).split(" ") if query and query.strip() else None
    text = await asyncio.to_thread(generate_message, chain, seed_tokens)

    if not text:
        await try_message(
            ctx.followup.send(
                "Failed to generate message. Try a different query.",
                ephemeral=True,
            ),
            "send 'failed to generate' notice",
        )
        return

    print(
        f"{ctx.author.name} impersonates {member.display_name if member else '<hive>'}"
        f" in {channel.name} with query {query or '<none>'}"
        + (f" replying to message {reply_to.id}" if reply_to else "")
    )

    await try_message(ctx.delete(), "delete deferred reply")

    await send_impersonation(channel, text, member=member, reply_to=reply_to)
