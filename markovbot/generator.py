from __future__ import annotations

import asyncio
import random
import re
import time
from typing import TYPE_CHECKING

import discord
import stopwordsiso

from .markov import MarkovChain
from .util import try_message

if TYPE_CHECKING:
    from .bot import MarkovBot

COMMAND_PREFIXES = ("!", "?", "-", "+", "#", "$", "%", "&")
MIN_TEXT_LENGTH = 32
MAX_TEXT_LENGTH = 2000
MAX_GENERATED_TOKENS = 400
GENERATION_ATTEMPTS = 8
SENTENCE_END = (".", "!", "?")
WEBHOOK_NAME = "Markov Bot"

CACHE_TTL_SECONDS = 300
_chain_cache: dict[tuple, tuple[float, MarkovChain, int]] = {}

_whitespace = re.compile(r"\s{2,}")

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


def load_stopwords(languages: tuple[str, ...]) -> set[str]:
    codes = set()
    for language in languages or ("en",):
        code = language.strip().lower()
        code = _ISO3_TO_ISO1.get(code, code)
        if stopwordsiso.has_lang(code):
            codes.add(code)
    if not codes:
        return set()
    return set(stopwordsiso.stopwords(codes))


def normalize(text: str) -> str:
    return _whitespace.sub(" ", text or "").strip()


def _looks_like_command(text: str) -> bool:
    first_word = text.split(" ", 1)[0]
    return any(
        text.startswith(prefix) and len(first_word) > len(prefix)
        for prefix in COMMAND_PREFIXES
    )


def _usable(content: str) -> str | None:
    if "https://" in content or "http://" in content or "```" in content:
        return None
    normalized = normalize(content)
    if not normalized or len(normalized.split(" ")) <= 2:
        return None
    if _looks_like_command(normalized):
        return None
    return normalized


def invalidate_cache() -> None:
    _chain_cache.clear()


async def build_chain(
    bot: "MarkovBot",
    ctx: discord.ApplicationContext,
    user_id: int | None = None,
    limit: int | None = None,
) -> tuple[MarkovChain, int] | None:
    """Build (or reuse) a chain for the guild/user. Returns (chain, message
    count) or None after replying with an error."""
    guild = ctx.guild
    assert guild is not None

    cache_key = (guild.id, user_id, limit)
    cached = _chain_cache.get(cache_key)
    if cached and cached[0] > time.monotonic():
        return cached[1], cached[2]

    contents = await bot.db.fetch_contents(guild.id, user_id)
    messages = [usable for content in contents if (usable := _usable(content))]

    if not messages:
        await try_message(
            ctx.followup.send(
                "No messages found. Import messages first.", ephemeral=True
            ),
            "send 'no messages found' notice",
        )
        return None

    if limit and limit > 0:
        messages = messages[:limit]

    stopwords = load_stopwords(bot.config.tokenizer_languages)

    def build() -> MarkovChain:
        chain = MarkovChain(
            min_order=2,
            max_order=4,
            stopwords=stopwords,
            token_pattern=bot.config.tokenizer_pattern,
        )
        for message in messages:
            chain.add_to_corpus(message)
        return chain

    chain = await asyncio.to_thread(build)
    _chain_cache[cache_key] = (
        time.monotonic() + CACHE_TTL_SECONDS,
        chain,
        len(messages),
    )
    return chain, len(messages)


def generate_message(
    chain: MarkovChain, seed_tokens: list[str] | None, rng=random
) -> str | None:
    """Walk the chain until a natural stop, rejecting candidates that replay
    the corpus and retrying with shorter context lengths as needed."""
    seed_text = " ".join(seed_tokens) if seed_tokens else None
    best: str | None = None

    for max_order in range(chain.max_order, chain.min_order - 1, -1):
        for _ in range(GENERATION_ATTEMPTS):
            tokens = list(seed_tokens) if seed_tokens else chain.random_start(rng)
            if not tokens:
                return best

            text = " ".join(tokens)
            for _ in range(MAX_GENERATED_TOKENS):
                next_token = chain.next_token(
                    tokens,
                    avoid_eos=len(text) < MIN_TEXT_LENGTH,
                    rng=rng,
                    max_order=max_order,
                )
                if next_token is None:
                    break
                tokens.append(next_token)
                text = " ".join(tokens)
                if len(text) >= MAX_TEXT_LENGTH:
                    break
                if len(text) >= MIN_TEXT_LENGTH and next_token.endswith(
                    SENTENCE_END
                ):
                    break

            text = normalize(text)[:MAX_TEXT_LENGTH]
            if not text or text == seed_text:
                continue
            if chain.overlaps_corpus(text, max_order=max_order):
                continue
            if len(text) >= MIN_TEXT_LENGTH:
                return text
            if best is None or len(text) > len(best):
                best = text

    return best


async def _get_webhook(channel: discord.TextChannel) -> discord.Webhook:
    for webhook in await channel.webhooks():
        if webhook.name == WEBHOOK_NAME and webhook.token:
            return webhook
    return await channel.create_webhook(
        name=WEBHOOK_NAME, reason="Markov user impersonation"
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

    webhook = await _get_webhook(channel)

    print(
        f"{ctx.author.name} impersonates {member.display_name if member else '<hive>'}"
        f" in {channel.name} with query {query or '<none>'}"
    )

    await try_message(ctx.delete(), "delete deferred reply")

    if member is not None:
        try:
            await webhook.send(
                content=text,
                username=member.display_name,
                avatar_url=member.display_avatar.url,
            )
        except discord.HTTPException as exc:
            if "USERNAME_INVALID" in str(exc) or exc.code == 50035:
                await webhook.send(
                    content=text,
                    username=member.name,
                    avatar_url=member.display_avatar.url,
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
            content=text,
            username=f"{guild.name} Hive Mind",
            avatar_url=avatar_url,
        )


async def generate_stats(
    bot: "MarkovBot",
    ctx: discord.ApplicationContext,
    member: discord.Member,
    query: str | None = None,
) -> None:
    channel = _require_text_channel(ctx)
    if channel is None:
        await try_message(
            ctx.followup.send("Cannot run command here.", ephemeral=True),
            "send 'cannot run here' notice",
        )
        return

    result = await build_chain(bot, ctx, user_id=member.id)
    if result is None:
        return
    chain, message_count = result

    embed = discord.Embed(title=member.display_name)
    embed.set_thumbnail(url=member.display_avatar.url)

    if query:
        needle = query.split(" ")[0]
        pairs = chain.top_ngram_frequency(10, needle)
    else:
        pairs = chain.top_ngram_frequency(10)

    for ngram, frequency in pairs:
        if not ngram:
            continue
        share = frequency / message_count * 100
        embed.add_field(
            name=ngram, value=f"{frequency} ({share:.2f}%)", inline=True
        )

    if not query:
        embed.add_field(
            name="Total parsable messages", value=str(message_count), inline=False
        )

    await try_message(ctx.edit(embed=embed), "update stats message")
