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

from .. import i18n
from ..i18n import Strings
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

T = Strings({
    "cache_loading": (
        "The message cache is still loading{progress} - try again in a minute.",
        "Mesaj önbelleği hâlâ yükleniyor{progress}, bir dakika sonra tekrar dene.",
    ),
    "progress_messages": ("messages {done}/{total}", "mesajlar {done}/{total}"),
    "progress_embeddings": ("embeddings {done}/{total}", "vektörler {done}/{total}"),
    "no_messages": (
        "No messages found. Import messages first.",
        "Hiç mesaj bulunamadı. Önce mesajları içe aktarman gerekiyor.",
    ),
    "no_reply_target": (
        "There is no message to reply to in this channel.",
        "Bu kanalda yanıtlanacak bir mesaj yok.",
    ),
    "bad_reference": (
        "That does not look like a message link or ID.",
        "Bu bir mesaj bağlantısına ya da kimliğine benzemiyor.",
    ),
    "other_channel": (
        "The message to reply to must be in this channel.",
        "Yanıtlanacak mesaj bu kanalda olmalı.",
    ),
    "message_not_found": (
        "Message not found in this channel.",
        "Mesaj bu kanalda bulunamadı.",
    ),
    "fetch_failed": (
        "Could not fetch that message, please try again.",
        "Mesaj alınamadı, lütfen tekrar dene.",
    ),
    "no_text": ("*(no text content)*", "*(metin içeriği yok)*"),
    "reply_to": ("Reply to:", "Yanıt:"),
    "hive_name": ("{guild} Hive Mind", "{guild} Kovan Zihni"),
    "cannot_run_here": ("Cannot run command here.", "Bu komut burada kullanılamaz."),
    "generation_failed": (
        "Failed to generate message. Try a different query.",
        "Mesaj üretilemedi. Farklı bir sorgu dene.",
    ),
})

_progress = re.compile(r"(messages|embeddings) (\d+)/(\d+)$")


def loading_progress(lang: str, progress: str) -> str:
    """The mirror's seeding progress (``messages 12/345``) localized."""
    match = _progress.match(progress or "")
    if not match:
        return progress
    kind, done, total = match.groups()
    return T(
        lang,
        f"progress_{kind}",
        done=i18n.num(lang, int(done)),
        total=i18n.num(lang, int(total)),
    )


def cache_loading_notice(lang: str, mirror) -> str:
    progress = loading_progress(lang, mirror.progress)
    return T(lang, "cache_loading", progress=f" ({progress})" if progress else "")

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
    lang = i18n.of(bot, ctx)

    mirror = bot.mirror
    if not mirror.messages_ready.is_set():
        await try_message(
            ctx.followup.send(cache_loading_notice(lang, mirror), ephemeral=True),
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
        mask = (
            (snap.guild_id == guild.id)
            & snap.usable
            & ~snap.duplicate
            & snap.visible(user_id)
        )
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
            ctx.followup.send(T(lang, "no_messages"), ephemeral=True),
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
    from ..api_commands import API_CALL, SendRefused

    if API_CALL.get() is not None:
        raise SendRefused("the impersonation webhook is not available to API commands")
    for webhook in await channel.webhooks():
        if webhook.name == WEBHOOK_NAME and webhook.token:
            return webhook
    return await channel.create_webhook(
        name=WEBHOOK_NAME, reason="Markov user impersonation"
    )


async def resolve_reply_target(
    channel: discord.TextChannel, reference: str | None, lang: str = i18n.DEFAULT
) -> discord.Message | str:
    """Find the message to reply to: the given link/ID, or the newest
    message in the channel. Returns an error notice string on failure."""
    if reference is None or not reference.strip():
        async for message in channel.history(limit=1):
            return message
        return T(lang, "no_reply_target")

    match = _message_reference.match(reference.strip())
    if not match:
        return T(lang, "bad_reference")

    link_channel_id, message_id = match.groups()
    if link_channel_id and int(link_channel_id) != channel.id:
        return T(lang, "other_channel")

    try:
        return await channel.fetch_message(int(message_id))
    except discord.NotFound:
        return T(lang, "message_not_found")
    except discord.HTTPException as exc:
        print(f"Could not fetch reply target: {exc}")
        return T(lang, "fetch_failed")


def _reply_embed(reply_to: discord.Message, lang: str) -> discord.Embed:
    """Webhooks cannot send native replies, so mimic one: a compact quote
    of the target message with a jump link, PluralKit style."""
    preview = normalize(reply_to.content)
    if len(preview) > REPLY_PREVIEW_LENGTH:
        preview = preview[: REPLY_PREVIEW_LENGTH - 1].rstrip() + "…"
    if not preview:
        preview = T(lang, "no_text")

    embed = discord.Embed(
        description=f"**[{T(lang, 'reply_to')}]({reply_to.jump_url})** {preview}"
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
    lang: str = i18n.DEFAULT,
) -> None:
    """Send ``text`` through the impersonation webhook, as ``member`` or as
    the guild hive mind when ``member`` is None. With ``reply_to`` the
    message carries a quote embed linking to the target message.

    For a command run through the HTTP API nothing is sent: the text is
    recorded for the API client, which shows it only on its own screen."""
    from ..api_commands import API_CALL

    capture = getattr(channel, "markov_capture", None) or API_CALL.get()
    if capture is not None:
        hive = None if member is not None else T(lang, "hive_name", guild=channel.guild.name)
        capture.impersonation(text, member, reply_to, hive)
        return

    webhook = await _get_webhook(channel)

    kwargs: dict = {"content": text}
    if reply_to is not None:
        kwargs["embed"] = _reply_embed(reply_to, lang)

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
            username=T(lang, "hive_name", guild=guild.name),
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


REPLY_CONTEXT_MESSAGES = 800
MIN_REPLY_CONTEXT = 60
REPLY_SEED_TRIES = 4
_seed_word = re.compile(r"\w[\w'’-]*\w|\w", re.UNICODE)


def reply_seeds(text: str, stopwords: frozenset[str]) -> list[str]:
    """Distinctive words of the message being answered, longest first
    (length is a cheap proxy for specificity), stopwords and mentions
    left out."""
    words = []
    seen = set()
    for word in _seed_word.findall(re.sub(r"<[@#][!&]?\d+>", " ", text or "")):
        folded = word.casefold()
        if len(word) < 4 or folded in stopwords or folded in seen or word.isdigit():
            continue
        seen.add(folded)
        words.append(word)
    words.sort(key=len, reverse=True)
    return words[:REPLY_SEED_TRIES]


async def reply_context_chain(
    bot: "MarkovBot", guild_id: int, user_id: int, text: str
) -> "Chain | None":
    """A chain from the user's messages closest in meaning to ``text``,
    so a reply stays on the subject it answers; None when semantic data
    is unavailable or the user has too little on it."""
    from ..semantic.embedder import get_embedder

    if not text or not text.strip() or not bot.semantic.ready:
        return None
    embedder = get_embedder(bot.config)
    if not await embedder.available():
        return None
    vector = await embedder.encode_query(text)
    rows = await bot.semantic.user_topic_messages(
        guild_id, user_id, vector, limit=REPLY_CONTEXT_MESSAGES
    )
    from .._native import usable as native_usable

    messages = [u for content, _ in rows if (u := native_usable(content))]
    if len(messages) < MIN_REPLY_CONTEXT:
        return None
    return await asyncio.to_thread(
        bot.mirror.corpus.chain_from_texts,
        messages,
        min_order=MIN_ORDER,
        max_order=MAX_ORDER,
    )


async def impersonate(
    bot: "MarkovBot",
    ctx: discord.ApplicationContext,
    member: discord.Member | None = None,
    query: str | None = None,
    limit: int | None = None,
    reply_to: discord.Message | None = None,
) -> None:
    lang = i18n.of(bot, ctx)
    channel = _require_text_channel(ctx)
    if channel is None:
        await try_message(
            ctx.followup.send(T(lang, "cannot_run_here"), ephemeral=True),
            "send 'cannot run here' notice",
        )
        return

    seed_tokens = normalize(query).split(" ") if query and query.strip() else None
    text = None
    contextual = False
    if reply_to is not None and member is not None:
        context_chain = await reply_context_chain(
            bot, ctx.guild.id, member.id, reply_to.content
        )
        if context_chain is not None:
            seeds = (
                [seed_tokens]
                if seed_tokens
                else [
                    [word]
                    for word in reply_seeds(
                        reply_to.content,
                        load_stopwords(bot.config.tokenizer_languages),
                    )
                ]
            ) + [None]
            for seed in seeds:
                text = await asyncio.to_thread(generate_message, context_chain, seed)
                if text and (seed is None or text != " ".join(seed)):
                    contextual = True
                    break
                text = None

    if text is None:
        result = await build_chain(
            bot, ctx, user_id=member.id if member else None, limit=limit
        )
        if result is None:
            return
        chain, _ = result
        text = await asyncio.to_thread(generate_message, chain, seed_tokens)

    if not text:
        await try_message(
            ctx.followup.send(T(lang, "generation_failed"), ephemeral=True),
            "send 'failed to generate' notice",
        )
        return

    print(
        f"{ctx.author.name} impersonates {member.display_name if member else '<hive>'}"
        f" in {channel.name} with query {query or '<none>'}"
        + (f" replying to message {reply_to.id}" if reply_to else "")
        + (" (in context)" if contextual else "")
    )

    await try_message(ctx.delete(), "delete deferred reply")

    await send_impersonation(
        channel, text, member=member, reply_to=reply_to, lang=lang
    )
