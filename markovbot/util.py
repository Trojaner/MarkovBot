from __future__ import annotations

import re
import time
from typing import TYPE_CHECKING

import aiohttp
import discord

if TYPE_CHECKING:
    from .bot import MarkovBot

COMMAND_PREFIXES = ("!", "?", "-", "+", "#", "$", "%", "&")

_whitespace = re.compile(r"\s{2,}")


async def try_message(coro, what: str) -> bool:
    try:
        await coro
        return True
    except (discord.HTTPException, aiohttp.ClientError, OSError) as exc:
        print(f"Could not {what}: {exc}")
        return False


async def safe_defer(
    ctx: discord.ApplicationContext, ephemeral: bool = False
) -> bool:
    """Defer, tolerating interactions that expired in transit.

    Discord gives 3 seconds to acknowledge; on a slow gateway path the
    defer can fail with 10062 Unknown interaction.
    """
    name = ctx.command.qualified_name if ctx.command else "<unknown>"
    age = (
        discord.utils.utcnow() - ctx.interaction.created_at
    ).total_seconds()
    started = time.perf_counter()
    try:
        await ctx.defer(ephemeral=ephemeral)
    except discord.NotFound:
        rest = time.perf_counter() - started
        print(
            f"/{name}: interaction expired before it could be"
            f" acknowledged (was already {age:.2f}s old when received;"
            f" defer attempt took {rest:.2f}s). The gateway or REST"
            " path (proxy?) is too slow."
        )
        return False
    except (discord.HTTPException, aiohttp.ClientError, OSError) as exc:
        print(
            f"/{name}: could not acknowledge interaction"
            f" (age {age:.2f}s): {exc}"
        )
        return False

    took = time.perf_counter() - started
    if age + took > 1.5:
        print(
            f"/{name}: slow interaction path - event age {age:.2f}s,"
            f" defer round-trip {took:.2f}s."
        )
    return True


async def ephemeral_notice(
    ctx: discord.ApplicationContext, message: str
) -> None:
    """Answer a publicly deferred interaction with an ephemeral notice.

    A public deferred placeholder cannot become an ephemeral message,
    so drop it first."""
    await try_message(ctx.delete(), "delete deferred reply")
    await try_message(
        ctx.followup.send(message, ephemeral=True),
        "send ephemeral notice",
    )


def is_blocked(bot: "MarkovBot", ctx: discord.ApplicationContext) -> bool:
    return str(ctx.author.id) in bot.config.blocked_user_ids


def normalize(text: str) -> str:
    return _whitespace.sub(" ", text or "").strip()


def looks_like_command(text: str) -> bool:
    first_word = text.split(" ", 1)[0]
    return any(
        text.startswith(prefix) and len(first_word) > len(prefix)
        for prefix in COMMAND_PREFIXES
    )


def usable(content: str) -> str | None:
    if "https://" in content or "http://" in content or "```" in content:
        return None
    normalized = normalize(content)
    if not normalized or len(normalized.split(" ")) <= 2:
        return None
    if looks_like_command(normalized):
        return None
    return normalized
