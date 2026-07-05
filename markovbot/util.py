import aiohttp
import discord


async def try_message(coro, what: str) -> bool:
    try:
        await coro
        return True
    except (discord.HTTPException, aiohttp.ClientError, OSError) as exc:
        print(f"Could not {what}: {exc}")
        return False
