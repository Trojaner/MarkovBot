import asyncio
import logging
import os

from dotenv import load_dotenv

from .bot import MarkovBot
from .config import Config


async def _run(config: Config) -> None:
    # The bot (and a potential SOCKS connector) must be created inside a
    # running event loop.
    bot = MarkovBot(config)
    try:
        await bot.start(config.token)
    finally:
        if not bot.is_closed():
            await bot.close()


def main() -> None:
    load_dotenv()

    logging.basicConfig(
        level=os.environ.get("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    config = Config.from_env()

    if config.proxy_url:
        suffix = " (authenticated)" if config.proxy_auth else ""
        print(f"Routing Discord traffic through proxy {config.proxy_url}{suffix}.")
    else:
        print("No proxy configured; connecting to Discord directly.")

    try:
        asyncio.run(_run(config))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
