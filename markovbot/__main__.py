import asyncio
import logging
import os

from dotenv import load_dotenv

from . import api
from .bot import MarkovBot
from .config import Config


async def _run(config: Config, api_config: api.ApiConfig | None) -> None:
    # The bot (and a potential SOCKS connector) must be created inside a
    # running event loop.
    bot = MarkovBot(config)
    runner = await api.start(bot, api_config) if api_config else None
    try:
        await bot.start(config.token)
    finally:
        if runner:
            await runner.cleanup()
        if not bot.is_closed():
            await bot.close()


def main() -> None:
    load_dotenv()

    logging.basicConfig(
        level=os.environ.get("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    config = Config.from_env()
    api_config = api.load_config()
    if not api_config:
        print("No api.toml found; the ingestion API is off.")

    if config.proxy_url:
        suffix = " (authenticated)" if config.proxy_auth else ""
        print(f"Routing Discord traffic through proxy {config.proxy_url}{suffix}.")
    else:
        print("No proxy configured; connecting to Discord directly.")

    try:
        asyncio.run(_run(config, api_config))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
