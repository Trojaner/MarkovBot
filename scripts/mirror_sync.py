"""Apply the schema migration and seed or update the local mirror without
starting the bot (the bot does the same at startup, in the background).

    python scripts/mirror_sync.py
"""

import asyncio
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

from markovbot.config import Config  # noqa: E402
from markovbot.db import Database  # noqa: E402
from markovbot.mirror import Mirror  # noqa: E402
from markovbot.semantic.store import SemanticStore  # noqa: E402


async def main() -> None:
    load_dotenv(ROOT / ".env")
    config = Config.from_env()
    db = Database(config.connection_string)
    mirror = Mirror(config, db)
    store = SemanticStore(db, config, mirror)
    try:
        await store.ensure_schema()
        started = time.perf_counter()
        await db.migrate(semantic=store.available)
        print(f"Migration applied in {time.perf_counter() - started:.1f}s")
        mirror.semantic = store.available
        await mirror.start()
        started = time.perf_counter()
        await mirror.sync()
        print(f"Mirror synced in {time.perf_counter() - started:.1f}s")
        embedded, skipped, duplicates = await store.counts()
        print(
            f"Mirror: {mirror.size} messages, {embedded} embedded,"
            f" {skipped} skipped, {duplicates} duplicates"
        )
    finally:
        mirror.close()
        await db.close()


if __name__ == "__main__":
    asyncio.run(main())
