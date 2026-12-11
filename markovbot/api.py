"""Small HTTP API for ingesting messages collected elsewhere (for example
by a client-side importer) into the same tables and mirror that /import
fills, and for running the bot's commands for a client that shows the
results locally (``api_commands``: nothing is posted to Discord).

Configured by a TOML file that is not committed (``api.toml``)::

    [api]
    key = "long random string"
    host = "0.0.0.0"
    port = 8787

Every route except ``/api/health`` needs ``Authorization: Bearer <key>``.
"""

from __future__ import annotations

import hmac
import os
import tomllib
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from aiohttp import web

from . import api_commands, api_context, i18n
from .markov import generator
from .semantic import backfill as semantic_backfill

if TYPE_CHECKING:
    from .bot import MarkovBot

CONFIG_PATHS = ("api.toml", "/etc/markovbot/api.toml")
MAX_MESSAGES_PER_REQUEST = 500
MAX_CONTENT_LENGTH = 5000
MAX_BODY_BYTES = 8 * 1024 * 1024
MAX_AUTHORS = 25
MIN_KEY_LENGTH = 24

BOT_KEY = web.AppKey("bot", Any)
API_KEY = web.AppKey("api_key", str)


@dataclass(frozen=True)
class ApiConfig:
    key: str
    host: str = "0.0.0.0"
    port: int = 8787


def load_config(path: str | None = None) -> ApiConfig | None:
    """The API's settings, or None when no config file exists (the API
    then stays off). ``MARKOVBOT_API_CONFIG`` overrides the search path."""
    candidates = [path] if path else [os.environ.get("MARKOVBOT_API_CONFIG", ""), *CONFIG_PATHS]
    for candidate in filter(None, candidates):
        file = Path(candidate).expanduser()
        if not file.is_file():
            continue
        with open(file, "rb") as handle:
            section = tomllib.load(handle).get("api", {})
        key = str(section.get("key", "")).strip()
        if len(key) < MIN_KEY_LENGTH:
            raise SystemExit(f"{file}: [api] key must be at least {MIN_KEY_LENGTH} characters.")
        return ApiConfig(
            key=key,
            host=str(section.get("host", "0.0.0.0")),
            port=int(section.get("port", 8787)),
        )
    return None


class BadRequest(ValueError):
    pass


def _snowflake(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise BadRequest(f"{name} must be a snowflake")
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise BadRequest(f"{name} must be a snowflake") from None
    if not 0 < number < 2**63:
        raise BadRequest(f"{name} must be a snowflake")
    return number


def _timestamp(value: Any) -> datetime:
    """A naive UTC datetime, as the importer stores them."""
    if not isinstance(value, str):
        raise BadRequest("timestamp must be an ISO 8601 string")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        raise BadRequest("timestamp must be an ISO 8601 string") from None
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone(timezone.utc).replace(tzinfo=None)
    return parsed


def parse_messages(payload: Any) -> list[tuple[int, int, int, int, str, datetime]]:
    """Validates an ingest body into importer rows:
    (message_id, guild_id, user_id, channel_id, content, time)."""
    if not isinstance(payload, dict) or not isinstance(payload.get("messages"), list):
        raise BadRequest("body must be an object with a messages list")
    messages = payload["messages"]
    if len(messages) > MAX_MESSAGES_PER_REQUEST:
        raise BadRequest(f"at most {MAX_MESSAGES_PER_REQUEST} messages per request")
    rows = []
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise BadRequest(f"messages[{index}] must be an object")
        content = message.get("content")
        if not isinstance(content, str) or len(content) > MAX_CONTENT_LENGTH:
            raise BadRequest(f"messages[{index}].content must be a string of at most {MAX_CONTENT_LENGTH} characters")
        try:
            rows.append((
                _snowflake(message.get("id"), "id"),
                _snowflake(message.get("guild_id"), "guild_id"),
                _snowflake(message.get("author_id"), "author_id"),
                _snowflake(message.get("channel_id"), "channel_id"),
                content,
                _timestamp(message.get("timestamp")),
            ))
        except BadRequest as error:
            raise BadRequest(f"messages[{index}]: {error}") from None
    return rows


@web.middleware
async def _auth(request: web.Request, handler):
    if request.path == "/api/health":
        return await handler(request)
    header = request.headers.get("Authorization", "")
    token = header[7:] if header.startswith("Bearer ") else ""
    if not hmac.compare_digest(token.encode(), request.app[API_KEY].encode()):
        return web.json_response({"error": "unauthorized"}, status=401)
    return await handler(request)


async def _health(request: web.Request) -> web.Response:
    return web.json_response({"ok": True})


async def _channel(request: web.Request) -> web.Response:
    """What is stored for a channel, so an importer can resume."""
    bot: MarkovBot = request.app[BOT_KEY]
    try:
        channel_id = _snowflake(request.match_info["channel_id"], "channel_id")
    except BadRequest as error:
        return web.json_response({"error": str(error)}, status=400)
    latest = await bot.db.latest_message_id(channel_id, None)
    count = await bot.db.message_count(channel_id, None)
    return web.json_response({
        "channel_id": str(channel_id),
        "count": count,
        "latest_message_id": None if latest is None else str(latest),
    })


async def _authors(request: web.Request) -> web.Response:
    """The channel's stored message count and its top authors, so an
    importer can show what earlier imports and the bot collected."""
    bot: MarkovBot = request.app[BOT_KEY]
    try:
        channel_id = _snowflake(request.match_info["channel_id"], "channel_id")
    except BadRequest as error:
        return web.json_response({"error": str(error)}, status=400)
    limit = request.query.get("limit", "10")
    if not limit.isdigit() or not 1 <= int(limit) <= MAX_AUTHORS:
        return web.json_response(
            {"error": f"limit must be 1-{MAX_AUTHORS}"}, status=400
        )
    count = await bot.db.message_count(channel_id, None)
    authors = await bot.db.top_authors(channel_id, int(limit))
    return web.json_response({
        "channel_id": str(channel_id),
        "count": count,
        "authors": [
            {"user_id": str(user_id), "count": messages}
            for user_id, messages in authors
        ],
    })


async def _ingest(request: web.Request) -> web.Response:
    bot: MarkovBot = request.app[BOT_KEY]
    try:
        payload = await request.json()
        rows = parse_messages(payload)
    except BadRequest as error:
        return web.json_response({"error": str(error)}, status=400)
    except ValueError:
        return web.json_response({"error": "body must be JSON"}, status=400)

    inserted = 0
    if rows:
        await bot.db.insert_messages(rows)
        await bot.mirror.loaded.wait()
        inserted = await bot.mirror.add_messages(rows)
        generator.invalidate_cache()

    # The client sends complete=true after its last page; embed then, once,
    # instead of after every page.
    if payload.get("complete") is True:
        try:
            if bot.config.semantic_auto_embed:
                semantic_backfill.kick(bot)
        except Exception as exc:
            print(f"api: could not start embedding backfill: {exc}")

    return web.json_response({"received": len(rows), "inserted": inserted})


def _ids(payload: Any, *names: str) -> list[int]:
    if not isinstance(payload, dict):
        raise BadRequest("body must be an object")
    return [_snowflake(payload.get(name), name) for name in names]


async def _commands(request: web.Request) -> web.Response:
    """The bot's slash commands and their options, for a client that
    offers them locally."""
    return web.json_response({
        "commands": api_commands.catalog(request.app[BOT_KEY]),
        "languages": i18n.LANGUAGES,
    })


async def _run_command(request: web.Request) -> web.Response:
    """Runs a command without posting anything to Discord and returns
    what it would have posted. Long commands return ``done: false`` and
    a ``job_id`` to poll."""
    bot: MarkovBot = request.app[BOT_KEY]
    try:
        payload = await request.json()
        channel_id, user_id = _ids(payload, "channel_id", "user_id")
        options = payload.get("options") or {}
        if not isinstance(options, dict):
            raise BadRequest("options must be an object")
        job = await api_commands.run(
            bot, request.match_info["name"], channel_id, user_id, options,
            payload.get("context"), payload.get("language"),
        )
    except (BadRequest, api_commands.BadCommand) as error:
        return web.json_response({"error": str(error)}, status=400)
    except ValueError:
        return web.json_response({"error": "body must be JSON"}, status=400)
    return web.json_response(job.to_json())


async def _job(request: web.Request) -> web.Response:
    job = api_commands.JOBS.get(request.match_info["job_id"])
    if job is None:
        return web.json_response({"error": "unknown job"}, status=404)
    return web.json_response(job.to_json())


async def _job_page(request: web.Request) -> web.Response:
    """One page of a paged answer (/search), rendered on request."""
    try:
        number = int(request.match_info["page"])
    except ValueError:
        return web.json_response({"error": "page must be a number"}, status=400)
    try:
        result = await api_commands.page(
            request.match_info["job_id"], request.match_info["message_id"], number
        )
    except api_commands.NoPage as error:
        return web.json_response({"error": str(error)}, status=404)
    return web.json_response(result)


async def _guess_round(request: web.Request) -> web.Response:
    """A solo /guess round: a real message and four possible authors."""
    bot: MarkovBot = request.app[BOT_KEY]
    try:
        payload = await request.json()
        guild_id, user_id = _ids(payload, "guild_id", "user_id")
    except BadRequest as error:
        return web.json_response({"error": str(error)}, status=400)
    except ValueError:
        return web.json_response({"error": "body must be JSON"}, status=400)
    if str(user_id) in bot.config.blocked_user_ids:
        return web.json_response({"error": "blocked"}, status=403)
    try:
        guild = api_context.build(bot, payload.get("context"))
    except api_context.ContextError as error:
        return web.json_response({"error": str(error)}, status=400)
    if guild.id != guild_id:
        return web.json_response({"error": "context.guild does not match guild_id"}, status=400)
    language = payload.get("language")
    if language is not None and language not in i18n.LANGUAGES:
        return web.json_response({"error": "unknown language"}, status=400)
    i18n.REQUESTED.set(language)
    result = await bot.get_cog("GuessCog").solo_round(guild, user_id)
    if isinstance(result, str):
        return web.json_response({"error": result}, status=409)
    return web.json_response(result)


async def _guess_answer(request: web.Request) -> web.Response:
    bot: MarkovBot = request.app[BOT_KEY]
    try:
        user_id, choice = _ids(await request.json(), "user_id", "choice")
    except BadRequest as error:
        return web.json_response({"error": str(error)}, status=400)
    except ValueError:
        return web.json_response({"error": "body must be JSON"}, status=400)
    result = await bot.get_cog("GuessCog").solo_answer(
        request.match_info["round_id"], user_id, choice
    )
    if result is None:
        return web.json_response({"error": "unknown or finished round"}, status=404)
    return web.json_response(result)


def create_app(bot: "MarkovBot", key: str) -> web.Application:
    app = web.Application(middlewares=[_auth], client_max_size=MAX_BODY_BYTES)
    app[BOT_KEY] = bot
    app[API_KEY] = key
    app.router.add_get("/api/health", _health)
    app.router.add_get("/api/channels/{channel_id}", _channel)
    app.router.add_get("/api/channels/{channel_id}/authors", _authors)
    app.router.add_post("/api/messages", _ingest)
    app.router.add_get("/api/commands", _commands)
    app.router.add_post("/api/commands/{name}", _run_command)
    app.router.add_get("/api/jobs/{job_id}", _job)
    app.router.add_get("/api/jobs/{job_id}/messages/{message_id}/pages/{page}", _job_page)
    app.router.add_post("/api/guess", _guess_round)
    app.router.add_post("/api/guess/{round_id}", _guess_answer)
    return app


async def start(bot: "MarkovBot", config: ApiConfig) -> web.AppRunner:
    api_commands.guard_http(bot)
    runner = web.AppRunner(create_app(bot, config.key), access_log=None)
    await runner.setup()
    await web.TCPSite(runner, config.host, config.port).start()
    print(f"Ingestion API listening on {config.host}:{config.port}.")
    return runner
