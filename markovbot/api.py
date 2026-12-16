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

from . import api_commands, api_context, expressions, i18n, messages, profiles, reactions
from .insights.periods import parse_period
from .markov import generator
from .reactions import ReactionCount, ReactionEvent
from .semantic import backfill as semantic_backfill

if TYPE_CHECKING:
    from .bot import MarkovBot

CONFIG_PATHS = ("api.toml", "/etc/markovbot/api.toml")
MAX_MESSAGES_PER_REQUEST = 500
MAX_REACTIONS_PER_REQUEST = 1000
MAX_CONTENT_LENGTH = 5000
MAX_EMOJI_LENGTH = 64
MAX_PERIOD_LENGTH = 100
MAX_BODY_BYTES = 8 * 1024 * 1024
MAX_AUTHORS = 25
MAX_DELETIONS_PER_REQUEST = 1000
MAX_PROFILES_PER_REQUEST = 1000
MAX_EXPRESSIONS_PER_REQUEST = 1000
MAX_CHANNELS_PER_REQUEST = 1000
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


def parse_messages(payload: Any) -> list[messages.MessageRow]:
    """Validates an ingest body into importer rows. ``raw`` is the message
    as Discord sent it, which its kind and metadata come from; without it
    the message counts as a person's."""
    if not isinstance(payload, dict) or not isinstance(payload.get("messages"), list):
        raise BadRequest("body must be an object with a messages list")
    items = payload["messages"]
    if len(items) > MAX_MESSAGES_PER_REQUEST:
        raise BadRequest(f"at most {MAX_MESSAGES_PER_REQUEST} messages per request")
    rows = []
    for index, message in enumerate(items):
        if not isinstance(message, dict):
            raise BadRequest(f"messages[{index}] must be an object")
        content = message.get("content")
        if not isinstance(content, str) or len(content) > MAX_CONTENT_LENGTH:
            raise BadRequest(f"messages[{index}].content must be a string of at most {MAX_CONTENT_LENGTH} characters")
        raw = message.get("raw")
        if raw is not None and (not isinstance(raw, dict) or not _is_type(raw.get("type", 0))):
            raise BadRequest(f"messages[{index}].raw must be a message object")
        try:
            rows.append(messages.MessageRow(
                _snowflake(message.get("id"), "id"),
                _snowflake(message.get("guild_id"), "guild_id"),
                _snowflake(message.get("author_id"), "author_id"),
                _snowflake(message.get("channel_id"), "channel_id"),
                content.replace("\0", ""),
                _timestamp(message.get("timestamp")),
                *((raw.get("type", 0), messages.kind_of(raw), messages.metadata_of(raw)) if raw else ()),
            ))
        except BadRequest as error:
            raise BadRequest(f"messages[{index}]: {error}") from None
    return rows


def _is_type(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and 0 <= value < 2**15


def parse_span(payload: dict, rows: list[messages.MessageRow]) -> tuple[int, int, int] | None:
    """(channel, after, until) when the body says its messages are all the
    channel has in (after, until]."""
    span = payload.get("span")
    if span is None:
        return None
    if not isinstance(span, dict):
        raise BadRequest("span must be an object")
    channel_id, after, until = (
        _snowflake(span.get(name), f"span.{name}") for name in ("channel_id", "after", "until")
    )
    if any(row.channel_id != channel_id or not after < row.message_id <= until for row in rows):
        raise BadRequest("every message must lie in the span")
    return channel_id, after, until


def parse_deletions(payload: Any) -> list[int]:
    ids = payload.get("message_ids") if isinstance(payload, dict) else None
    if not isinstance(ids, list) or len(ids) > MAX_DELETIONS_PER_REQUEST:
        raise BadRequest(f"message_ids must be a list of at most {MAX_DELETIONS_PER_REQUEST}")
    return [_snowflake(value, "message_ids") for value in ids]


def parse_profiles(payload: Any) -> tuple[list[dict], list[dict]]:
    """User objects, and member objects with ``guild_id`` and ``user_id``,
    in Discord's field names. Entries may hold only some fields."""
    if not isinstance(payload, dict):
        raise BadRequest("body must be an object")
    lists = [payload.get(key) or [] for key in ("users", "members")]
    if any(not isinstance(items, list) or len(items) > MAX_PROFILES_PER_REQUEST for items in lists):
        raise BadRequest(f"users and members must be lists of at most {MAX_PROFILES_PER_REQUEST}")
    users = [profiles.user_of(item) for item in lists[0]]
    members = [
        profiles.member_of(_snowflake(item.get("guild_id"), "guild_id"), item.get("user_id"), item)
        for item in lists[1] if isinstance(item, dict)
    ]
    return [u for u in users if u], [m for m in members if m]


def _emoji(value: Any) -> dict:
    """Discord's partial emoji: ``id`` is null for a plain character."""
    if not isinstance(value, dict):
        raise BadRequest("emoji must be an object")
    name = value.get("name")
    if name is not None and (not isinstance(name, str) or len(name) > MAX_EMOJI_LENGTH):
        raise BadRequest(f"emoji.name must be a string of at most {MAX_EMOJI_LENGTH} characters")
    if value.get("id") is not None:
        return {
            "emoji": str(_snowflake(value["id"], "emoji.id")),
            "name": name or "",
            "animated": value.get("animated") is True,
        }
    # Digits alone would read as a custom emoji's id.
    if not name or name.isdigit():
        raise BadRequest("emoji needs an id or a character as its name")
    return {"emoji": name, "name": name}


def parse_expressions(payload: Any) -> tuple[list[expressions.Emoji], list[expressions.Sticker]]:
    """A server's custom emojis and stickers, each with its ``guild_id``."""
    if not isinstance(payload, dict):
        raise BadRequest("body must be an object")
    found: dict[str, list] = {}
    for key in ("emojis", "stickers"):
        items = payload.get(key, [])
        if not isinstance(items, list) or len(items) > MAX_EXPRESSIONS_PER_REQUEST:
            raise BadRequest(f"{key} must be a list of at most {MAX_EXPRESSIONS_PER_REQUEST}")
        found[key] = []
        for index, item in enumerate(items):
            try:
                if not isinstance(item, dict):
                    raise BadRequest("must be an object")
                name = item.get("name")
                if not isinstance(name, str) or not name or len(name) > MAX_EMOJI_LENGTH:
                    raise BadRequest(f"name must be a string of 1-{MAX_EMOJI_LENGTH} characters")
                item_id, guild_id = _snowflake(item.get("id"), "id"), _snowflake(item.get("guild_id"), "guild_id")
                name = name.replace("\0", "")
                if key == "emojis":
                    found[key].append(expressions.Emoji(item_id, name, item.get("animated") is True, guild_id))
                    continue
                if item.get("format_type") not in (1, 2, 3, 4):
                    raise BadRequest("format_type must be 1-4")
                found[key].append(expressions.Sticker(item_id, name, int(item["format_type"]), guild_id))
            except BadRequest as error:
                raise BadRequest(f"{key}[{index}]: {error}") from None
    return found["emojis"], found["stickers"]


def parse_reactions(payload: Any) -> list[ReactionEvent]:
    """Validates a reactions body, keeping its order. A removal may leave
    out ``user_id`` (everyone) and ``emoji`` (every emoji)."""
    if not isinstance(payload, dict) or not isinstance(payload.get("reactions"), list):
        raise BadRequest("body must be an object with a reactions list")
    items = payload["reactions"]
    if len(items) > MAX_REACTIONS_PER_REQUEST:
        raise BadRequest(f"at most {MAX_REACTIONS_PER_REQUEST} reactions per request")
    events = []
    for index, item in enumerate(items):
        try:
            if not isinstance(item, dict):
                raise BadRequest("must be an object")
            if item.get("type") not in ("add", "remove"):
                raise BadRequest("type must be add or remove")
            removed = item["type"] == "remove"
            user_id, emoji = item.get("user_id"), item.get("emoji")
            events.append(ReactionEvent(
                _snowflake(item.get("message_id"), "message_id"),
                _snowflake(item.get("guild_id"), "guild_id"),
                _snowflake(item.get("channel_id"), "channel_id"),
                None if removed and user_id is None else _snowflake(user_id, "user_id"),
                removed=removed,
                **({} if removed and emoji is None else _emoji(emoji)),
            ))
        except BadRequest as error:
            raise BadRequest(f"reactions[{index}]: {error}") from None
    return events


def parse_counts(payload: Any, name: str) -> list[ReactionCount]:
    """How many reactions Discord counts per message and emoji."""
    items = payload.get(name, []) if isinstance(payload, dict) else None
    if not isinstance(items, list) or len(items) > MAX_REACTIONS_PER_REQUEST:
        raise BadRequest(f"{name} must be a list of at most {MAX_REACTIONS_PER_REQUEST}")
    found = []
    for index, item in enumerate(items):
        try:
            if not isinstance(item, dict):
                raise BadRequest("must be an object")
            count = item.get("count")
            if not isinstance(count, int) or isinstance(count, bool) or not 0 < count < 2**31:
                raise BadRequest("count must be a positive integer")
            message_id = _snowflake(item.get("message_id"), "message_id")
            found.append(ReactionCount(message_id, _emoji(item.get("emoji"))["emoji"], count))
        except BadRequest as error:
            raise BadRequest(f"{name}[{index}]: {error}") from None
    return found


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


async def _latest(request: web.Request) -> web.Response:
    """The newest stored message of many channels at once, so a client can
    tell which of them have messages it never saw."""
    bot: MarkovBot = request.app[BOT_KEY]
    try:
        payload = await request.json()
        ids = payload.get("channel_ids") if isinstance(payload, dict) else None
        if not isinstance(ids, list) or len(ids) > MAX_CHANNELS_PER_REQUEST:
            raise BadRequest(f"channel_ids must be a list of at most {MAX_CHANNELS_PER_REQUEST}")
        channel_ids = [_snowflake(value, "channel_ids") for value in ids]
    except BadRequest as error:
        return web.json_response({"error": str(error)}, status=400)
    except ValueError:
        return web.json_response({"error": "body must be JSON"}, status=400)
    latest = await bot.db.latest_message_ids(channel_ids) if channel_ids else {}
    return web.json_response({"latest": {str(channel): str(message) for channel, message in latest.items()}})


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
            {"user_id": str(user_id), "count": written, **await _face(bot, user_id)}
            for user_id, written in authors
        ],
    })


async def _face(bot: "MarkovBot", user_id: int) -> dict:
    """The stored name and avatar of someone, None where unknown."""
    user = bot.profiles.user(user_id)
    if user is None:
        return {"name": None, "avatar": None}
    image = None
    if user.get("avatar"):
        try:
            image = await profiles.load_avatar(bot, user_id, 0, user["avatar"])
        except Exception as exc:
            print(f"api: no avatar for {user_id}: {exc!r}")
    return {"name": user.get("global_name") or user.get("username"), "avatar": profiles.data_url(image)}


async def _ingest(request: web.Request) -> web.Response:
    bot: MarkovBot = request.app[BOT_KEY]
    try:
        payload = await request.json()
        rows = parse_messages(payload)
        span = parse_span(payload, rows)
    except BadRequest as error:
        return web.json_response({"error": str(error)}, status=400)
    except ValueError:
        return web.json_response({"error": "body must be JSON"}, status=400)

    inserted = await messages.store(bot, rows)
    removed = 0
    # While the mirror is first filled it cannot tell what is missing.
    if span is not None and bot.mirror.messages_ready.is_set():
        removed = await messages.remove_missing(bot, *span, [row.message_id for row in rows])
    if rows or removed:
        generator.invalidate_cache()
    users, members = [], []
    for row, item in zip(rows, payload["messages"]):
        if item.get("raw"):
            found = profiles.from_message(row.guild_id, item["raw"])
            users += found[0]
            members += found[1]
    await bot.profiles.try_save(users, members)

    # The client sends complete=true after its last page; embed then, once,
    # instead of after every page.
    if payload.get("complete") is True:
        try:
            if bot.config.semantic_auto_embed:
                semantic_backfill.kick(bot)
        except Exception as exc:
            print(f"api: could not start embedding backfill: {exc}")

    return web.json_response({"received": len(rows), "inserted": inserted, "deleted": removed})


async def _deletions(request: web.Request) -> web.Response:
    bot: MarkovBot = request.app[BOT_KEY]
    try:
        ids = parse_deletions(await request.json())
    except BadRequest as error:
        return web.json_response({"error": str(error)}, status=400)
    except ValueError:
        return web.json_response({"error": "body must be JSON"}, status=400)
    await bot.mirror.loaded.wait()
    deleted = 0
    if ids:
        await bot.db.mark_deleted(ids)
        deleted = await bot.mirror.mark_deleted(ids)
        generator.invalidate_cache()
    return web.json_response({"received": len(ids), "deleted": deleted})


async def _profiles(request: web.Request) -> web.Response:
    bot: MarkovBot = request.app[BOT_KEY]
    try:
        users, members = parse_profiles(await request.json())
    except BadRequest as error:
        return web.json_response({"error": str(error)}, status=400)
    except ValueError:
        return web.json_response({"error": "body must be JSON"}, status=400)
    await bot.profiles.save(users, members)
    return web.json_response({"users": len(users), "members": len(members)})


async def _expressions(request: web.Request) -> web.Response:
    bot: MarkovBot = request.app[BOT_KEY]
    try:
        emojis, stickers = parse_expressions(await request.json())
    except BadRequest as error:
        return web.json_response({"error": str(error)}, status=400)
    except ValueError:
        return web.json_response({"error": "body must be JSON"}, status=400)
    saved = await bot.expressions.save(emojis, stickers)
    return web.json_response({"received": len(emojis) + len(stickers), "saved": saved})


async def _reactions(request: web.Request) -> web.Response:
    bot: MarkovBot = request.app[BOT_KEY]
    try:
        payload = await request.json()
        events, counts = parse_reactions(payload), parse_counts(payload, "counts")
    except BadRequest as error:
        return web.json_response({"error": str(error)}, status=400)
    except ValueError:
        return web.json_response({"error": "body must be JSON"}, status=400)
    await reactions.store(bot, events, counts)
    return web.json_response({"received": len(events)})


async def _known_reactions(request: web.Request) -> web.Response:
    """Whether the people behind each count are stored already, so that an
    importer need not ask Discord who they are."""
    bot: MarkovBot = request.app[BOT_KEY]
    try:
        counts = parse_counts(await request.json(), "counts")
    except BadRequest as error:
        return web.json_response({"error": str(error)}, status=400)
    except ValueError:
        return web.json_response({"error": "body must be JSON"}, status=400)
    known = await bot.db.known_reactions(counts)
    return web.json_response({"known": [count in known for count in counts]})


async def _period(request: web.Request) -> web.Response:
    """A date range as the insight commands take it, as message ids for an
    importer that reads only that period."""
    bot: MarkovBot = request.app[BOT_KEY]
    try:
        payload = await request.json()
    except ValueError:
        return web.json_response({"error": "body must be JSON"}, status=400)
    text = payload.get("period") if isinstance(payload, dict) else None
    if not isinstance(text, str) or not text.strip() or len(text) > MAX_PERIOD_LENGTH:
        return web.json_response({"error": "period must be a date range"}, status=400)
    try:
        period = parse_period(
            text, bot.config.display_timezone, lang=i18n.normalize(payload.get("language"))
        )
    except (ValueError, OverflowError) as error:
        return web.json_response({"error": str(error)}, status=400)
    first, end = (None if at is None else str(at) for at in period.message_ids())
    return web.json_response({"label": period.label, "first_message_id": first, "end_message_id": end})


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
    app.router.add_post("/api/channels/latest", _latest)
    app.router.add_post("/api/messages", _ingest)
    app.router.add_post("/api/deletions", _deletions)
    app.router.add_post("/api/profiles", _profiles)
    app.router.add_post("/api/expressions", _expressions)
    app.router.add_post("/api/reactions", _reactions)
    app.router.add_post("/api/reactions/known", _known_reactions)
    app.router.add_post("/api/period", _period)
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
