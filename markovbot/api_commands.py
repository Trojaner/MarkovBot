"""Runs the bot's slash commands for the HTTP API without posting
anything to Discord.

A command runs with a ``CaptureContext`` in place of the interaction: what
it would reply, follow up, send to the channel or send through the
impersonation webhook is recorded and returned to the API client, which
shows it on its own screen. Nothing reaches Discord: the channel is
wrapped so writes are captured or refused, ``send_impersonation`` only
records the text, and every non-GET request through the bot's HTTP client
is refused while an API command runs (``API_CALL``).
"""

from __future__ import annotations

import asyncio
import base64
import contextvars
import itertools
import time
import uuid
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import discord

from . import api_context, i18n

if TYPE_CHECKING:
    from .bot import MarkovBot

# Set while an API command runs, in its task and every task it starts.
API_CALL: contextvars.ContextVar["Capture | None"] = contextvars.ContextVar(
    "markov_api_call", default=None
)

# Commands that change settings or start work instead of answering a
# question; the client shows their result as a notice, not as an image.
MANAGEMENT = frozenset({"import", "embed"})
# Commands that post as another user through the webhook; the client shows
# the text as a local message from that user.
IMPERSONATION = frozenset({"impersonate", "impersonate-reply", "hive", "impersonate-topic"})
# Commands with their own API routes (interactive) or no meaning here:
# /language sets the server's language, while an API client picks its own
# with each request.
EXCLUDED = frozenset({"guess", "language"})
WAIT_SECONDS = 25
JOB_TTL_SECONDS = 3600
MAX_JOBS = 32

_ids = itertools.count(1)


class SendRefused(PermissionError):
    pass


@dataclass
class CapturedMessage:
    id: int
    content: str | None = None
    embeds: list[dict] = field(default_factory=list)
    files: list[dict] = field(default_factory=list)
    ephemeral: bool = False
    deleted: bool = False
    # A view with pages (/search) that the client turns through ``page``.
    view: Any = None

    def apply(
        self,
        content: Any = ...,
        embed: Any = ...,
        embeds: Any = ...,
        file: Any = ...,
        files: Any = ...,
        attachments: Any = ...,
        view: Any = ...,
    ) -> None:
        if view is not ...:
            self.view = view
        if content is not ...:
            self.content = None if content is None else str(content)
        if embed is not ...:
            self.embeds = [] if embed is None else [embed.to_dict()]
        if embeds is not ...:
            self.embeds = [e.to_dict() for e in embeds or []]
        if attachments is not ...:
            self.files = []
        new_files = ([file] if file not in (..., None) else []) + list(
            files if files not in (..., None) else []
        )
        if new_files:
            self.files = [_file(f) for f in new_files]

    async def edit(self, content: Any = ..., *, embed: Any = ..., embeds: Any = ...,
                   file: Any = ..., files: Any = ..., attachments: Any = ..., view: Any = ...,
                   **_: Any) -> "CapturedMessage":
        self.apply(content, embed, embeds, file, files, attachments, view)
        return self

    async def delete(self, **_: Any) -> None:
        self.deleted = True

    @property
    def page_count(self) -> int:
        return int(getattr(self.view, "page_count", 1) or 1)

    def to_json(self) -> dict:
        return {
            "id": str(self.id),
            "content": self.content,
            "embeds": self.embeds,
            "files": self.files,
            "ephemeral": self.ephemeral,
            "pages": self.page_count,
        }


def _file(file: discord.File) -> dict:
    fp = file.fp
    fp.seek(0)
    data = fp.read()
    name = file.filename or "file.png"
    kind = "image/png" if name.endswith(".png") else "application/octet-stream"
    return {"filename": name, "content_type": kind, "data": base64.b64encode(data).decode()}


@dataclass
class Capture:
    messages: list[CapturedMessage] = field(default_factory=list)
    impersonations: list[dict] = field(default_factory=list)

    def add(self, ephemeral: bool = False, **kwargs: Any) -> CapturedMessage:
        message = CapturedMessage(id=next(_ids), ephemeral=ephemeral)
        message.apply(**kwargs)
        self.messages.append(message)
        return message

    def impersonation(self, text: str, member: Any, reply_to: Any, hive_name: str | None) -> None:
        self.impersonations.append({
            "text": text,
            "user_id": None if member is None else str(member.id),
            "hive_name": hive_name,
            "user": None if member is None else _account(member),
            "reply_to": None if reply_to is None else {
                "message_id": str(reply_to.id),
                "channel_id": str(reply_to.channel.id),
            },
        })

    def to_json(self) -> dict:
        return {
            "messages": [m.to_json() for m in self.messages if not m.deleted],
            "impersonations": self.impersonations,
        }


def _account(member: Any) -> dict:
    """The account behind a member, for a client that has not seen it."""
    known = getattr(getattr(getattr(member, "guild", None), "_bot", None), "profiles", None)
    user = (known.user(member.id) if known is not None else None) or {}
    return {
        "username": str(getattr(member, "name", None) or member.display_name),
        "global_name": getattr(member, "global_name", None),
        "avatar": user.get("avatar"),
        "bot": bool(getattr(member, "bot", False)),
    }


def _send_kwargs(content: Any, embed: Any, embeds: Any, file: Any, files: Any, view: Any = ...) -> dict:
    return {"content": content, "embed": embed, "embeds": embeds, "file": file, "files": files, "view": view}


# Channel methods that write to Discord and have no captured equivalent.
_REFUSED = frozenset({
    "webhooks", "create_webhook", "typing", "trigger_typing", "purge",
    "delete_messages", "edit", "delete", "create_thread", "set_permissions",
    "clone", "create_invite", "follow", "send_sound",
})


class GuardedChannel:
    """A text channel whose reads pass through and whose writes are
    captured (``send``) or refused. It passes ``isinstance`` checks for
    the wrapped channel's class."""

    def __init__(self, channel: discord.abc.GuildChannel, capture: Capture) -> None:
        object.__setattr__(self, "_channel", channel)
        object.__setattr__(self, "markov_capture", capture)

    @property  # type: ignore[misc]
    def __class__(self):  # noqa: D105
        return self._channel.__class__

    def __getattr__(self, name: str) -> Any:
        if name in _REFUSED:
            raise SendRefused(f"channel.{name} is not available to API commands")
        return getattr(self._channel, name)

    def __setattr__(self, name: str, value: Any) -> None:
        raise SendRefused("API commands cannot change the channel")

    def __eq__(self, other: object) -> bool:
        return self._channel == getattr(other, "_channel", other)

    def __hash__(self) -> int:
        return hash(self._channel)

    async def send(self, content: Any = None, *, embed: Any = ..., embeds: Any = ...,
                   file: Any = ..., files: Any = ..., **_: Any) -> CapturedMessage:
        return self.markov_capture.add(**_send_kwargs(content, embed, embeds, file, files))


class CaptureContext:
    """Stands in for ``discord.ApplicationContext``."""

    def __init__(self, bot: "MarkovBot", command: Any, guild: discord.Guild,
                 channel: discord.abc.GuildChannel, author: discord.Member, capture: Capture) -> None:
        self.bot = bot
        self.command = command
        self.guild = guild
        self.guild_id = guild.id
        self.channel = GuardedChannel(channel, capture)
        self.channel_id = channel.id
        self.author = author
        self.user = author
        self.capture = capture
        self._original: CapturedMessage | None = None
        self._ephemeral = False
        self.interaction = SimpleNamespace(
            created_at=discord.utils.utcnow(),
            response=SimpleNamespace(is_done=lambda: True),
        )
        self.followup = SimpleNamespace(send=self._followup)

    async def defer(self, ephemeral: bool = False, **_: Any) -> None:
        self._ephemeral = ephemeral

    async def edit(self, content: Any = ..., *, embed: Any = ..., embeds: Any = ...,
                   file: Any = ..., files: Any = ..., attachments: Any = ..., view: Any = ...,
                   **_: Any) -> CapturedMessage:
        if self._original is None or self._original.deleted:
            self._original = self.capture.add(ephemeral=self._ephemeral)
        self._original.apply(content, embed, embeds, file, files, attachments, view)
        return self._original

    async def respond(self, content: Any = None, *, embed: Any = ..., embeds: Any = ...,
                      file: Any = ..., files: Any = ..., ephemeral: bool = False, **_: Any) -> CapturedMessage:
        return await self._followup(content, embed=embed, embeds=embeds, file=file, files=files, ephemeral=ephemeral)

    async def delete(self, **_: Any) -> None:
        if self._original is not None:
            self._original.deleted = True
        self._original = None

    async def _followup(self, content: Any = None, *, embed: Any = ..., embeds: Any = ...,
                        file: Any = ..., files: Any = ..., ephemeral: bool = False, **_: Any) -> CapturedMessage:
        return self.capture.add(ephemeral=ephemeral, **_send_kwargs(content, embed, embeds, file, files))


def guard_http(bot: "MarkovBot") -> None:
    """Refuse every Discord request but reads while an API command runs."""
    http = bot.http
    if getattr(http, "_markov_guarded", False):
        return
    original = http.request

    async def request(route, *args: Any, **kwargs: Any):
        if API_CALL.get() is not None and route.method != "GET":
            raise SendRefused(f"{route.method} {route.path} refused during an API command")
        return await original(route, *args, **kwargs)

    http.request = request
    http._markov_guarded = True


# ------------------------------------------------------------- catalog


def _option_json(option: Any) -> dict:
    data = {
        "name": option.name,
        "description": option.description or option.name,
        "type": int(option.input_type.value),
        "required": bool(option.required),
        "choices": [{"name": c.name, "value": c.value} for c in option.choices or []],
    }
    for key in ("min_value", "max_value"):
        if getattr(option, key, None) is not None:
            data[key] = getattr(option, key)
    return data


def display(name: str) -> str:
    if name in MANAGEMENT:
        return "message"
    if name in IMPERSONATION:
        return "impersonation"
    return "image"


def commands(bot: "MarkovBot") -> list[Any]:
    return [
        c for c in bot.pending_application_commands
        if isinstance(c, discord.SlashCommand) and c.name not in EXCLUDED and c.parent is None
    ]


def catalog(bot: "MarkovBot") -> list[dict]:
    return [
        {
            "name": c.name,
            "description": c.description or c.name,
            "display": display(c.name),
            "options": [_option_json(o) for o in c.options],
        }
        for c in commands(bot)
    ]


# ------------------------------------------------------------- running


class BadCommand(ValueError):
    pass


async def member(guild: Any, user_id: int) -> Any:
    found = guild.get_member(user_id)
    if found is not None:
        return found
    try:
        return await guild.fetch_member(user_id)
    except discord.HTTPException:
        raise BadCommand(f"user {user_id} is not a member of this server") from None


async def _argument(guild: discord.Guild, option: Any, value: Any) -> Any:
    kind = option.input_type
    T = discord.SlashCommandOptionType
    if kind == T.user:
        return await member(guild, int(value))
    if kind == T.channel:
        channel = guild.get_channel(int(value))
        if channel is None:
            raise BadCommand(f"{option.name}: unknown channel")
        return channel
    if kind in (T.integer, T.number):
        number = int(value) if kind == T.integer else float(value)
        low, high = getattr(option, "min_value", None), getattr(option, "max_value", None)
        if (low is not None and number < low) or (high is not None and number > high):
            raise BadCommand(f"{option.name}: must be between {low} and {high}")
        return number
    if kind == T.boolean:
        return bool(value)
    if kind == T.string:
        text = str(value)
        if option.choices and text not in {str(c.value) for c in option.choices}:
            raise BadCommand(f"{option.name}: not one of the choices")
        return text
    raise BadCommand(f"{option.name}: unsupported option type")


@dataclass
class Job:
    id: str
    command: str
    capture: Capture
    task: asyncio.Task
    started: float = field(default_factory=time.time)
    finished: float | None = None
    error: str | None = None

    def to_json(self) -> dict:
        return {
            "job_id": self.id,
            "command": self.command,
            "display": display(self.command),
            "done": self.task.done(),
            "error": self.error,
            **self.capture.to_json(),
        }


JOBS: dict[str, Job] = {}


def _prune() -> None:
    now = time.time()
    for key, job in list(JOBS.items()):
        if job.finished and now - job.finished > JOB_TTL_SECONDS:
            del JOBS[key]
    while len(JOBS) > MAX_JOBS:
        oldest = min(JOBS.values(), key=lambda j: j.started)
        if not oldest.task.done():
            break
        del JOBS[oldest.id]


async def run(bot: "MarkovBot", name: str, channel_id: int, user_id: int,
              options: dict[str, Any], context: dict, language: str | None = None) -> Job:
    """Runs ``name`` on markovbot's stored data for the server in
    ``context`` (see ``api_context.build``); the bot need not be a member
    there. ``language`` (a code from ``i18n.LANGUAGES``) replaces the
    server's language for this command."""
    if language is not None and language not in i18n.LANGUAGES:
        raise BadCommand(f"language must be one of {', '.join(i18n.LANGUAGES)}")
    command = next((c for c in commands(bot) if c.name == name), None)
    if command is None:
        raise BadCommand(f"unknown command {name}")
    try:
        guild = api_context.build(bot, context)
    except api_context.ContextError as error:
        raise BadCommand(str(error)) from None
    channel = guild.get_channel(channel_id)
    if channel is None:
        raise BadCommand("the channel is missing from context.channels")
    # /import reads the channel itself, as the bot: it only works where the bot can read.
    if name == "import":
        target = guild.get_channel(int(options.get("channel") or 0))
        if target is None or target._real is None:
            raise BadCommand("markovbot cannot read that channel itself; use /import, which reads it from your client")
    author = await member(guild, user_id)

    kwargs: dict[str, Any] = {}
    for option in command.options:
        value = options.get(option.name)
        if value is None or value == "":
            if option.required:
                raise BadCommand(f"{option.name} is required")
            kwargs[option._parameter_name] = option.default
        else:
            kwargs[option._parameter_name] = await _argument(guild, option, value)

    capture = Capture()
    ctx = CaptureContext(bot, command, guild, channel, author, capture)
    print(f"api: {author.name} runs /{name} in {guild.name}")

    async def invoke() -> None:
        API_CALL.set(capture)
        i18n.REQUESTED.set(language)
        if command.cog is not None:
            await command.callback(command.cog, ctx, **kwargs)
        else:
            await command.callback(ctx, **kwargs)

    job = Job(id=uuid.uuid4().hex, command=name, capture=capture,
              task=asyncio.get_running_loop().create_task(invoke(), context=contextvars.copy_context()))

    def finished(task: asyncio.Task) -> None:
        job.finished = time.time()
        if not task.cancelled() and task.exception() is not None:
            error = task.exception()
            job.error = str(error) if isinstance(error, (SendRefused, BadCommand)) else "the command failed"
            print(f"api: /{name} failed: {error!r}")

    job.task.add_done_callback(finished)
    _prune()
    JOBS[job.id] = job
    try:
        await asyncio.wait_for(asyncio.shield(job.task), WAIT_SECONDS)
    except asyncio.TimeoutError:
        pass
    except Exception:
        pass  # recorded by finished()
    return job


class NoPage(LookupError):
    pass


async def page(job_id: str, message_id: str, number: int) -> dict:
    """Page ``number`` (from 0) of a paged answer, such as /search's, as
    the client would see it after turning to it; the first page is the
    job's own message."""
    job = JOBS.get(job_id)
    if job is None:
        raise NoPage("unknown or expired job; run the command again")
    message = next((m for m in job.capture.messages if str(m.id) == message_id and not m.deleted), None)
    if message is None or not hasattr(message.view, "render_page"):
        raise NoPage("that message has no pages")
    count = message.page_count
    if not 0 <= number < count:
        raise NoPage(f"page must be between 0 and {count - 1}")
    token = API_CALL.set(job.capture)
    try:
        file = await message.view.render_page(number)
    finally:
        API_CALL.reset(token)
    return {"page": number, "pages": count, "file": _file(file)}
