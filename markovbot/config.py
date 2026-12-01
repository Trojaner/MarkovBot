import os
from dataclasses import dataclass, field
from urllib.parse import unquote, urlsplit

_PROXY_ENV_VARS = (
    "PROXY_URL",
    "HTTPS_PROXY",
    "https_proxy",
    "HTTP_PROXY",
    "http_proxy",
    "ALL_PROXY",
    "all_proxy",
)


def _resolve_proxy() -> tuple[str | None, tuple[str, str] | None, str | None]:
    """Returns (sanitized url, (user, password) or None, raw url)."""
    raw = ""
    for var in _PROXY_ENV_VARS:
        value = os.environ.get(var, "").strip()
        if value:
            raw = value
            break
    if not raw:
        return None, None, None

    if "://" not in raw:
        raw = "http://" + raw

    parts = urlsplit(raw)
    auth = None
    if parts.username:
        auth = (unquote(parts.username), unquote(parts.password or ""))

    host = parts.hostname or ""
    netloc = host if parts.port is None else f"{host}:{parts.port}"
    sanitized = f"{parts.scheme or 'http'}://{netloc}"
    return sanitized, auth, raw


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name, "").strip().lower()
    if not value:
        return default
    return value in ("1", "true", "yes", "on")


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name, "").strip()
    if not value:
        return default
    try:
        return int(value)
    except ValueError:
        raise SystemExit(f"{name} must be an integer.")


def _env_float(name: str, default: float) -> float:
    value = os.environ.get(name, "").strip()
    if not value:
        return default
    try:
        return float(value)
    except ValueError:
        raise SystemExit(f"{name} must be a number.")


def _env_choice(name: str, default: str, choices: tuple[str, ...]) -> str:
    value = os.environ.get(name, "").strip().lower() or default
    if value not in choices:
        raise SystemExit(f"{name} must be one of: {', '.join(choices)}.")
    return value


def _env_timezone(name: str, default: str) -> str:
    from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

    value = os.environ.get(name, "").strip() or default
    try:
        ZoneInfo(value)
    except (ZoneInfoNotFoundError, ValueError):
        raise SystemExit(f"{name} must be an IANA time zone like Europe/Istanbul.")
    return value


@dataclass(frozen=True)
class Config:
    token: str
    connection_string: str
    bot_owner_id: str | None
    tokenizer_languages: tuple[str, ...]
    tokenizer_pattern: str | None
    proxy_url: str | None  # scheme://host:port, credentials stripped
    proxy_auth: tuple[str, str] | None
    proxy_raw: str | None  # as configured, may contain credentials
    blocked_user_ids: frozenset[str] = field(default_factory=frozenset)
    embedding_model: str = "intfloat/multilingual-e5-small"
    semantic_ignored_user_ids: frozenset[str] = frozenset()
    embedding_device: str | None = None
    embedding_batch_size: int = 512
    embedding_token_budget: int = 4096
    semantic_auto_embed: bool = True
    duplicate_similarity: float = 0.97
    mirror_dir: str = "~/.cache/markovbot"
    mirror_sync_interval: float = 300.0
    live_ingest: str = "imported"  # imported | all | off
    said_before: bool = True
    said_before_user_cooldown: float = 7200.0
    said_before_guild_cooldown: float = 900.0
    said_before_similarity: float = 0.90
    said_before_overlap: float = 0.7
    said_before_info_percentile: float = 60.0
    display_timezone: str = "Europe/Istanbul"  # GMT+3, no DST

    @classmethod
    def from_env(cls) -> "Config":
        token = os.environ.get("DISCORD_CLIENT_TOKEN", "").strip()
        if not token:
            raise SystemExit("DISCORD_CLIENT_TOKEN is not set.")

        connection_string = os.environ.get("CONNECTION_STRING", "").strip()
        if not connection_string:
            raise SystemExit("CONNECTION_STRING is not set.")

        languages = tuple(
            lang.strip()
            for lang in os.environ.get("TOKENIZER_LANGUAGE", "").split(",")
            if lang.strip()
        )

        blocked = frozenset(
            user_id.strip()
            for user_id in os.environ.get(
                "BLOCKED_USER_IDS", "349272550075006988"
            ).split(",")
            if user_id.strip()
        )

        proxy_url, proxy_auth, proxy_raw = _resolve_proxy()

        return cls(
            token=token,
            connection_string=connection_string,
            bot_owner_id=os.environ.get("BOT_OWNER_ID", "").strip() or None,
            tokenizer_languages=languages,
            tokenizer_pattern=os.environ.get("TOKENIZER_PATTERN", "").strip() or None,
            proxy_url=proxy_url,
            proxy_auth=proxy_auth,
            proxy_raw=proxy_raw,
            blocked_user_ids=blocked,
            embedding_model=os.environ.get("EMBEDDING_MODEL", "").strip()
            or "intfloat/multilingual-e5-small",
            embedding_device=os.environ.get("EMBEDDING_DEVICE", "").strip()
            or None,
            embedding_batch_size=_env_int("EMBEDDING_BATCH_SIZE", 512),
            embedding_token_budget=_env_int("EMBEDDING_TOKEN_BUDGET", 4096),
            semantic_ignored_user_ids=frozenset(
                user_id.strip()
                for user_id in os.environ.get(
                    "SEMANTIC_IGNORED_USER_IDS", ""
                ).split(",")
                if user_id.strip()
            ),
            semantic_auto_embed=_env_bool("SEMANTIC_AUTO_EMBED", True),
            duplicate_similarity=_env_float("DUPLICATE_SIMILARITY", 0.97),
            mirror_dir=os.environ.get("MIRROR_DIR", "").strip()
            or "~/.cache/markovbot",
            mirror_sync_interval=_env_float("MIRROR_SYNC_INTERVAL", 300.0),
            live_ingest=_env_choice("LIVE_INGEST", "imported", ("imported", "all", "off")),
            said_before=_env_bool("SAID_BEFORE", True),
            said_before_user_cooldown=_env_float("SAID_BEFORE_USER_COOLDOWN", 7200.0),
            said_before_guild_cooldown=_env_float("SAID_BEFORE_GUILD_COOLDOWN", 900.0),
            said_before_similarity=_env_float("SAID_BEFORE_SIMILARITY", 0.90),
            said_before_overlap=_env_float("SAID_BEFORE_OVERLAP", 0.7),
            said_before_info_percentile=_env_float("SAID_BEFORE_INFO_PERCENTILE", 60.0),
            display_timezone=_env_timezone("DISPLAY_TIMEZONE", "Europe/Istanbul"),
        )
