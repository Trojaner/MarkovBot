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
        )
