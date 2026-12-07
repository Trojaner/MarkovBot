# Discord Markov Impostor Bot

![image](https://github.com/Trojaner/MarkovBot/assets/1809172/82320a9e-0390-45b4-8826-f5f0b31b30a3)
![image](https://github.com/Trojaner/MarkovBot/assets/1809172/e050de91-a376-41f7-9f24-f34621131ffc)


This bot can impersonate any Discord user's unique writing style. It can generate text based on prompts or it can be completely random.

As this bot needs to save all channel messages when importing it cannot be a public bot for privacy reasons. You must self-host it to use it on your own servers.

The bot is written in Python on top of [Pycord](https://github.com/pycord-development/pycord). Text generation uses a custom variable-order Markov chain (orders 2-4) with frequency-weighted sampling, stupid backoff and explicit message-boundary modeling; all contexts are hash-indexed so generation runs in constant time per token.

## Required permissions / intents

The bot needs the "Message Content" intent as it must be able to grab new messages.
It also needs the following permissions:

- Read Messages/View Channels
- Send Messages
- Read Message History
- Manage Webhooks for channels where it can auto-reply or impersonate users
- Add Reactions and Embed Links (for the "said before" replies and command results)
- Attach Files (charts)

## How to run

### Setting up the database

Run the migration.sql file inside the db folder. If you are not using postgresql create a similar table manually instead. The bot also applies the (additive, idempotent) schema changes itself on startup.

### How data flows

PostgreSQL is the source of truth, but every read the bot does is served from a **local mirror** (`MIRROR_DIR`, default `~/.cache/markovbot`): a SQLite copy of the messages plus a memory-mapped float16 matrix of their embeddings. This keeps commands fast even when the database is far away (high latency, low bandwidth):

- The mirror is seeded once from PostgreSQL (resumable), then kept current by write-through (imports and the embedding backfill update it as they write) and a periodic delta sync on the `seq` columns for rows written by anything else.
- Markov chains are built and walked by a native extension (`native/`, Rust via PyO3) over a pre-tokenized corpus: milliseconds per chain instead of downloading and re-tokenizing every message.
- Semantic search, topic samples, style profiles and duplicate detection are exact scans over the local embedding matrix; PostgreSQL only receives writes.

Delete `MIRROR_DIR` to force a full re-seed.

### Setting up the environment

Create an .env file in the project's root directory with the following content (or pass as environment variables):

```
DISCORD_CLIENT_TOKEN="<your token>"
CONNECTION_STRING="<connection string>" # e.g. "postgres://postgres@localhost:5432/markov"
BOT_OWNER_ID="<your discord id>" # restricts /import command

# Optional:
# TOKENIZER_LANGUAGE="en,tr"        # stopword languages for /stats (ISO 639-1 or 639-3 codes)
# TOKENIZER_PATTERN="..."           # custom token regex (supports \p{...} classes)
# PROXY_URL="http://host:1081"      # proxy for ALL Discord traffic (REST, gateway,
#                                   # webhooks, interactions). Supports
#                                   # http://user:pass@host:port and socks5://host:port.
#                                   # Falls back to HTTPS_PROXY / HTTP_PROXY / ALL_PROXY.
# BLOCKED_USER_IDS="123,456"        # users that cannot use the bot

# Optional, semantic features (see "Semantic features" below):
# EMBEDDING_MODEL="intfloat/multilingual-e5-small"
#                                   # sentence-transformers model; must
#                                   # produce 384-dimension embeddings
# EMBEDDING_DEVICE="cpu"            # torch device ("cpu", "cuda", ...);
#                                   # auto-detected when unset
# EMBEDDING_TOKEN_BUDGET="4096"     # max rows x padded tokens per model
#                                   # call; bounds accelerator memory
# EMBEDDING_BATCH_SIZE="512"        # max texts per model call
# SEMANTIC_IGNORED_USER_IDS="123"   # users excluded from semantic results
#                                   # (search, rankings, topic samples)
#                                   # unless a command targets them directly
# SEMANTIC_AUTO_EMBED="true"        # embed new messages automatically
#                                   # in the background (1/true/yes/on)
# DUPLICATE_SIMILARITY="0.97"       # cosine similarity above which two
#                                   # messages count as duplicates
# MIRROR_DIR="~/.cache/markovbot"   # local mirror location
# MIRROR_SYNC_INTERVAL="300"        # seconds between delta syncs
# LIVE_INGEST="imported"            # store new messages as they are posted:
#                                   # "imported" (channels imported before),
#                                   # "all" (every visible channel) or "off"
# SAID_BEFORE="true"                # reply with ♻️ when someone repeats
#                                   # something said before in the server
# SAID_BEFORE_USER_COOLDOWN="7200"  # seconds before the same person can
#                                   # trigger it again
# SAID_BEFORE_GUILD_COOLDOWN="900"  # seconds between triggers per server
# SAID_BEFORE_SIMILARITY="0.90"     # embedding similarity for a repeat
# SAID_BEFORE_OVERLAP="0.7"         # share of words both messages share
# SAID_BEFORE_INFO_PERCENTILE="60"  # only messages more informative than
#                                   # this percentile of the server's
#                                   # messages qualify (filters "ok", "lol")
# DISPLAY_TIMEZONE="Europe/Istanbul" # time zone for dates, hours and
#                                   # periods in insight commands
```

### Running locally

Requires Python 3.11+ and a Rust toolchain (for the native extension).

```
python -m venv .venv
. .venv/bin/activate
pip install .
python -m markovbot
```

For development, `pip install maturin && maturin develop --release` builds the extension in place; `pytest` runs the tests (the native chain is checked against the original Python implementation in `tests/reference_chain.py`). `python scripts/mirror_sync.py` applies the migration and seeds/updates the mirror without starting the bot.

### Running with Docker

```
docker compose up --build -d
```

The image builds the native extension in a Rust build stage; the mirror lives in the `mirror` volume.

Note: containers cannot use the host GPU on macOS (and need extra setup
for CUDA on Linux), so embedding for the semantic features runs on the
CPU inside Docker. For GPU-accelerated embedding (Apple Silicon via MPS
or NVIDIA via CUDA), run the bot natively instead.

### Import messages

Run `/import \<channel\>` to import messages from a channel.  
The more messages you have, the better the results are. Avoid importing gibberish from e.g. #bot-commands channels.  
Regardless of that the bot will try to filter out unparsable messages like links or messages that seem like bot commands.

After that, new messages in imported channels are stored as they are posted (`LIVE_INGEST`), edits are applied and deleted messages are excluded (kept in the database but never used). After downtime the bot imports what it missed in each channel automatically.

### Ingestion API

Messages collected outside the bot (for example by a client-side importer for channels the bot cannot see) can be sent to a small HTTP API. It writes to the same tables and mirror as `/import`. Copy `api.example.toml` to `api.toml` (not committed) and set a long random key; without the file the API stays off. The Docker image includes `api.toml` when it exists and docker-compose publishes port 8787.

Every route except the health check needs `Authorization: Bearer <key>`:

- `GET /api/health`: `{"ok": true}`.
- `GET /api/channels/<channel id>`: `{"channel_id", "count", "latest_message_id"}`, what is already stored, so an importer can resume.
- `GET /api/channels/<channel id>/authors?limit=10`: `{"channel_id", "count", "authors": [{"user_id", "count"}]}`, the stored message count and the authors with the most stored messages (limit 1-25).
- `POST /api/messages`: `{"messages": [{"id", "guild_id", "channel_id", "author_id", "content", "timestamp"}], "complete": false}`. IDs are snowflake strings, `timestamp` is ISO 8601 and there are at most 500 messages per request. Messages already stored are skipped. It returns `{"received", "inserted"}`. Send `"complete": true` with the last batch to start embedding the new messages.

## Using the bot

### Impersonate Users

After importing you can impersonate any user using the `/impersonate <user> [query]` command.  
The query parameter is optional and can be a word that the generated message should start with.

### Reply to Messages

`/impersonate-reply <user> [message] [query]` works like `/impersonate`, but sends the generated message as a reply. The message parameter takes a message link or ID from the current channel and defaults to the newest message. When the semantic features are set up, the reply is generated from the user's messages closest in meaning to the target message and seeded with its distinctive words, so it answers on topic (falling back to the user's full chain when there is too little material). Since Discord webhooks cannot send real replies, the impersonated message carries a small quote of the target message with a jump link instead.

### Hive Mind
You can also use `/hive [query]` where the bot impersonates the whole discord server as if it was a single person.

## Semantic features

On top of the Markov chains the bot can embed every imported message with a multilingual sentence-transformers model (default: `intfloat/multilingual-e5-small`, works for e.g. English and Turkish alike) and store the vectors in PostgreSQL (and the local mirror). This enables semantic search, topic-focused impersonation, writing-style matching and topic overviews. Embeddings also detect near-duplicate messages (copypasta, spam), which are then excluded from the Markov corpora so they cannot dominate generation.

### Requirements

- The [pgvector](https://github.com/pgvector/pgvector) extension, version 0.7 or newer, must be installed on the database server.
- The extension must be enabled once by a superuser: `CREATE EXTENSION IF NOT EXISTS vector;` (the bot tries this itself on startup and prints instructions if it lacks the permission). The full schema is in `db/migration.sql`.
- The Python dependencies (`sentence-transformers`, `torch`, `pgvector`, `scikit-learn`) are installed with the bot. Note that torch makes the Docker image considerably larger. When running with Docker, mount a volume for the Hugging Face model cache (e.g. `~/.cache/huggingface` or set `HF_HOME`) so the embedding model is not re-downloaded on every container start.

If pgvector or the model dependencies are missing, all regular features keep working; only the semantic commands are disabled.

### Embedding messages

Run `/embed` (bot owner only) to embed all imported messages. Texts are batched by token budget (`EMBEDDING_TOKEN_BUDGET`) rather than row count, and accelerator memory is released after each run. Progress is reported in the reply; the backfill is resumable, so interruptions are harmless. `SEMANTIC_AUTO_EMBED` (enabled by default) controls all automatic embedding: both the backfill that starts after every `/import` and the periodic background pass that picks up new messages. Disable it and messages are only embedded when you run `/embed`. Embedding also builds a per-user style profile (used by `/whosaidit` and `/soulmate`) for every user with at least 30 embedded messages.

### Semantic commands

- `/embed` — owner only. Sets up the schema if needed and embeds all messages that have not been processed yet, marking duplicates and refreshing style profiles.
- `/impersonate-topic <user> <topic>` — like `/impersonate`, but builds the Markov chain only from the user's messages that are semantically about the given topic, so the generated message stays on topic.
- `/search <query> [user] [channel]` — semantic search over the imported messages; finds messages by meaning, not keywords. Results (with jump links) are only shown to you. Optionally restrict to one user and/or channel.
- `/whosaidit <phrase>` — guesses which users would most plausibly say the given phrase by comparing it against everyone's writing-style profile.
- `/soulmate <user>` — finds the users whose overall writing style is most similar to the given user's.
- `/altdetector [threshold]` — lists user pairs whose writing styles match above the threshold (default 90%) — a hint for alt accounts, not proof.
- `/topics [channel] [days]` — clusters a sample of the server's messages and shows what the server (or one channel, optionally only the last N days) talks about, with an example message per topic.
- `/stats <user> [topic]` — an image card for a user: message count and rank, an archetype from their strongest habits, peak hour, reply speed and streak; signature words and phrases, catchphrases, recent words and language mix; embedding topics with their momentum, their most characteristic message, style twin, distinctiveness and topic range. With a topic it shows how much the user talks about it compared to the server average, plus their closest real message on it.

### Games and insights

- `/guess` — shows a real message; everyone has 30 seconds to pick its author from four buttons (decoys are the people with the most similar writing style). `/guess-leaderboard` shows the top players.
- `/wrapped [user] [period]` — a recap: message count and rank, active days and longest streak, peak hours and days, top channels and topics, signature words and phrases, most repeated message, style twin and first message, with an activity chart. Without a user it recaps the whole server (top talkers, busiest day, words of the period). Defaults to this year.
- `/activity <user> [period]` — an image card of when a user talks: volume over time split into eras, a weekday × hour heatmap with an hourly profile, conversation habits (reply speed, openers and closers, sessions, burstiness, who they talk with most) and a 24-hour clock of their day against the server's. Defaults to all time.
- `/trend <topic> [user] [period]` — how much the server talks about a topic over time, as a share of messages, plus who talks about it most (and how much more than average), with a chart of the server and the top people (or the chosen user).
- `/trends [user] [period]` — the main topics of a period and whether each is rising, fading or steady, with a chart of their shares over time. Defaults to the last 12 months.
- `/compare <first> <second> [period]` — two people side by side: activity, peak hours, words per message, distinctive words, style similarity, topic overlap, active-hours overlap and their most alike pair of messages, with an hourly activity chart.
- `/similar <message or text> [user] [channel]` — messages that mean the same as a given message (link or ID) or text.
- `/on-this-day [date] [user]` — messages from this calendar day in earlier years.
- **Said before** — not a command: when someone posts something that was already said in the server, the bot reacts with ♻️ and replies with how many times and a few earlier examples. Generic messages are filtered automatically (by how informative their words are in this server), and per-person and per-server cooldowns keep it rare.

Periods accept: `2024`, `2024-03`, `march 2024` (also Turkish month names), `q1 2024`, `today`, `this week/month/year`, `last week/month/year`, `7d`, `last 30 days`, `past 6 months`, `since 2023-06`, `before 2023`, and ranges like `2023..2024` or `jan 2024 to mar 2024`. Turkish phrasings work too: `bu yıl`, `geçen ay`, `son 30 gün`, `tüm zamanlar`, `2023'ten beri`, `2024'e kadar`.

### Language

- `/language <English|Türkçe>` — owner only (same rule as `/import`). Sets the language of everything the bot writes on this server: replies, notices, embeds and the generated images, including number and date formats. English is the default. Command names and descriptions stay in English.

## Todo:

- Randomly reply as random user (to questions?)
