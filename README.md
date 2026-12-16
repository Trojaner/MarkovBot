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

Every message is stored with what came with it: attachments, embeds, stickers, mentions, the reply target, polls and so on (`messages.metadata`, in Discord's field names; files are not downloaded). Messages from bots and webhooks and from Discord itself (joins, pins, boosts) are stored too and marked in `messages.kind`. `/search` also finds bots' messages, the other commands use them only when the bot is the user you pick, and no command uses Discord's own.

An import also reads the profile of everyone who wrote in the channel, once per person, which adds about two seconds for each. Usernames, display names and avatars are kept in `user_profiles`, nicknames and server avatars in `user_server_profiles`, and avatar images in `user_avatars`. Profiles are updated from every message and reaction after that.

After that, new messages in imported channels are stored as they are posted (`LIVE_INGEST`), edits are applied and deleted messages are excluded (kept in the database but never used). Reading a channel again also marks stored messages that Discord no longer has as deleted. Who reacted to which message is stored too, during the import and as people add and remove reactions. The import needs one request per emoji on a message for that, about one a second, so channels with many reactions take longer. For messages imported before reactions, metadata and bots' messages were stored, run `/import` with a `period`, such as `2024`, `last 6 months` or `all time` (the same formats as `/trends`, see [Games and insights](#games-and-insights)). It reads that period of the channel again, and adds what is missing. After a lost connection or a restart it continues on its own. If it stopped with an error, run `/import` for the channel with `continue` set to True and it goes on from there, without you having to know the date. `continue` only applies to the channel's last `period` import. After downtime the bot imports what it missed in each channel automatically.

Custom emojis and stickers are stored with their images, in `custom_emojis` and `stickers`, whenever someone writes, reacts with or sends one: in live messages, during an import and through the ingestion API. A client can also send the full lists of its servers (`POST /api/expressions`); `guild_id` then holds the server each one belongs to. Each image is downloaded once. Emojis are WebP, stickers PNG, GIF or Lottie JSON (`stickers.format`, Discord's numbering). `image` stays null for one that Discord no longer has.

An import does not ask who reacted where the stored people already add up to Discord's count, for example because live ingestion or another client stored them.

### Ingestion API

Messages collected outside the bot (for example by a client-side importer for channels the bot cannot see) can be sent to a small HTTP API. It writes to the same tables and mirror as `/import`. Copy `api.example.toml` to `api.toml` (not committed) and set a long random key; without the file the API stays off. The Docker image includes `api.toml` when it exists and docker-compose publishes port 8787.

Every route except the health check needs `Authorization: Bearer <key>`:

- `GET /api/health`: `{"ok": true}`.
- `GET /api/channels/<channel id>`: `{"channel_id", "count", "latest_message_id"}`, what is already stored, so an importer can resume.
- `GET /api/channels/<channel id>/authors?limit=10`: `{"channel_id", "count", "authors": [{"user_id", "count", "name", "avatar"}]}`, the stored message count and the people with the most stored messages (limit 1-25). `name` and `avatar` (a data URL) come from the stored profiles and are null for people without one.
- `POST /api/channels/latest`: `{"channel_ids": ["..."]}`, at most 1,000. It returns `{"latest": {"<channel id>": "<message id>"}}`, the newest stored message of each channel, deleted ones included. Channels without messages are left out.
- `POST /api/messages`: `{"messages": [{"id", "guild_id", "channel_id", "author_id", "content", "timestamp", "raw"}], "complete": false, "span": {"channel_id", "after", "until"}}`. IDs are snowflake strings, `timestamp` is ISO 8601 and there are at most 500 messages per request. `raw` (optional) is the message as Discord sent it: its kind, its metadata and the people in it come from there. Messages already stored get changed text and missing metadata. `span` (optional) says that the body holds every message the channel has after `after` up to and including `until`, so stored ones that are not in it are marked as deleted. It returns `{"received", "inserted", "deleted"}`. Send `"complete": true` with the last batch to start embedding the new messages.
- `POST /api/deletions`: `{"message_ids": ["..."]}`, messages that were deleted, at most 1,000 per request. It returns `{"received", "deleted"}`.
- `POST /api/profiles`: `{"users": [...], "members": [...]}`, Discord's user objects, and member objects with `guild_id` and `user_id`, at most 1,000 of each. Fields that are left out keep their stored value. It returns `{"users", "members"}`.
- `POST /api/expressions`: `{"emojis": [{"id", "name", "animated", "guild_id"}], "stickers": [{"id", "name", "format_type", "guild_id"}]}`, the custom emojis and stickers of servers, at most 1,000 of each. Their images are downloaded afterwards, and a known one gets its current name. It returns `{"received", "saved"}`, where `saved` counts new and changed ones.
- `POST /api/reactions`: `{"reactions": [{"type": "add", "message_id", "guild_id", "channel_id", "user_id", "emoji": {"id", "name", "animated"}}]}`, who reacted to which message. `type` is `add` or `remove`, `emoji` is Discord's partial emoji (`id` is null for a plain character). Entries are applied in order, at most 1,000 per request. A removal without `user_id` covers everyone, and without `emoji` every emoji on the message. It returns `{"received"}`.
  `counts` (optional, `[{"message_id", "emoji", "count"}]`) is how many reactions Discord counts for emojis whose people are now all stored, bots included.
- `POST /api/reactions/known`: `{"counts": [{"message_id", "emoji", "count"}]}`, at most 1,000. It returns `{"known": [true, ...]}` in the same order: whether everyone behind that count is stored, so an importer can skip asking Discord.
- `POST /api/period`: `{"period": "last 30 days", "language": "en"}`, a date range in the formats the insight commands take, as message ids: `{"label", "first_message_id", "end_message_id"}`. The period holds the ids from the first up to but not including the end; null means open on that side.

Running commands for a client that shows the results itself (the MarkovImport Vencord plugin). Nothing is posted to Discord: the command runs with a stand-in for the interaction that records what it would reply or send, the impersonation webhook only records the text, and while such a command runs every Discord request from the bot other than a GET is refused.

- `GET /api/commands`: `{"commands": [{"name", "description", "display", "options": [{"name", "description", "type", "required", "choices"}]}], "languages": {"en": "English", "tr": "Türkçe"}}`, every slash command except `/guess` and `/language` (a client picks its own language per request instead). `type` is Discord's option type. `display` is `image` (answers), `message` (`/import`, `/embed`) or `impersonation` (`/impersonate`, `/impersonate-reply`, `/hive`, `/impersonate-topic`).
- `POST /api/commands/<name>`: `{"channel_id", "user_id", "options": {"<option>": value}, "context": {...}, "language": "tr"}`. `language` is optional and replaces the server's language for this command. `user_id` is who runs it (owner checks apply to them), users and channels are passed as IDs. Commands work on the stored data of the server in `context`, whether or not the bot is a member there: `context` is `{"guild": {"id", "name", "icon_url"}, "channels": [{"id", "name"}], "members": [{"id", "name", "global_name", "nick", "avatar_url"}], "messages": [{"id", "channel_id", "author_id", "content"}]}`, the server as the client sees it (at most 2,000 channels, 10,000 members and 50 messages; avatar and icon URLs must be on Discord's CDN). `members` may be left out: people are then named by their stored profiles. Other names and the message to reply to come from it; where the bot is in the server, its own view fills in the rest. `/import` still reads with the bot and is refused for channels the bot cannot read. It answers within about 25 seconds with `{"job_id", "command", "display", "done", "error", "messages": [{"id", "content", "embeds", "files": [{"filename", "content_type", "data"}], "ephemeral", "pages"}], "impersonations": [{"text", "user_id", "user", "hive_name", "reply_to"}]}`. Embeds are in Discord's JSON format and files are base64; an answer command's result is one message holding its image card (`<command>.png`) and no embed. While `done` is false, poll the job.
- `GET /api/jobs/<job id>`: the same object as it stands. Jobs are kept for an hour after they finish.
- `GET /api/jobs/<job id>/messages/<message id>/pages/<page>`: `{"page", "pages", "file"}`, page `page` (from 0) of a message whose `pages` is above 1, such as `/search` results ten per page. `file` holds that page's image card.
- `POST /api/guess`: `{"guild_id", "user_id", "context", "language"}` starts a `/guess` round for one player: `{"round_id", "title", "content", "options": [{"user_id", "name", "avatar"}]}`.
- `POST /api/guess/<round id>`: `{"user_id", "choice"}` answers it: `{"correct", "card", "author_id", "choice", "guild_id", "channel_id", "message_id", "timestamp"}`, where `card` is the answer as a base64 PNG card, and the score counts for `/guess-leaderboard`.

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

Run `/embed` (bot owner only) to embed all imported messages. Texts are batched by token budget (`EMBEDDING_TOKEN_BUDGET`) rather than row count, and accelerator memory is released after each run. Progress is reported in the reply; the backfill is resumable, so interruptions are harmless. `SEMANTIC_AUTO_EMBED` (enabled by default) controls all automatic embedding: both the backfill that starts after every `/import` and the periodic background pass that picks up new messages. Disable it and messages are only embedded when you run `/embed`. Embedding also builds a per-user style profile (used by `/soulmate`) for every user with at least 30 embedded messages. `/whosaidit` and `/altdetector` use separate style models that the bot trains in the background from the local mirror, at startup and again once a server's message count has grown by 10% or the models are six hours old (a few minutes per large server; one server at a time).

### Semantic commands

- `/embed` — owner only. Sets up the schema if needed and embeds all messages that have not been processed yet, marking duplicates and refreshing style profiles.
- `/impersonate-topic <user> <topic>` — like `/impersonate`, but builds the Markov chain only from the user's messages that are semantically about the given topic, so the generated message stays on topic.
- `/search <query> [user] [channel] [sort] [period] [similarity]` — semantic search over the imported messages; finds messages by meaning and by the words in them. Answers publicly with the total number of results, a chart of matches over time and the results ten per page, with buttons to turn pages. A message counts as a result when it contains every query word: as a whole word, drawn out (`hiii` for `hi`) or, for words of 3+ characters, as the start or end of one. Short messages and repeats count too. Messages of three or more words are also results when they are semantically closer to the query than the query's own baseline (at least 0.855 similarity); `similarity` (0.5–1) replaces that cut. By relevance, messages that are nothing but the query come first, then whole-word matches, then drawn-out and partial ones, then matches by meaning; messages too short for a similarity score show none. `sort` orders the results by relevance (default) or newest/oldest first; `period` takes the same formats as the insight commands and defaults to the last year. Optionally restrict to one user and/or channel.
- `/whosaidit <phrase>` — guesses which users would most plausibly say the given phrase, with a probability for each. A classifier over character and word n-grams, trained on the 256 most active users' messages, picks up spelling, punctuation, casing and slang. When the top guess is under 30%, the reply says so.
- `/soulmate <user>` — finds the users whose overall writing style is most similar to the given user's.
- `/altdetector [threshold] [user]` — lists up to 10 user pairs whose writing stands out as alike, labelled strong or possible — a hint for alt accounts, not proof. Each user's profile combines character n-grams, vocabulary, their embedding centroid and surface habits (message length, casing, punctuation, emoji, laughter). Pairs are ranked after discounting users who resemble everyone. `threshold` is the number of messages each account needs to be listed (default and minimum 30). With `user`, it shows that user's likely alts instead: at most three, only those that clearly stand out and are among the user's closest profiles. Each one comes with an explanation: how the pair ranks overall and on spelling, vocabulary, topics and habits; habits they share to an unusual degree; when each account was active and at what hours; the channels they share; words they both lean on; and their most similar pairs of messages.
- `/topics [channel] [days]` — clusters a sample of the server's messages and shows what the server (or one channel, optionally only the last N days) talks about, with an example message per topic.
- `/stats <user> [topic]` — an image card for a user: message count and rank, an archetype from their strongest habits, peak hour, reply speed and streak; their three most used emojis with how often they wrote each in messages and gave it as a reaction; signature words and phrases, catchphrases, recent words and language mix; embedding topics with their momentum, their most characteristic message, style twin, distinctiveness and topic range. With a topic it shows how much the user talks about it compared to the server average, plus their closest real message on it.

### Games and insights

Every command that answers a question (`/stats`, `/activity`, `/wrapped`, `/leaderboard`, `/trend`, `/trends`, `/compare`,
`/similar`, `/on-this-day`, `/search`, `/whosaidit`, `/soulmate`, `/altdetector`, `/topics`, `/guess-leaderboard`) replies
with an image card in one typographic style (serif display type for titles, quotes and figures, avatars, meters, its chart)
instead of an embed, so the HTTP API returns the same image the server sees. Cards have no clickable mentions or jump
links. Names and text in any script show as typed, with symbols, math letters and emoji (as Twemoji, like Discord); each
person's @username stands next to their name, and in place of a name made only of invisible characters.

- `/guess` — shows a real message; everyone has 30 seconds to pick its author from four buttons (decoys are the people with the most similar writing style). `/guess-leaderboard` shows the top players.
- `/wrapped [user] [period]` — a recap: message count and rank, active days and longest streak, peak hours and days, top channels and topics, signature words and phrases, most repeated message, style twin and first message, with an activity chart. Without a user it recaps the whole server (top talkers, busiest day, words of the period). Defaults to this year.
- `/leaderboard [period] [channel]` — the ten people with the most messages in the server or one channel, with a chart of each one's running total over time labelled with their avatar and name, their counts and share of all messages. Defaults to all time.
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
