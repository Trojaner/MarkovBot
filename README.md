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

## How to run

### Setting up the database

Run the migration.sql file inside the db folder. If you are not using postgresql create a similar table manually instead.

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
```

### Running locally

Requires Python 3.11+.

```
python -m venv .venv
. .venv/bin/activate
pip install .
python -m markovbot
```

### Running with Docker

```
docker compose up --build -d
```

### Import messages

Run `/import \<channel\>` to import messages from a channel.  
The more messages you have, the better the results are. Avoid importing gibberish from e.g. #bot-commands channels.  
Regardless of that the bot will try to filter out unparsable messages like links or messages that seem like bot commands.

## Using the bot

### Impersonate Users

After importing you can impersonate any user using the `/impersonate <user> [query]` command.  
The query parameter is optional and can be a word that the generated message should start with.

### Hive Mind
You can also use `/hive [query]` where the bot impersonates the whole discord server as if it was a single person.

## Todo:

- Periodic auto importing of messages
- Randomly reply as random user (to questions?)
