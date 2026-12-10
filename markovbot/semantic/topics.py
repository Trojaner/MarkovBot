"""Topic overview: cluster a sample of embedded messages and label the
clusters with their most frequent keywords."""

from __future__ import annotations

import asyncio
import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING

import discord

from .. import i18n
from ..i18n import Strings
from ..insights import poster
from ..markov import generator
from ..util import ephemeral_notice, is_blocked, safe_defer, try_message

if TYPE_CHECKING:
    import numpy as np

    from ..bot import MarkovBot

SAMPLE_LIMIT = 20000
MIN_SAMPLE_SIZE = 200
MAX_CLUSTER_FIELDS = 8
LABEL_TOKENS = 3
MIN_TOKEN_LENGTH = 3
EXAMPLE_MAX_CHARS = 90

_word = re.compile(r"\w+")

T = Strings({
    "server_only": ("Cannot run command here.", "Bu komut burada çalışmaz."),
    "semantic_unavailable": (
        "Semantic features are not set up on this server's database"
        " — ask the bot owner to run /embed.",
        "Anlamsal özellikler bu sunucunun veritabanında kurulu değil"
        " — bot sahibinden /embed çalıştırmasını iste.",
    ),
    "not_enough": (
        "Not enough embedded messages yet (need at least {min}).",
        "Henüz yeterince gömülmüş mesaj yok (en az {min} gerekiyor).",
    ),
    "deps_missing": (
        "Semantic model dependencies are not installed"
        " — ask the bot owner to install them.",
        "Anlamsal model bağımlılıkları kurulu değil"
        " — bot sahibinden kurmasını iste.",
    ),
    "no_keywords": ("(no keywords)", "(anahtar kelime yok)"),
    "kicker": ("Topics", "Konular"),
    "subtitle": ("What the server talks about", "Sunucu nelerden bahsediyor"),
    "last_days": ("last {days} days", "son {days} gün"),
    "messages": ("{count} messages", "{count} mesaj"),
    "footer": (
        "Sampled {sample} of {total} embedded messages",
        "{total} gömülmüş mesajdan {sample} tanesi örneklendi",
    ),
})


@dataclass
class Topic:
    label: str
    size: int
    example: str
    center: "np.ndarray"


def cluster_topics(
    contents: list[str],
    matrix: "np.ndarray",
    stopwords: frozenset[str],
    k: int | None = None,
    lang: str = "en",
) -> list[Topic]:
    """Cluster messages by embedding and label each cluster with its most
    distinctive keywords; largest first. Runs in a thread. ``lang`` only
    affects the placeholder label of a cluster without keywords."""
    import numpy as np
    from sklearn.cluster import MiniBatchKMeans

    matrix = np.asarray(matrix, dtype=np.float32)
    if k is None:
        k = min(10, max(4, round((len(contents) / 100) ** 0.5)))
    kmeans = MiniBatchKMeans(
        n_clusters=k, n_init="auto", random_state=42, batch_size=2048
    )
    labels = kmeans.fit_predict(matrix)

    tokenized = [
        [
            token
            for token in _word.findall(content.lower())
            if len(token) >= MIN_TOKEN_LENGTH
            and token not in stopwords
            and not token.isdigit()  # ids inside mentions
        ]
        for content in contents
    ]
    corpus_counts: Counter[str] = Counter()
    for tokens in tokenized:
        corpus_counts.update(tokens)

    topics: list[Topic] = []
    for cluster in range(k):
        indices = np.flatnonzero(labels == cluster)
        if indices.size == 0:
            continue

        counts: Counter[str] = Counter()
        for index in indices:
            counts.update(tokenized[int(index)])
        # Weight counts by distinctiveness for this cluster relative to
        # the whole sample, or ubiquitous filler words (slang that
        # stopword lists miss) end up labeling every cluster.
        top = sorted(
            (token for token, count in counts.items() if count >= 3),
            key=lambda token: counts[token]
            * (counts[token] / corpus_counts[token]),
            reverse=True,
        )[:LABEL_TOKENS]
        label = " · ".join(top) or T(lang, "no_keywords")

        center = kmeans.cluster_centers_[cluster]
        distances = np.linalg.norm(matrix[indices] - center, axis=1)
        example = contents[int(indices[int(np.argmin(distances))])]
        topics.append(Topic(label, int(indices.size), example, center))

    topics.sort(key=lambda topic: topic.size, reverse=True)
    return topics


def _cluster(
    contents: list[str],
    matrix: "np.ndarray",
    stopwords: frozenset[str],
    lang: str = "en",
) -> list[tuple[str, int, str]]:
    """(label, size, example) per cluster, largest first."""
    return [
        (topic.label, topic.size, topic.example)
        for topic in cluster_topics(contents, matrix, stopwords, lang=lang)
    ]


class TopicsCog(discord.Cog):
    def __init__(self, bot: "MarkovBot") -> None:
        self.bot = bot

    @discord.slash_command(
        name="topics", description="What does this server talk about?"
    )
    @discord.option(
        "channel",
        discord.TextChannel,
        description="Only include messages from this channel.",
        required=False,
        default=None,
    )
    @discord.option(
        "days",
        int,
        description="Only include messages from the last N days.",
        required=False,
        default=None,
        min_value=1,
        max_value=3650,
    )
    async def topics(
        self,
        ctx: discord.ApplicationContext,
        channel: discord.TextChannel | None,
        days: int | None,
    ) -> None:
        if not await safe_defer(ctx):
            return
        if is_blocked(self.bot, ctx):
            await try_message(ctx.delete(), "delete deferred reply")
            return

        lang = i18n.of(self.bot, ctx)
        guild = ctx.guild
        if guild is None:
            await ephemeral_notice(ctx, T(lang, "server_only"))
            return

        if not self.bot.semantic.available:
            await ephemeral_notice(ctx, T(lang, "semantic_unavailable"))
            return

        since = None
        if days is not None:
            since = datetime.now(timezone.utc).replace(
                tzinfo=None
            ) - timedelta(days=days)

        if not self.bot.semantic.ready:
            await ephemeral_notice(ctx, self.bot.semantic.warming_up_notice(lang))
            return

        contents, matrix = await self.bot.semantic.sample_embeddings(
            guild.id,
            channel_id=channel.id if channel else None,
            since=since,
            limit=SAMPLE_LIMIT,
        )
        if len(contents) < MIN_SAMPLE_SIZE:
            await ephemeral_notice(
                ctx, T(lang, "not_enough", min=i18n.num(lang, MIN_SAMPLE_SIZE))
            )
            return

        print(
            f"{ctx.author.name} requests topics in {guild.name}"
            f" (channel {channel.name if channel else '<all>'},"
            f" days {days if days is not None else '<all>'},"
            f" sample {len(contents)})"
        )

        stopwords = generator.load_stopwords(
            self.bot.config.tokenizer_languages
        )
        try:
            clusters = await asyncio.to_thread(
                _cluster, contents, matrix, stopwords, lang
            )
        except ImportError as exc:
            print(f"/topics: clustering dependencies missing: {exc}")
            await ephemeral_notice(ctx, T(lang, "deps_missing"))
            return

        total_embedded = await self.bot.semantic.embedded_count(guild.id)

        shown = clusters[:MAX_CLUSTER_FIELDS]
        biggest = max((count for _, count, _ in shown), default=1)
        rows = [
            poster.Row(
                label,
                i18n.pct(lang, count / len(contents)),
                count / biggest,
                T(lang, "messages", count=i18n.num(lang, count)),
                quote=f"“{poster.plain(example, guild, lang)[:EXAMPLE_MAX_CHARS * 2]}”",
            )
            for label, count, example in shown
        ]
        scope = " · ".join(
            part for part in (
                f"#{channel.name}" if channel else "",
                T(lang, "last_days", days=i18n.num(lang, days)) if days is not None else "",
            ) if part
        )
        card = poster.Poster(
            "topics",
            f"{T(lang, 'kicker')}  ·  {guild.name}",
            T(lang, "subtitle"),
            subtitle=scope,
            blocks=[
                poster.Ranking("", rows),
                poster.Note(T(
                    lang,
                    "footer",
                    sample=i18n.num(lang, len(contents)),
                    total=i18n.num(lang, total_embedded),
                )),
            ],
            lang=lang,
        )
        await poster.send(ctx, card, "send topics overview")
