"""Topic overview: cluster a sample of embedded messages and label the
clusters with their most frequent keywords."""

from __future__ import annotations

import asyncio
import re
from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING

import discord

from .. import embeds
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


def _cluster(
    contents: list[str], matrix: "np.ndarray", stopwords: frozenset[str]
) -> list[tuple[str, int, str]]:
    """Cluster messages by embedding; returns (label, size, example) per
    cluster, largest first. Runs in a thread."""
    import numpy as np
    from sklearn.cluster import MiniBatchKMeans

    matrix = np.asarray(matrix, dtype=np.float32)
    k = min(10, max(4, round((len(contents) / 100) ** 0.5)))
    kmeans = MiniBatchKMeans(
        n_clusters=k, n_init="auto", random_state=42, batch_size=2048
    )
    labels = kmeans.fit_predict(matrix)

    tokenized = [
        [
            token
            for token in _word.findall(content.lower())
            if len(token) >= MIN_TOKEN_LENGTH and token not in stopwords
        ]
        for content in contents
    ]
    corpus_counts: Counter[str] = Counter()
    for tokens in tokenized:
        corpus_counts.update(tokens)

    clusters: list[tuple[str, int, str]] = []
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
        label = " · ".join(top) or "(no keywords)"

        center = kmeans.cluster_centers_[cluster]
        distances = np.linalg.norm(matrix[indices] - center, axis=1)
        example = contents[int(indices[int(np.argmin(distances))])]
        clusters.append((label, int(indices.size), example))

    clusters.sort(key=lambda item: item[1], reverse=True)
    return clusters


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

        guild = ctx.guild
        if guild is None:
            await ephemeral_notice(ctx, "Cannot run command here.")
            return

        if not self.bot.semantic.available:
            await ephemeral_notice(
                ctx,
                "Semantic features are not set up on this server's"
                " database — ask the bot owner to run /embed.",
            )
            return

        since = None
        if days is not None:
            since = datetime.now(timezone.utc).replace(
                tzinfo=None
            ) - timedelta(days=days)

        if not self.bot.semantic.ready:
            await ephemeral_notice(ctx, self.bot.semantic.warming_up_notice())
            return

        contents, matrix = await self.bot.semantic.sample_embeddings(
            guild.id,
            channel_id=channel.id if channel else None,
            since=since,
            limit=SAMPLE_LIMIT,
        )
        if len(contents) < MIN_SAMPLE_SIZE:
            await ephemeral_notice(
                ctx,
                "Not enough embedded messages yet (need at least"
                f" {MIN_SAMPLE_SIZE}).",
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
                _cluster, contents, matrix, stopwords
            )
        except ImportError as exc:
            print(f"/topics: clustering dependencies missing: {exc}")
            await ephemeral_notice(
                ctx,
                "Semantic model dependencies are not installed —"
                " ask the bot owner to install them.",
            )
            return

        total_embedded = await self.bot.semantic.embedded_count(guild.id)

        embed = embeds.info("Topics")
        for label, count, example in clusters[:MAX_CLUSTER_FIELDS]:
            share = count / len(contents)
            snippet = discord.utils.escape_markdown(
                " ".join(example.split())[:EXAMPLE_MAX_CHARS]
            )
            embed.add_field(
                name=label[:256],
                value=f"{share:.0%} · {count} messages\n_{snippet}_",
                inline=False,
            )
        embed.set_footer(
            text=f"Sampled {len(contents)} of {total_embedded}"
            " embedded messages"
        )
        await try_message(ctx.edit(embed=embed), "send topics overview")
