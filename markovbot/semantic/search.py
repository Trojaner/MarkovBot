"""/search: semantic search over the imported messages.

Every message in the chosen scope is searched, repeats included. One is
a result when it contains every query word: as a whole word, drawn out
("hiii" for "hi") or, for words of ``AFFIX_MIN`` or more characters, as
the start or end of one. Messages with an embedding (three words or
more) are also results when they are semantically close beyond the
query's own baseline (``data.topic_threshold``, the cut /trend uses);
``similarity`` replaces that cut. Results are ordered by relevance (see
``run_search``) or by date, counted, charted over the period and shown
ten per page, with buttons to turn pages."""

from __future__ import annotations

import asyncio
import io
from dataclasses import dataclass
from datetime import timezone
from typing import TYPE_CHECKING

import discord
import numpy as np

from .. import i18n
from ..i18n import Strings
from ..insights import charts, poster
from ..insights.commands import PERIOD_HELP, _long_bucket_label, _unit, period_option
from ..insights.data import (
    bucket_counts,
    local_micros,
    make_buckets,
    scope_mask,
    similarities,
    topic_threshold,
)
from ..insights.periods import Period, PeriodError, parse_period
from ..mirror import BOT, STATE_EMBEDDED, from_micros
from ..util import ephemeral_notice, is_blocked, safe_defer, try_message
from .embedder import get_embedder

if TYPE_CHECKING:
    from ..bot import MarkovBot

PAGE_SIZE = 10
# Query words this long also match words they start or end; shorter
# ones ("ok", "is") only match whole or drawn-out words.
AFFIX_MIN = 3
SNIPPET_LENGTH = 240
DEFAULT_PERIOD = "1y"
# Buttons stop working (and are removed) after this long without a click.
VIEW_TIMEOUT = 15 * 60

SORTS = ("relevance", "newest", "oldest")

T = Strings({
    "server_only": ("Cannot run command here.", "Bu komut burada çalışmaz."),
    "semantic_unavailable": (
        "Semantic features are not set up on this server's database"
        " — ask the bot owner to run /embed.",
        "Anlamsal özellikler bu sunucunun veritabanında kurulu değil"
        " — bot sahibinden /embed çalıştırmasını iste.",
    ),
    "embedder_missing": (
        "The embedding model dependencies are missing"
        " — ask the bot owner to check the logs.",
        "Gömme modelinin bağımlılıkları eksik"
        " — bot sahibinden logları kontrol etmesini iste.",
    ),
    "no_embeddings": (
        "No embedded messages for {label} — ask the bot owner to run /embed"
        " or try a longer period.",
        "Bu dönemde gömülmüş mesaj yok ({label}) — bot sahibinden /embed"
        " çalıştırmasını iste ya da daha uzun bir dönem dene.",
    ),
    "no_matches": (
        "No matching messages for {label}.",
        "Bu dönemde eşleşen mesaj bulunamadı ({label}).",
    ),
    "period_error": ("{error}\nFormats: {help}", "{error}\nÖrnek biçimler: {help}"),
    "kicker": ("Search", "Arama"),
    "results": ("Results {first}–{last} of {total}", "Sonuçlar {first}–{last} / {total}"),
    "f_results": ("results", "sonuç"),
    "f_share": ("of {total} messages", "{total} mesajın"),
    "f_peak": ("peak · {label}", "zirve · {label}"),
    "f_people": ("people", "kişi"),
    "chart_title": ("Matches over time", "Zaman içinde eşleşmeler"),
    "chart_subtitle": ("matching messages {per} · {label}", "{per} eşleşen mesaj · {label}"),
    "average": ("avg {value}", "ort. {value}"),
    "sort_relevance": ("by relevance", "alaka sırasıyla"),
    "sort_newest": ("newest first", "en yeniden"),
    "sort_oldest": ("oldest first", "en eskiden"),
    "page": ("Page {page} of {pages}", "Sayfa {page} / {pages}"),
    "footer": (
        "page {page} of {pages} · {sort} · similarity ≥ {threshold} · times in {tz}",
        "sayfa {page} / {pages} · {sort} · benzerlik ≥ {threshold} · saatler {tz}",
    ),
    "busy": ("Still loading the previous page.", "Önceki sayfa hâlâ yükleniyor."),
})


@dataclass
class SearchResult:
    """Every match of one search, in display order."""

    rows: np.ndarray  # mirror indices
    sims: np.ndarray  # NaN for messages without an embedding
    candidates: int  # messages searched
    embedded: int  # of those, messages with an embedding
    threshold: float  # semantic cut applied
    people: int
    x: list
    per_bucket: np.ndarray
    unit: str

    @property
    def total(self) -> int:
        return len(self.rows)

    @property
    def pages(self) -> int:
        return max(1, -(-self.total // PAGE_SIZE))


def run_search(
    mirror,
    guild_id: int,
    query: str,
    vector,
    *,
    period: Period,
    tz: str,
    sort: str = "relevance",
    user_id: int | None = None,
    channel_id: int | None = None,
    ignored: frozenset[int] = frozenset(),
    min_similarity: float | None = None,
) -> SearchResult | None:
    """Searches every message in scope; None when there are none.

    Relevance puts messages that are nothing but the query words first,
    then those with every word whole, then those with a word only drawn
    out or inside a longer one, then those only close in meaning. Within
    each group the most similar come first, then messages without an
    embedding; ties go to the newest."""
    snap = mirror.snapshot()
    mask = scope_mask(snap, guild_id, period, user_id=user_id, bots=True)
    if channel_id is not None:
        mask &= snap.channel_id == channel_id
    if user_id is None and ignored:
        mask &= ~np.isin(snap.user_id, np.fromiter(ignored, dtype=np.int64))
    rows = np.flatnonzero(mask)
    if len(rows) == 0:
        return None
    embedded = snap.state[rows] == STATE_EMBEDDED
    sims = np.full(len(rows), np.nan, dtype=np.float32)
    sims[embedded] = similarities(snap, rows[embedded], vector)
    if min_similarity is not None:
        threshold = min_similarity
    else:
        # Repeats would skew the query's baseline.
        threshold = topic_threshold(sims[embedded & ~snap.duplicate[rows]])
    levels = np.frombuffer(
        mirror.corpus.word_match_levels(
            rows.astype(np.uint32).tolist(), query.split(), AFFIX_MIN
        ),
        dtype=np.uint8,
    )
    hit = (sims >= threshold) | (levels > 0)  # NaN compares false

    local = local_micros(snap.time[rows], tz)
    buckets = make_buckets(local, period, tz)
    per_bucket = bucket_counts(local[hit], buckets)

    matched, matched_sims = rows[hit], sims[hit]
    if sort == "relevance":
        scores = np.where(np.isnan(matched_sims), -np.inf, matched_sims)
        order = np.lexsort((-snap.time[matched], -scores, -levels[hit].astype(np.int8)))
    else:
        order = np.argsort(snap.time[matched], kind="stable")
        if sort == "newest":
            order = order[::-1]
    return SearchResult(
        rows=matched[order],
        sims=matched_sims[order],
        candidates=len(rows),
        embedded=int(embedded.sum()),
        threshold=float(threshold),
        people=int(len(np.unique(snap.user_id[matched]))),
        x=buckets.starts,
        per_bucket=per_bucket,
        unit=buckets.unit,
    )


class SearchPages:
    """Renders the pages of one search. The figures and the chart are
    the same on every page, so the chart is drawn once."""

    def __init__(
        self,
        bot: "MarkovBot",
        guild: discord.Guild,
        query: str,
        result: SearchResult,
        *,
        period: Period,
        sort: str,
        lang: str,
        user: discord.Member | None,
        channel: discord.TextChannel | None,
        tz: str,
    ) -> None:
        self.bot = bot
        self.guild = guild
        self.query = query
        self.result = result
        self.period = period
        self.sort = sort
        self.lang = lang
        self.user = user
        self.channel = channel
        self.tz = tz
        self._chart: bytes | None = None

    def _chart_png(self) -> bytes:
        if self._chart is None:
            lang, r = self.lang, self.result
            mean = float(np.mean(r.per_bucket)) if len(r.per_bucket) else 0.0
            self._chart = charts.area_chart(
                r.x,
                r.per_bucket,
                T(lang, "chart_title"),
                T(lang, "chart_subtitle", per=_unit(lang, r.unit, "per"), label=self.period.label),
                average_label=T(lang, "average", value=i18n.num(lang, mean, 1 if mean < 10 else 0)),
                lang=lang,
                scale=poster.CHART_SCALE,
            )
        return self._chart

    async def _webhook_names(self, snap, indices) -> dict[int, str]:
        """A webhook goes by the name it chose for each message."""
        ids = [int(snap.message_id[i]) for i in indices if snap.kind[i] == BOT]
        if not ids:
            return {}
        try:
            return await self.bot.db.webhook_names(ids)
        except Exception as exc:
            print(f"/search: could not read webhook names: {exc!r}")
            return {}

    async def render(self, page: int) -> discord.File:
        lang, r, guild = self.lang, self.result, self.guild
        mirror = self.bot.mirror
        snap = mirror.snapshot()
        start = page * PAGE_SIZE
        indices = r.rows[start : start + PAGE_SIZE]
        page_sims = r.sims[start : start + PAGE_SIZE]
        contents = await asyncio.to_thread(mirror.contents, indices)
        authors = [int(snap.user_id[i]) for i in indices]
        found = await poster.people(self.bot, guild, authors, lang)
        webhooks = await self._webhook_names(snap, indices)
        quotes = [
            poster.Quote(
                poster.plain(content, guild, lang)[:SNIPPET_LENGTH],
                poster.Person(webhooks[int(snap.message_id[i])])
                if int(snap.message_id[i]) in webhooks else found[author],
                f"{poster.channel_name(guild, int(snap.channel_id[i]))}  ·  "
                f"{i18n.fmt_date(lang, from_micros(snap.time[i]).replace(tzinfo=timezone.utc))}",
                "" if np.isnan(sim) else i18n.pct(lang, float(sim)),
            )
            for i, sim, content, author in zip(indices, page_sims, contents, authors)
        ]

        figures = [
            (i18n.num(lang, r.total), T(lang, "f_results")),
            (i18n.pct(lang, r.total / max(r.candidates, 1), 2),
             T(lang, "f_share", total=i18n.num(lang, r.candidates))),
        ]
        if len(r.per_bucket) and r.per_bucket.max() > 0:
            peak = int(np.argmax(r.per_bucket))
            figures.append((
                i18n.num(lang, int(r.per_bucket[peak])),
                T(lang, "f_peak", label=_long_bucket_label(r.x[peak], r.unit, lang)),
            ))
        if self.user is None:
            figures.append((i18n.num(lang, r.people), T(lang, "f_people")))

        chart = await asyncio.to_thread(self._chart_png)
        last = min(start + PAGE_SIZE, r.total)
        card = poster.Poster(
            "search",
            f"{T(lang, 'kicker')}  ·  {guild.name}",
            poster.plain(self.query, guild, lang)[:160],
            title_style="quote",
            subtitle=" · ".join(
                part for part in (
                    self.user.display_name if self.user else "",
                    f"#{self.channel.name}" if self.channel else "",
                    self.period.label,
                ) if part
            ),
            blocks=[
                poster.Figures(figures),
                poster.Chart(chart),
                poster.Quotes(
                    T(lang, "results", first=i18n.num(lang, start + 1),
                      last=i18n.num(lang, last), total=i18n.num(lang, r.total)),
                    quotes,
                    size=22,
                ),
            ],
            footer=T(
                lang, "footer",
                page=page + 1, pages=r.pages, sort=T(lang, f"sort_{self.sort}"),
                threshold=i18n.pct(lang, r.threshold, 1), tz=self.tz,
            ),
            lang=lang,
        )
        png = await asyncio.to_thread(poster.render, card)
        return discord.File(io.BytesIO(png), filename=f"search-{page + 1}.png")


class PageView(discord.ui.View):
    """First / previous / page / next / last buttons; anyone can turn
    the pages of a public result."""

    def __init__(self, pages: SearchPages) -> None:
        super().__init__(timeout=VIEW_TIMEOUT)
        self.pages = pages
        self.page = 0
        self.message: discord.Message | None = None
        self._lock = asyncio.Lock()
        self.first = self._button("«", lambda: 0)
        self.prev = self._button("‹", lambda: self.page - 1)
        self.counter = discord.ui.Button(label="", style=discord.ButtonStyle.secondary, disabled=True)
        self.add_item(self.counter)
        self.next = self._button("›", lambda: self.page + 1)
        self.last = self._button("»", lambda: self.pages.result.pages - 1)
        self._sync_buttons()

    def _button(self, label: str, target) -> discord.ui.Button:
        button = discord.ui.Button(label=label, style=discord.ButtonStyle.secondary)

        async def callback(interaction: discord.Interaction) -> None:
            await self._turn(interaction, target())

        button.callback = callback
        self.add_item(button)
        return button

    def _sync_buttons(self) -> None:
        pages = self.pages.result.pages
        lang = self.pages.lang
        self.counter.label = T(lang, "page", page=self.page + 1, pages=pages)
        self.first.disabled = self.prev.disabled = self.page <= 0
        self.next.disabled = self.last.disabled = self.page >= pages - 1

    async def _turn(self, interaction: discord.Interaction, page: int) -> None:
        if self._lock.locked():
            await try_message(
                interaction.response.send_message(T(self.pages.lang, "busy"), ephemeral=True),
                "send 'search page busy' notice",
            )
            return
        async with self._lock:
            page = min(max(page, 0), self.pages.result.pages - 1)
            try:
                await interaction.response.defer()
            except discord.HTTPException as exc:
                print(f"Could not acknowledge search page button: {exc!r}")
                return
            file = await self.pages.render(page)
            self.page = page
            self._sync_buttons()
            await try_message(
                interaction.edit_original_response(file=file, attachments=[], view=self),
                "turn search page",
            )

    # The HTTP API (api_commands) shows the pages in its client, which
    # asks for each page itself instead of clicking the buttons.
    @property
    def page_count(self) -> int:
        return self.pages.result.pages

    async def render_page(self, page: int) -> discord.File:
        return await self.pages.render(min(max(page, 0), self.page_count - 1))

    async def on_timeout(self) -> None:
        # The command's interaction token lasts 15 minutes, so the buttons
        # are removed with a regular edit of the bot's own message.
        if self.message is None:
            return
        channel = self.message.channel
        partial = channel.get_partial_message(self.message.id) if hasattr(channel, "get_partial_message") else None
        if partial is not None:
            await try_message(partial.edit(view=None), "remove search page buttons")


class SearchCog(discord.Cog):
    def __init__(self, bot: "MarkovBot") -> None:
        self.bot = bot

    @discord.slash_command(
        name="search", description="Semantically search imported messages"
    )
    @discord.option("query", str, description="What to search for.")
    @discord.option(
        "user",
        discord.Member,
        description="Only search this user's messages.",
        required=False,
        default=None,
    )
    @discord.option(
        "channel",
        discord.TextChannel,
        description="Only search this channel.",
        required=False,
        default=None,
    )
    @discord.option(
        "sort",
        str,
        description="Order of the results (default: relevance).",
        choices=[
            discord.OptionChoice("relevance", "relevance"),
            discord.OptionChoice("newest first", "newest"),
            discord.OptionChoice("oldest first", "oldest"),
        ],
        required=False,
        default="relevance",
    )
    @discord.option(
        "period",
        str,
        description=period_option("last 1 year"),
        required=False,
        default=None,
    )
    @discord.option(
        "similarity",
        float,
        description="Minimum similarity, 0.5–1 (default: adapts to the query, at least 0.855).",
        min_value=0.5,
        max_value=1.0,
        required=False,
        default=None,
    )
    async def search(
        self,
        ctx: discord.ApplicationContext,
        query: str,
        user: discord.Member | None,
        channel: discord.TextChannel | None,
        sort: str,
        period: str | None,
        similarity: float | None,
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
        if not self.bot.semantic.ready:
            await ephemeral_notice(ctx, self.bot.semantic.warming_up_notice(lang))
            return
        tz = self.bot.config.display_timezone
        try:
            span = parse_period(period, tz, default=DEFAULT_PERIOD, lang=lang)
        except PeriodError as exc:
            await ephemeral_notice(ctx, T(lang, "period_error", error=exc, help=PERIOD_HELP[lang]))
            return

        embedder = get_embedder(self.bot.config)
        if not await embedder.available():
            await ephemeral_notice(ctx, T(lang, "embedder_missing"))
            return

        sort = sort if sort in SORTS else "relevance"
        print(
            f"{ctx.author.name} searches {guild.name} for query {query}"
            f" (user {user.display_name if user else '<any>'},"
            f" channel {channel.name if channel else '<any>'},"
            f" {span.label}, {sort})"
        )

        vector = await embedder.encode_query(query)
        ignored = frozenset(int(u) for u in self.bot.config.semantic_ignored_user_ids)
        result = await asyncio.to_thread(
            run_search,
            self.bot.mirror,
            guild.id,
            query,
            vector,
            period=span,
            tz=tz,
            sort=sort,
            user_id=user.id if user else None,
            channel_id=channel.id if channel else None,
            ignored=ignored,
            min_similarity=similarity,
        )
        if result is None or result.total == 0:
            key = "no_embeddings" if result is not None and result.embedded == 0 else "no_matches"
            await ephemeral_notice(ctx, T(lang, key, label=span.label))
            return

        pages = SearchPages(
            self.bot, guild, query, result,
            period=span, sort=sort, lang=lang, user=user, channel=channel, tz=tz,
        )
        file = await pages.render(0)
        view = PageView(pages) if result.pages > 1 else None
        kwargs = {"view": view} if view is not None else {}
        try:
            message = await ctx.edit(content=None, embed=None, file=file, **kwargs)
        except discord.HTTPException as exc:
            print(f"Could not send search results: {exc}")
            return
        if view is not None and isinstance(message, discord.Message):
            view.message = message
