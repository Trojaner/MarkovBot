"""Insight commands over the local mirror: /wrapped, /activity, /trend,
/trends, /compare, /similar and /on-this-day. Heavy work runs in worker threads;
charts are PNG attachments, with the exact numbers in the embed text."""

from __future__ import annotations

import asyncio
import io
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import TYPE_CHECKING
from zoneinfo import ZoneInfo

import discord
import numpy as np

from .. import embeds, i18n
from ..games import display_name
from ..i18n import Strings
from ..markov.generator import (
    MAX_ORDER,
    MIN_ORDER,
    _message_reference,
    cache_loading_notice,
    load_stopwords,
)
from ..semantic.embedder import get_embedder
from ..semantic.topics import cluster_topics
from ..util import ephemeral_notice, is_blocked, safe_defer, snippet, try_message
from . import activity as activity_card
from . import charts
from .data import (
    MICROS_PER_DAY,
    MICROS_PER_HOUR,
    assign_clusters,
    bucket_counts,
    distinctive_words,
    local_day,
    local_micros,
    longest_streak,
    make_buckets,
    on_topic,
    scope_mask,
    similarities,
)
from .periods import Period, PeriodError, parse_period

if TYPE_CHECKING:
    from ..bot import MarkovBot

PERIOD_HELP = {
    "en": "e.g. 2024, march 2024, last 30 days, this year, since 2023-06, 2023..2024",
    "tr": "ör. 2024, mart 2024, son 30 gün, bu yıl, 2023-06'dan beri, 2023..2024",
}

T = Strings({
    # notices
    "no_guild": ("Cannot run command here.", "Bu komut burada çalıştırılamaz."),
    "embedder_down": (
        "The embedding model is unavailable - check the bot logs.",
        "Embedding modeline şu an ulaşılamıyor — bot loglarına göz at.",
    ),
    "period_error": ("{error}\nFormats: {help}", "{error}\nÖrnek biçimler: {help}"),
    "no_messages_period": ("No messages for {label}.", "Bu dönemde hiç mesaj yok ({label})."),
    "no_user_messages": (
        "No messages from {name} for {label}.",
        "Bu dönemde ({label}) hiç mesajı yok: {name}",
    ),
    "not_enough_embedded": (
        "Not enough embedded messages for {label}.",
        "Bu dönem ({label}) için yeterince dizinlenmiş mesaj yok.",
    ),
    "same_person": ("Pick two different people.", "İki farklı kişi seç."),
    "both_need": ("Both need messages in {label}.", "İkisinin de bu dönemde ({label}) mesajı olmalı."),
    "message_not_found": ("Could not find that message.", "O mesaj bulunamadı."),
    "message_no_text": ("That message has no text.", "Bu mesajda metin yok."),
    "no_similar": ("No similar messages found.", "Benzer mesaj bulunamadı."),
    "nothing_on_day": (
        "Nothing was said on {label} in earlier years.",
        "Önceki yıllarda {label} tarihinde hiçbir şey yazılmamış.",
    ),
    "bad_day": (
        "Give a day like 'march 15', '15 mart', '15.03' or '2024-03-15'.",
        "'15 mart', 'march 15', '15.03' ya da '2024-03-15' gibi bir gün yaz.",
    ),
    "no_such_day": ("That day does not exist.", "Böyle bir gün yok."),
    # shared bits
    "jump": ("Jump", "Mesaja git"),
    "steady": ("→ steady", "→ sabit"),
    "server": ("Server", "Sunucu"),
    "quarter": ("Q{q} {year}", "Ç{q} {year}"),
    "unit_day": ("day", "gün"),
    "unit_week": ("week", "hafta"),
    "unit_month": ("month", "ay"),
    "unit_quarter": ("quarter", "çeyrek"),
    "per_day": ("per day", "günlük"),
    "per_week": ("per week", "haftalık"),
    "per_month": ("per month", "aylık"),
    "per_quarter": ("per quarter", "çeyreklik"),
    "per_title_day": ("Messages per day", "Günlük mesaj sayısı"),
    "per_title_week": ("Messages per week", "Haftalık mesaj sayısı"),
    "per_title_month": ("Messages per month", "Aylık mesaj sayısı"),
    "per_title_quarter": ("Messages per quarter", "Çeyreklik mesaj sayısı"),
    # /wrapped
    "wrapped_title": ("{who} · Wrapped {label}", "{who} · Özet: {label}"),
    "wrapped_user_count": (
        "**{count}** messages · #{rank} of {members} people ({share} of the server)",
        "**{count}** mesaj · {members} kişi arasında {rank}. sırada (sunucudaki mesajların {share} kadarı)",
    ),
    "wrapped_user_days": (
        "Active on **{days}** days · longest streak **{streak}** days",
        "**{days}** gün aktif · en uzun seri **{streak}** gün",
    ),
    "wrapped_words": ("About {words} words per message", "Mesaj başına ortalama {words} kelime"),
    "wrapped_server_count": (
        "**{count}** messages from **{members}** people",
        "**{members}** kişiden **{count}** mesaj",
    ),
    "wrapped_server_days": (
        "Active on **{days}** days · busiest: {day} ({count} messages)",
        "**{days}** gün aktif · en yoğun gün: {day} ({count} mesaj)",
    ),
    "wrapped_peak": (
        "Peak hour {start}–{end} · favorite day {weekday}",
        "En yoğun saat {start}–{end} · favori gün {weekday}",
    ),
    "wrapped_busiest": ("Busiest {unit}: {label} ({count})", "En yoğun {unit}: {label} ({count})"),
    "top_talkers": ("Top talkers", "En çok yazanlar"),
    "top_channels": ("Top channels", "En aktif kanallar"),
    "top_topics": ("Top topics", "Öne çıkan konular"),
    "signature_words": ("Signature words", "Alametifarika kelimeler"),
    "period_words": ("Words of the period", "Dönemin kelimeleri"),
    "signature_phrases": ("Signature phrases", "Dilinden düşmeyen kalıplar"),
    "said_most": ("Said the most", "En çok tekrarlananlar"),
    "style_twin": ("Style twin", "Üslup ikizi"),
    "first_message": ("First message", "İlk mesaj"),
    # /trend
    "trend_chart_title": ("“{topic}” over time", "Zaman içinde “{topic}”"),
    "trend_chart_subtitle": (
        "Share of messages on the topic, {per} · {label}",
        "Konuyla ilgili mesajların payı, {per} · {label}",
    ),
    "trend_title": ("Trend: {topic}", "Trend: {topic}"),
    "trend_on": (
        "**{on}** of {total} messages on topic ({share})",
        "{total} mesajdan **{on}** tanesi konuyla ilgili ({share})",
    ),
    "trend_peak": ("Peak: {label} ({share})", "Zirve: {label} ({share})"),
    "trend_change": ("Recent vs before: {arrow}", "Son dönem, öncesine göre: {arrow}"),
    "who_talks": ("Who talks about it", "Kimler bundan bahsediyor"),
    "who_line": (
        "<@{user}> — {count} ({share} of their messages, {ratio}× avg)",
        "<@{user}> — {count} (kendi mesajlarının {share} kadarı, ortalamanın {ratio} katı)",
    ),
    "most_on_topic": ("Most on-topic message", "Konuya en uygun mesaj"),
    # /trends
    "trends_title": ("Trends · {who} · {label}", "Trendler · {who} · {label}"),
    "trends_description": (
        "{total} messages, grouped into {count} topics; change compares the latest third of the period with the rest.",
        "{total} mesaj, {count} konuya ayrıldı; değişim, dönemin son üçte birini geri kalanıyla karşılaştırıyor.",
    ),
    "topics": ("Topics", "Konular"),
    "rising": ("Rising", "Yükselişte"),
    "fading": ("Fading", "Düşüşte"),
    "trends_chart_title": ("Topic share over time", "Zaman içinde konu payları"),
    "trends_chart_subtitle": (
        "Top {count} topics, share of messages {per}",
        "İlk {count} konu, {per} mesaj payı",
    ),
    # /compare
    "compare_title": ("{first} vs {second} · {label}", "{first} vs {second} · {label}"),
    "compare_messages": ("**{count}** messages", "**{count}** mesaj"),
    "compare_days": ("{days} active days", "{days} aktif gün"),
    "compare_words": ("{words} words/message", "Mesaj başına {words} kelime"),
    "compare_hour": ("Peak hour {hour}", "En yoğun saat {hour}"),
    "compare_channel": ("Mostly in <#{channel}>", "En çok <#{channel}> kanalında"),
    "compare_says": ("Says: {words}", "Sık kullandıkları: {words}"),
    "style_similarity": ("Style similarity: **{share}**", "Üslup benzerliği: **{share}**"),
    "topic_overlap": ("Topic overlap: **{share}**", "Konu örtüşmesi: **{share}**"),
    "shared_topic": ("Both talk about: {topic}", "İkisinin de konuştuğu konu: {topic}"),
    "hour_overlap": ("Active-hours overlap: **{share}**", "Aktif saat örtüşmesi: **{share}**"),
    "together": ("Together", "Birlikte"),
    "alike": ("Most alike messages ({share})", "En benzer mesajlar ({share})"),
    "compare_chart_title": ("When they talk", "Ne zaman yazıyorlar"),
    "compare_chart_subtitle": (
        "Share of messages by hour of day · {tz}",
        "Günün saatlerine göre mesaj payı · {tz}",
    ),
    # /similar
    "similar_title": ("Similar messages", "Benzer mesajlar"),
    "similar_to": ("To: “{text}”", "Aranan: “{text}”"),
    # /on-this-day
    "otd_title": ("On this day · {label}", "Bu tarihte · {label}"),
    "otd_year": (
        "{year} · {ago} year{s} ago · {count} messages",
        "{year} · {ago} yıl önce · {count} mesaj",
    ),
})


def period_option(default: str) -> str:
    return f"Date range, e.g. 2024, mar 2024, 30d, since 2023-06, 2023..2024 (default: {default})"


SNIPPET = 120
MIN_TREND_MESSAGES = 300
TOPIC_SAMPLE = 20000
PROFILE_SAMPLE = 5000
PAIR_SAMPLE = 2500


def _snippet(text: str, length: int = SNIPPET) -> str:
    return snippet(text, length)


def _jump(guild_id: int, channel_id: int, message_id: int) -> str:
    return f"https://discord.com/channels/{guild_id}/{channel_id}/{message_id}"


def _bucket_label(start: datetime, unit: str, lang: str = "en") -> str:
    if unit == "quarter":
        return T(lang, "quarter", q=(start.month - 1) // 3 + 1, year=start.year)
    if unit == "month":
        if start.month == 1:
            return i18n.fmt_date(lang, start, "month")
        return i18n.month_name(lang, start.month, short=True)
    return i18n.fmt_date(lang, start, "day_month")


def _long_bucket_label(start: datetime, unit: str, lang: str) -> str:
    """A bucket named on its own, with its year."""
    if unit == "month":
        return i18n.fmt_date(lang, start, "month_long")
    if unit in ("day", "week"):
        return i18n.fmt_date(lang, start, "day")
    return _bucket_label(start, unit, lang)


def _unit(lang: str, unit: str, kind: str = "unit") -> str:
    return T(lang, f"{kind}_{unit}")


def _chart_file(png: bytes, name: str = "chart.png") -> discord.File:
    return discord.File(io.BytesIO(png), filename=name)


def _trend_arrow(change: float, lang: str = "en") -> str:
    if change >= 0.25:
        return f"↑ +{i18n.pct(lang, change)}"
    if change <= -0.2:
        return f"↓ -{i18n.pct(lang, -change)}"
    return T(lang, "steady")


@dataclass
class Activity:
    rows: np.ndarray
    local: np.ndarray
    active_days: int
    streak: int
    hours: np.ndarray
    weekdays: np.ndarray
    buckets: object
    per_bucket: np.ndarray


def _activity(snap, rows: np.ndarray, period: Period, tz: str) -> Activity:
    local = local_micros(snap.time[rows], tz)
    days = local // MICROS_PER_DAY
    hours = np.bincount(((local % MICROS_PER_DAY) // MICROS_PER_HOUR).astype(np.int64), minlength=24)
    weekdays = np.bincount(((days + 3) % 7).astype(np.int64), minlength=7)
    buckets = make_buckets(local, period, tz)
    return Activity(
        rows=rows,
        local=local,
        active_days=int(len(np.unique(days))),
        streak=longest_streak(days),
        hours=hours,
        weekdays=weekdays,
        buckets=buckets,
        per_bucket=bucket_counts(local, buckets),
    )


@dataclass
class Report:
    embed: discord.Embed
    png: bytes | None = None
    notes: list[str] = field(default_factory=list)


class InsightsCog(discord.Cog):
    def __init__(self, bot: "MarkovBot") -> None:
        self.bot = bot

    # ------------------------------------------------------------ helpers

    @property
    def tz(self) -> str:
        return self.bot.config.display_timezone

    @property
    def stopwords(self) -> frozenset[str]:
        return load_stopwords(self.bot.config.tokenizer_languages)

    async def _start(self, ctx, *, semantic: bool = False) -> bool:
        if not await safe_defer(ctx):
            return False
        if is_blocked(self.bot, ctx):
            await try_message(ctx.delete(), "delete deferred reply")
            return False
        lang = i18n.of(self.bot, ctx)
        if ctx.guild is None:
            await ephemeral_notice(ctx, T(lang, "no_guild"))
            return False
        if not self.bot.mirror.messages_ready.is_set():
            await ephemeral_notice(ctx, cache_loading_notice(lang, self.bot.mirror))
            return False
        if semantic:
            if not self.bot.semantic.available:
                await ephemeral_notice(ctx, T(lang, "semantic_missing"))
                return False
            if not self.bot.semantic.ready:
                await ephemeral_notice(ctx, self.bot.semantic.warming_up_notice(lang))
                return False
            if not await get_embedder(self.bot.config).available():
                await ephemeral_notice(ctx, T(lang, "embedder_down"))
                return False
        return True

    async def _period(self, ctx, text: str | None, default: str) -> Period | None:
        lang = i18n.of(self.bot, ctx)
        try:
            return parse_period(text, self.tz, default=default, lang=lang)
        except PeriodError as exc:
            await ephemeral_notice(ctx, T(lang, "period_error", error=exc, help=PERIOD_HELP[lang]))
            return None

    async def _send(self, ctx, report: Report, what: str) -> None:
        if report.png is not None:
            report.embed.set_image(url="attachment://chart.png")
            await try_message(ctx.edit(embed=report.embed, file=_chart_file(report.png)), what)
        else:
            await try_message(ctx.edit(embed=report.embed), what)

    async def _names(self, guild: discord.Guild, user_ids, lang: str = "en") -> dict[int, str]:
        ids = list(dict.fromkeys(int(u) for u in user_ids))
        names = await asyncio.gather(*(display_name(self.bot, guild, u, lang) for u in ids))
        return dict(zip(ids, names))

    # ------------------------------------------------------------ wrapped

    @discord.slash_command(name="wrapped", description="A recap of a user's (or the server's) messages")
    @discord.option("user", discord.Member, description="Whose recap (default: the whole server).", required=False, default=None)
    @discord.option("period", str, description=period_option("this year"), required=False, default=None)
    async def wrapped(self, ctx: discord.ApplicationContext, user: discord.Member | None, period: str | None) -> None:
        if not await self._start(ctx):
            return
        lang = i18n.of(self.bot, ctx)
        span = await self._period(ctx, period, "this year")
        if span is None:
            return
        report = await asyncio.to_thread(self._wrapped, ctx.guild.id, user.id if user else None, span, lang)
        if report is None:
            await ephemeral_notice(ctx, T(lang, "no_messages_period", label=span.label))
            return
        await self._finish_wrapped(ctx, user, span, report, lang)
        print(f"{ctx.author.name} runs /wrapped for {user.display_name if user else '<server>'} ({span.label})")

    def _wrapped(self, guild_id: int, user_id: int | None, period: Period, lang: str = "en"):
        mirror = self.bot.mirror
        snap = mirror.snapshot()
        rows = np.flatnonzero(scope_mask(snap, guild_id, period, user_id=user_id))
        if len(rows) == 0:
            return None
        act = _activity(snap, rows, period, self.tz)
        guild_rows = np.flatnonzero(scope_mask(snap, guild_id, period))
        usable = rows[snap.usable[rows] & ~snap.duplicate[rows]]
        result = {"count": len(rows), "act": act}

        if user_id is not None:
            users, counts = np.unique(snap.user_id[guild_rows], return_counts=True)
            order = np.argsort(-counts)
            result["rank"] = int(np.flatnonzero(users[order] == user_id)[0]) + 1
            result["members"] = len(users)
            result["share"] = len(rows) / max(len(guild_rows), 1)
            lengths = mirror.corpus.row_lengths(usable.astype(np.uint32).tolist())
            result["words"] = float(np.mean(lengths)) if lengths else 0.0
            background = guild_rows[snap.usable[guild_rows] & ~snap.duplicate[guild_rows]]
            result["distinct"] = distinctive_words(mirror.corpus, usable, background, self.stopwords)
            if len(usable) >= 50:
                chain = mirror.corpus.build_chain(usable.astype(np.uint32).tolist(), MIN_ORDER, MAX_ORDER)
                result["phrases"] = chain.top_ngram_frequency(5, None, self.stopwords)
            contents = mirror.contents(usable) if len(usable) <= 60000 else []
            said = Counter(" ".join(c.lower().split()) for c in contents)
            result["most_said"] = [(t, n) for t, n in said.most_common(3) if n >= 3 and len(t) >= 8]
            first = rows[np.argmin(snap.time[rows])]
            result["first"] = (first, mirror.contents([first])[0])
        else:
            users, counts = np.unique(snap.user_id[rows], return_counts=True)
            order = np.argsort(-counts)[:5]
            result["members"] = len(users)
            result["talkers"] = [(int(users[i]), int(counts[i])) for i in order]
            days = act.local // MICROS_PER_DAY
            uniq, per_day = np.unique(days, return_counts=True)
            best = int(np.argmax(per_day))
            result["busiest_day"] = (local_day(int(uniq[best]) * MICROS_PER_DAY), int(per_day[best]))
            if not period.contains_all():
                background = np.flatnonzero(
                    scope_mask(snap, guild_id, Period(None, None, "all"), usable=True, include_duplicates=False)
                )
                result["distinct"] = distinctive_words(mirror.corpus, usable, background, self.stopwords)

        channels, channel_counts = np.unique(snap.channel_id[rows], return_counts=True)
        top = np.argsort(-channel_counts)[:3]
        result["channels"] = [(int(channels[i]), int(channel_counts[i])) for i in top]

        embedded = rows[(snap.state[rows] == 1) & ~snap.duplicate[rows]]
        if len(embedded) >= 200 and self.bot.semantic.ready:
            sample = embedded
            limit = PROFILE_SAMPLE if user_id else TOPIC_SAMPLE
            if len(sample) > limit:
                sample = np.sort(np.random.default_rng().choice(sample, limit, replace=False))
            matrix = np.asarray(snap.embeddings[sample], dtype=np.float32)
            topics = cluster_topics(mirror.contents(sample), matrix, self.stopwords, lang=lang)
            result["topics"] = [(t.label, t.size / len(sample)) for t in topics[:3]]

        labels = [_bucket_label(s, act.buckets.unit, lang) for s in act.buckets.starts]
        values = act.per_bucket.tolist()
        if values:
            peak = int(np.argmax(values))
            result["peak_bucket"] = (act.buckets.starts[peak], int(values[peak]))
            result["png"] = charts.column_chart(
                labels,
                values,
                _unit(lang, act.buckets.unit, "per_title"),
                f"{period.label} · {self.tz}",
                highlight=peak,
                label_every=max(1, len(labels) // 12),
                lang=lang,
            )
        return result

    async def _finish_wrapped(self, ctx, user, period: Period, r: dict, lang: str = "en") -> None:
        act: Activity = r["act"]
        num = lambda n: i18n.num(lang, n)  # noqa: E731
        who = user.display_name if user else ctx.guild.name
        embed = embeds.info(T(lang, "wrapped_title", who=who, label=period.label), lang=lang)
        if user:
            embed.set_thumbnail(url=user.display_avatar.url)
            lines = [
                T(lang, "wrapped_user_count", count=num(r["count"]), rank=r["rank"],
                  members=num(r["members"]), share=i18n.pct(lang, r["share"], 1)),
                T(lang, "wrapped_user_days", days=num(act.active_days), streak=num(act.streak)),
                T(lang, "wrapped_words", words=i18n.num(lang, r["words"], 1)),
            ]
        else:
            day, count = r["busiest_day"]
            lines = [
                T(lang, "wrapped_server_count", count=num(r["count"]), members=num(r["members"])),
                T(lang, "wrapped_server_days", days=num(act.active_days),
                  day=i18n.fmt_date(lang, day), count=num(count)),
            ]
        hour = int(np.argmax(act.hours))
        lines.append(T(
            lang, "wrapped_peak",
            start=f"{hour:02d}:00", end=f"{(hour + 1) % 24:02d}:00",
            weekday=i18n.weekday_name(lang, int(np.argmax(act.weekdays))),
        ))
        if "peak_bucket" in r:
            start, count = r["peak_bucket"]
            unit = act.buckets.unit
            lines.append(T(
                lang, "wrapped_busiest", unit=_unit(lang, unit),
                label=_long_bucket_label(start, unit, lang) if unit == "month" else _bucket_label(start, unit, lang),
                count=num(count),
            ))
        embed.description = "\n".join(lines)

        if not user:
            embed.add_field(
                name=T(lang, "top_talkers"),
                value="\n".join(f"<@{u}> — {num(n)}" for u, n in r["talkers"]),
                inline=True,
            )
        embed.add_field(
            name=T(lang, "top_channels"),
            value="\n".join(f"<#{c}> — {num(n)}" for c, n in r["channels"]),
            inline=True,
        )
        if r.get("topics"):
            embed.add_field(
                name=T(lang, "top_topics"),
                value="\n".join(f"{i18n.pct(lang, share)} · {label}" for label, share in r["topics"]),
                inline=False,
            )
        if r.get("distinct"):
            embed.add_field(
                name=T(lang, "signature_words" if user else "period_words"),
                value=", ".join(discord.utils.escape_markdown(w) for w, _ in r["distinct"]),
                inline=False,
            )
        if r.get("phrases"):
            embed.add_field(
                name=T(lang, "signature_phrases"),
                value="\n".join(f"{discord.utils.escape_markdown(p)} — {num(n)}" for p, n in r["phrases"] if p),
                inline=False,
            )
        if r.get("most_said"):
            embed.add_field(
                name=T(lang, "said_most"),
                value="\n".join(f"“{_snippet(t, 60)}” {i18n.times(lang, n)}" for t, n in r["most_said"]),
                inline=False,
            )
        if user and self.bot.semantic.ready:
            centroid = await self.bot.semantic.user_centroid(ctx.guild.id, user.id)
            if centroid is not None:
                match = await self.bot.semantic.top_style_matches(
                    ctx.guild.id, centroid, limit=1, exclude_user_id=user.id
                )
                if match:
                    embed.add_field(
                        name=T(lang, "style_twin"),
                        value=f"<@{match[0][0]}> ({i18n.pct(lang, max(match[0][1], 0))})",
                        inline=True,
                    )
        if user and r.get("first"):
            idx, content = r["first"]
            snap = self.bot.mirror.snapshot()
            url = _jump(ctx.guild.id, int(snap.channel_id[idx]), int(snap.message_id[idx]))
            embed.add_field(
                name=T(lang, "first_message"),
                value=f"“{_snippet(content, 90)}” · [{T(lang, 'jump')}]({url})",
                inline=False,
            )
        await self._send(ctx, Report(embed, r.get("png")), "send wrapped")

    # ----------------------------------------------------------- activity

    @discord.slash_command(name="activity", description="When a user talks: timeline, weekly rhythm, hours and conversation habits")
    @discord.option("user", discord.Member, description="Whose activity.")
    @discord.option("period", str, description=period_option("all time"), required=False, default=None)
    async def activity(self, ctx: discord.ApplicationContext, user: discord.Member, period: str | None) -> None:
        if not await self._start(ctx):
            return
        lang = i18n.of(self.bot, ctx)
        span = await self._period(ctx, period, "all")
        if span is None:
            return
        ignored = frozenset(int(u) for u in self.bot.config.semantic_ignored_user_ids)
        result = await asyncio.to_thread(
            activity_card.compute, self.bot.mirror.snapshot(), ctx.guild.id, user.id, span, self.tz, ignored
        )
        if result is None:
            await ephemeral_notice(ctx, T(lang, "no_user_messages", name=user.display_name, label=span.label))
            return
        names = await self._names(ctx.guild, [p.user_id for p in result.partners], lang)
        try:
            avatar = await user.display_avatar.with_size(256).read()
        except discord.HTTPException:
            avatar = None
        png = await asyncio.to_thread(
            activity_card.render,
            result,
            display_name=user.display_name,
            guild_name=ctx.guild.name,
            names=names,
            avatar=avatar,
            generated=datetime.now(timezone.utc),
            lang=lang,
        )
        file = discord.File(io.BytesIO(png), filename=f"activity-{user.id}.png")
        await try_message(ctx.edit(content=None, embed=None, file=file), "send activity")
        print(f"{ctx.author.name} runs /activity for {user.display_name} ({span.label})")

    # -------------------------------------------------------------- trend

    @discord.slash_command(name="trend", description="How much the server talks about a topic over time")
    @discord.option("topic", str, description="Topic or word.")
    @discord.option("user", discord.Member, description="Compare one user against the server.", required=False, default=None)
    @discord.option("period", str, description=period_option("all time"), required=False, default=None)
    async def trend(self, ctx: discord.ApplicationContext, topic: str, user: discord.Member | None, period: str | None) -> None:
        if not await self._start(ctx, semantic=True):
            return
        lang = i18n.of(self.bot, ctx)
        span = await self._period(ctx, period, "all")
        if span is None:
            return
        vector = await get_embedder(self.bot.config).encode_query(topic)
        result = await asyncio.to_thread(self._trend, ctx.guild.id, topic, vector, user.id if user else None, span)
        if result is None:
            await ephemeral_notice(ctx, T(lang, "not_enough_embedded", label=span.label))
            return
        names = await self._names(ctx.guild, [u for u, *_ in result["users"]] + ([user.id] if user else []), lang)
        series = [(T(lang, "server"), result["server"])] + [
            (names[u], values) for u, values in result["series"]
        ]
        png = await asyncio.to_thread(
            charts.line_chart,
            result["x"],
            series,
            T(lang, "trend_chart_title", topic=topic[:60]),
            T(lang, "trend_chart_subtitle", per=_unit(lang, result["unit"], "per"), label=span.label),
            percent=True,
            lang=lang,
        )
        embed = embeds.info(T(lang, "trend_title", topic=topic[:200]), lang=lang)
        total, on = result["total"], result["on"]
        lines = [T(lang, "trend_on", on=i18n.num(lang, on), total=i18n.num(lang, total),
                   share=i18n.pct(lang, on / max(total, 1), 2))]
        if result["peak"]:
            start, share = result["peak"]
            label = _long_bucket_label(start, result["unit"], lang)
            lines.append(T(lang, "trend_peak", label=label, share=i18n.pct(lang, share, 1)))
        lines.append(T(lang, "trend_change", arrow=_trend_arrow(result["change"], lang)))
        embed.description = "\n".join(lines)
        if result["users"]:
            server_share = on / max(total, 1)
            embed.add_field(
                name=T(lang, "who_talks"),
                value="\n".join(
                    T(lang, "who_line", user=u, count=i18n.num(lang, n), share=i18n.pct(lang, share, 1),
                      ratio=i18n.num(lang, share / server_share if server_share else 0, 1))
                    for u, n, share in result["users"]
                ),
                inline=False,
            )
        if result["example"]:
            idx, content = result["example"]
            snap = self.bot.mirror.snapshot()
            url = _jump(ctx.guild.id, int(snap.channel_id[idx]), int(snap.message_id[idx]))
            embed.add_field(
                name=T(lang, "most_on_topic"),
                value=f"<@{int(snap.user_id[idx])}>: “{_snippet(content)}” · [{T(lang, 'jump')}]({url})",
                inline=False,
            )
        await self._send(ctx, Report(embed, png), "send trend")
        print(f"{ctx.author.name} runs /trend {topic!r} ({span.label})")

    def _trend(self, guild_id: int, topic: str, vector, user_id: int | None, period: Period):
        mirror = self.bot.mirror
        snap = mirror.snapshot()
        rows = np.flatnonzero(scope_mask(snap, guild_id, period, embedded=True, include_duplicates=False))
        if len(rows) < MIN_TREND_MESSAGES:
            return None
        sims = similarities(snap, rows, vector)
        on = on_topic(mirror.corpus, rows, sims, topic)
        local = local_micros(snap.time[rows], self.tz)
        buckets = make_buckets(local, period, self.tz)
        totals = bucket_counts(local, buckets)
        hits = bucket_counts(local[on], buckets)
        with np.errstate(invalid="ignore", divide="ignore"):
            server = np.where(totals > 0, hits / np.maximum(totals, 1), np.nan)

        users = snap.user_id[rows]
        on_users, on_counts = np.unique(users[on], return_counts=True)
        all_users, all_counts = np.unique(users, return_counts=True)
        totals_by_user = dict(zip(all_users.tolist(), all_counts.tolist()))
        ignored = {int(u) for u in self.bot.config.semantic_ignored_user_ids}
        ranked = [
            (int(u), int(n), n / totals_by_user[int(u)])
            for u, n in sorted(zip(on_users.tolist(), on_counts.tolist()), key=lambda x: -x[1])
            if int(u) not in ignored and totals_by_user[int(u)] >= 50
        ][:8]
        chart_users = [user_id] if user_id else [u for u, *_ in ranked[:3]]
        series = []
        for u in chart_users:
            mask = users == u
            user_totals = bucket_counts(local[mask], buckets)
            user_hits = bucket_counts(local[mask & on], buckets)
            with np.errstate(invalid="ignore", divide="ignore"):
                values = np.where(user_totals >= 20, user_hits / np.maximum(user_totals, 1), np.nan)
            series.append((u, values))

        valid = np.flatnonzero(~np.isnan(server))
        peak = None
        if len(valid):
            best = valid[np.nanargmax(server[valid])]
            peak = (buckets.starts[best], float(server[best]))
        split = np.quantile(local, 2 / 3)
        recent = local >= split
        before_share = on[~recent].mean() if (~recent).any() else 0.0
        recent_share = on[recent].mean() if recent.any() else 0.0
        change = (recent_share - before_share) / before_share if before_share else 0.0
        example = None
        if on.any():
            idx = rows[np.flatnonzero(on)[np.argmax(sims[on])]]
            example = (idx, mirror.contents([idx])[0])
        return {
            "x": buckets.starts,
            "server": server,
            "series": series,
            "users": ranked,
            "unit": buckets.unit,
            "total": len(rows),
            "on": int(on.sum()),
            "peak": peak,
            "change": change,
            "example": example,
        }

    # ------------------------------------------------------------- trends

    @discord.slash_command(name="trends", description="Which topics are rising or fading")
    @discord.option("user", discord.Member, description="Only this user's messages.", required=False, default=None)
    @discord.option("period", str, description=period_option("last 12 months"), required=False, default=None)
    async def trends(self, ctx: discord.ApplicationContext, user: discord.Member | None, period: str | None) -> None:
        if not await self._start(ctx, semantic=True):
            return
        lang = i18n.of(self.bot, ctx)
        span = await self._period(ctx, period, "last 12 months")
        if span is None:
            return
        result = await asyncio.to_thread(self._trends, ctx.guild.id, user.id if user else None, span, lang)
        if result is None:
            await ephemeral_notice(ctx, T(lang, "not_enough_embedded", label=span.label))
            return
        topics, shares, changes, x, series, unit, total = result
        who = user.display_name if user else ctx.guild.name
        embed = embeds.info(T(lang, "trends_title", who=who, label=span.label), lang=lang)
        embed.description = T(lang, "trends_description", total=i18n.num(lang, total), count=len(topics))
        embed.add_field(
            name=T(lang, "topics"),
            value="\n".join(
                f"**{topic.label}** — {i18n.pct(lang, share)} · {_trend_arrow(change, lang)}"
                for topic, share, change in zip(topics, shares, changes)
            )[:1024],
            inline=False,
        )
        rising = max(range(len(topics)), key=lambda i: changes[i])
        fading = min(range(len(topics)), key=lambda i: changes[i])
        if changes[rising] >= 0.25:
            embed.add_field(
                name=T(lang, "rising"),
                value=f"**{topics[rising].label}**\n“{_snippet(topics[rising].example, 90)}”",
                inline=True,
            )
        if changes[fading] <= -0.2:
            embed.add_field(
                name=T(lang, "fading"),
                value=f"**{topics[fading].label}**\n“{_snippet(topics[fading].example, 90)}”",
                inline=True,
            )
        png = await asyncio.to_thread(
            charts.line_chart,
            x,
            series,
            T(lang, "trends_chart_title"),
            T(lang, "trends_chart_subtitle", count=len(series), per=_unit(lang, unit, "per")),
            percent=True,
            lang=lang,
        )
        await self._send(ctx, Report(embed, png), "send trends")
        print(f"{ctx.author.name} runs /trends for {who} ({span.label})")

    def _trends(self, guild_id: int, user_id: int | None, period: Period, lang: str = "en"):
        mirror = self.bot.mirror
        snap = mirror.snapshot()
        rows = np.flatnonzero(
            scope_mask(snap, guild_id, period, user_id=user_id, embedded=True, include_duplicates=False)
        )
        if user_id is None and self.bot.config.semantic_ignored_user_ids:
            ignored = np.array([int(u) for u in self.bot.config.semantic_ignored_user_ids], dtype=np.int64)
            rows = rows[~np.isin(snap.user_id[rows], ignored)]
        if len(rows) < MIN_TREND_MESSAGES:
            return None
        sample = rows
        if len(sample) > TOPIC_SAMPLE:
            sample = np.sort(np.random.default_rng().choice(sample, TOPIC_SAMPLE, replace=False))
        matrix = np.asarray(snap.embeddings[sample], dtype=np.float32)
        topics = cluster_topics(
            mirror.contents(sample), matrix, self.stopwords, k=8 if len(rows) >= 2000 else 5, lang=lang
        )
        centers = np.stack([t.center for t in topics])
        assigned = assign_clusters(snap, rows, centers)
        local = local_micros(snap.time[rows], self.tz)
        split = np.quantile(local, 2 / 3)
        recent = local >= split
        shares, changes = [], []
        for i in range(len(topics)):
            mine = assigned == i
            shares.append(float(mine.mean()))
            before = mine[~recent].mean() if (~recent).any() else 0.0
            after = mine[recent].mean() if recent.any() else 0.0
            changes.append((after - before) / before if before else 0.0)
        buckets = make_buckets(local, period, self.tz)
        totals = bucket_counts(local, buckets)
        series = []
        for i in range(min(5, len(topics))):
            hits = bucket_counts(local[assigned == i], buckets)
            with np.errstate(invalid="ignore", divide="ignore"):
                values = np.where(totals >= 10, hits / np.maximum(totals, 1), np.nan)
            series.append((topics[i].label.split(" · ")[0][:24], values))
        return topics, shares, changes, buckets.starts, series, buckets.unit, len(rows)

    # ------------------------------------------------------------ compare

    @discord.slash_command(name="compare", description="Compare two users side by side")
    @discord.option("first", discord.Member, description="First user.")
    @discord.option("second", discord.Member, description="Second user.")
    @discord.option("period", str, description=period_option("all time"), required=False, default=None)
    async def compare(self, ctx: discord.ApplicationContext, first: discord.Member, second: discord.Member, period: str | None) -> None:
        if not await self._start(ctx):
            return
        lang = i18n.of(self.bot, ctx)
        if first.id == second.id:
            await ephemeral_notice(ctx, T(lang, "same_person"))
            return
        span = await self._period(ctx, period, "all")
        if span is None:
            return
        result = await asyncio.to_thread(self._compare, ctx.guild.id, first.id, second.id, span, lang)
        if result is None:
            await ephemeral_notice(ctx, T(lang, "both_need", label=span.label))
            return
        embed = embeds.info(
            T(lang, "compare_title", first=first.display_name, second=second.display_name, label=span.label),
            lang=lang,
        )
        jump = T(lang, "jump")
        for member, stats in ((first, result["a"]), (second, result["b"])):
            hour = int(np.argmax(stats["hours"]))
            value = [
                T(lang, "compare_messages", count=i18n.num(lang, stats["count"])),
                T(lang, "compare_days", days=i18n.num(lang, stats["days"])),
                T(lang, "compare_words", words=i18n.num(lang, stats["words"], 1)),
                T(lang, "compare_hour", hour=f"{hour:02d}:00"),
                T(lang, "compare_channel", channel=stats["channel"]),
            ]
            if stats["distinct"]:
                value.append(T(
                    lang, "compare_says",
                    words=", ".join(discord.utils.escape_markdown(w) for w, _ in stats["distinct"][:6]),
                ))
            embed.add_field(name=member.display_name, value="\n".join(value)[:1024], inline=True)
        shared = []
        if self.bot.semantic.ready:
            style = await self._style_similarity(ctx.guild.id, first.id, second.id)
            if style is not None:
                shared.append(T(lang, "style_similarity", share=i18n.pct(lang, max(style, 0))))
        if result.get("topic_overlap") is not None:
            shared.append(T(lang, "topic_overlap", share=i18n.pct(lang, result["topic_overlap"])))
            if result.get("shared_topic"):
                shared.append(T(lang, "shared_topic", topic=result["shared_topic"]))
        shared.append(T(lang, "hour_overlap", share=i18n.pct(lang, result["hour_overlap"])))
        embed.add_field(name=T(lang, "together"), value="\n".join(shared), inline=False)
        if result.get("pair"):
            (ia, ta), (ib, tb), sim = result["pair"]
            snap = self.bot.mirror.snapshot()
            url_a = _jump(ctx.guild.id, int(snap.channel_id[ia]), int(snap.message_id[ia]))
            url_b = _jump(ctx.guild.id, int(snap.channel_id[ib]), int(snap.message_id[ib]))
            embed.add_field(
                name=T(lang, "alike", share=i18n.pct(lang, sim)),
                value=f"{first.display_name}: “{_snippet(ta, 90)}” · [{jump}]({url_a})\n"
                f"{second.display_name}: “{_snippet(tb, 90)}” · [{jump}]({url_b})",
                inline=False,
            )
        png = await asyncio.to_thread(
            charts.line_chart,
            list(range(24)),
            [
                (first.display_name, result["a"]["hours"] / max(result["a"]["hours"].sum(), 1)),
                (second.display_name, result["b"]["hours"] / max(result["b"]["hours"].sum(), 1)),
            ],
            T(lang, "compare_chart_title"),
            T(lang, "compare_chart_subtitle", tz=self.tz),
            percent=True,
            dates=False,
            lang=lang,
        )
        await self._send(ctx, Report(embed, png), "send compare")
        print(f"{ctx.author.name} compares {first.display_name} and {second.display_name} ({span.label})")

    async def _style_similarity(self, guild_id: int, a: int, b: int) -> float | None:
        result = await self.bot.semantic.centroids(guild_id)
        ia = np.flatnonzero(result.user_ids == a)
        ib = np.flatnonzero(result.user_ids == b)
        if len(ia) == 0 or len(ib) == 0 or len(result.user_ids) < 3:
            return None
        centered = result.matrix - result.matrix.mean(axis=0)
        va, vb = centered[ia[0]], centered[ib[0]]
        return float(va @ vb / max(np.linalg.norm(va) * np.linalg.norm(vb), 1e-9))

    def _compare(self, guild_id: int, a: int, b: int, period: Period, lang: str = "en"):
        mirror = self.bot.mirror
        snap = mirror.snapshot()
        rows_a = np.flatnonzero(scope_mask(snap, guild_id, period, user_id=a))
        rows_b = np.flatnonzero(scope_mask(snap, guild_id, period, user_id=b))
        if len(rows_a) == 0 or len(rows_b) == 0:
            return None
        clean = lambda rows: rows[snap.usable[rows] & ~snap.duplicate[rows]]  # noqa: E731
        ua, ub = clean(rows_a), clean(rows_b)
        both = np.concatenate([ua, ub])

        def stats(rows, usable_rows, other):
            act = _activity(snap, rows, period, self.tz)
            channels, counts = np.unique(snap.channel_id[rows], return_counts=True)
            lengths = mirror.corpus.row_lengths(usable_rows.astype(np.uint32).tolist())
            return {
                "count": len(rows),
                "days": act.active_days,
                "hours": act.hours.astype(np.float64),
                "channel": int(channels[np.argmax(counts)]),
                "words": float(np.mean(lengths)) if lengths else 0.0,
                "distinct": distinctive_words(mirror.corpus, usable_rows, both, self.stopwords, limit=6, min_count=3),
            }

        result = {"a": stats(rows_a, ua, ub), "b": stats(rows_b, ub, ua)}
        pa = result["a"]["hours"] / max(result["a"]["hours"].sum(), 1)
        pb = result["b"]["hours"] / max(result["b"]["hours"].sum(), 1)
        result["hour_overlap"] = float(np.minimum(pa, pb).sum())

        if self.bot.semantic.ready:
            ea = rows_a[(snap.state[rows_a] == 1) & ~snap.duplicate[rows_a]]
            eb = rows_b[(snap.state[rows_b] == 1) & ~snap.duplicate[rows_b]]
            if len(ea) >= 60 and len(eb) >= 60:
                rng = np.random.default_rng()
                sa = np.sort(rng.choice(ea, min(len(ea), PAIR_SAMPLE), replace=False))
                sb = np.sort(rng.choice(eb, min(len(eb), PAIR_SAMPLE), replace=False))
                ma = np.asarray(snap.embeddings[sa], dtype=np.float32)
                mb = np.asarray(snap.embeddings[sb], dtype=np.float32)
                topics = cluster_topics(
                    mirror.contents(np.concatenate([sa, sb])), np.vstack([ma, mb]), self.stopwords, k=8, lang=lang
                )
                centers = np.stack([t.center for t in topics])
                la = ((ma[:, None, :] - centers[None]) ** 2).sum(-1).argmin(1)
                lb = ((mb[:, None, :] - centers[None]) ** 2).sum(-1).argmin(1)
                qa = np.bincount(la, minlength=len(topics)) / len(la)
                qb = np.bincount(lb, minlength=len(topics)) / len(lb)
                result["topic_overlap"] = float(np.minimum(qa, qb).sum())
                result["shared_topic"] = topics[int(np.argmax(np.minimum(qa, qb)))].label
                na = ma / np.linalg.norm(ma, axis=1, keepdims=True)
                nb = mb / np.linalg.norm(mb, axis=1, keepdims=True)
                sims = na @ nb.T
                ta, tb = mirror.contents(sa), mirror.contents(sb)
                for flat in np.argsort(-sims, axis=None)[:200]:
                    i, j = divmod(int(flat), len(sb))
                    if " ".join(ta[i].lower().split()) == " ".join(tb[j].lower().split()):
                        continue
                    if len(ta[i]) < 15 or len(tb[j]) < 15:
                        continue
                    result["pair"] = ((sa[i], ta[i]), (sb[j], tb[j]), float(sims[i, j]))
                    break
        return result

    # ------------------------------------------------------------ similar

    @discord.slash_command(name="similar", description="Find messages similar to a message or text")
    @discord.option("message", str, description="Message link or ID, or any text.")
    @discord.option("user", discord.Member, description="Only this user's messages.", required=False, default=None)
    @discord.option("channel", discord.TextChannel, description="Only this channel.", required=False, default=None)
    async def similar(self, ctx: discord.ApplicationContext, message: str, user: discord.Member | None, channel: discord.TextChannel | None) -> None:
        if not await self._start(ctx, semantic=True):
            return
        lang = i18n.of(self.bot, ctx)
        guild = ctx.guild
        mirror = self.bot.mirror
        source_id = None
        text = message.strip()
        vector = None
        match = _message_reference.match(text)
        if match:
            link_channel, message_id = match.groups()
            source_id = int(message_id)
            idx = int(mirror.indices_of([source_id])[0])
            snap = mirror.snapshot()
            if idx >= 0 and snap.state[idx] == 1:
                vector = np.asarray(snap.embeddings[idx], dtype=np.float32)
                text = mirror.contents([idx])[0]
            elif idx >= 0:
                text = mirror.contents([idx])[0]
            else:
                target = guild.get_channel(int(link_channel)) if link_channel else ctx.channel
                try:
                    text = (await target.fetch_message(source_id)).content
                except (discord.HTTPException, AttributeError):
                    await ephemeral_notice(ctx, T(lang, "message_not_found"))
                    return
        if vector is None:
            if not text:
                await ephemeral_notice(ctx, T(lang, "message_no_text"))
                return
            vector = (await get_embedder(self.bot.config).encode_passages([text]))[0]
        rows = await self.bot.semantic.search(
            guild.id, vector, user_id=user.id if user else None,
            channel_id=channel.id if channel else None, limit=12,
        )
        own = " ".join(text.lower().split())
        rows = [r for r in rows if r[0] != source_id and " ".join(r[3].lower().split()) != own][:8]
        if not rows:
            await ephemeral_notice(ctx, T(lang, "no_similar"))
            return
        embed = embeds.info(T(lang, "similar_title"), lang=lang)
        lines = [T(lang, "similar_to", text=_snippet(text, 150)), ""]
        jump = T(lang, "jump")
        for message_id, channel_id, author, content, when, sim in rows:
            unix = int(when.replace(tzinfo=timezone.utc).timestamp())
            lines.append(
                f"**{i18n.pct(lang, sim)}** <@{author}> <t:{unix}:R>: {_snippet(content)}"
                f" · [{jump}]({_jump(guild.id, channel_id, message_id)})"
            )
        embed.description = "\n".join(lines)[:4096]
        await try_message(ctx.edit(embed=embed), "send similar messages")
        print(f"{ctx.author.name} runs /similar in {guild.name}")

    # -------------------------------------------------------- on this day

    @discord.slash_command(name="on-this-day", description="What was said on this date in past years")
    @discord.option("date", str, description="Day like 'march 15', '15.03' or '2024-03-15' (default: today).", required=False, default=None)
    @discord.option("user", discord.Member, description="Only this user's messages.", required=False, default=None)
    async def on_this_day(self, ctx: discord.ApplicationContext, date: str | None, user: discord.Member | None) -> None:
        if not await self._start(ctx):
            return
        lang = i18n.of(self.bot, ctx)
        today = datetime.now(ZoneInfo(self.tz)).date()
        try:
            month, day = _month_day(date, today, lang)
        except ValueError as exc:
            await ephemeral_notice(ctx, str(exc))
            return
        years = await asyncio.to_thread(self._on_this_day, ctx.guild.id, month, day, user.id if user else None, today.year)
        label = f"{day:02d} {i18n.month_name(lang, month)}"
        if not years:
            await ephemeral_notice(ctx, T(lang, "nothing_on_day", label=label))
            return
        embed = embeds.info(
            T(lang, "otd_title", label=label) + (f" · {user.display_name}" if user else ""), lang=lang
        )
        snap = self.bot.mirror.snapshot()
        jump = T(lang, "jump")
        for year, count, picks in years[:6]:
            lines = []
            for idx, content in picks:
                url = _jump(ctx.guild.id, int(snap.channel_id[idx]), int(snap.message_id[idx]))
                lines.append(f"<@{int(snap.user_id[idx])}>: “{_snippet(content, 110)}” · [{jump}]({url})")
            ago = today.year - year
            embed.add_field(
                name=T(lang, "otd_year", year=year, ago=ago, s="s" if ago != 1 else "", count=i18n.num(lang, count)),
                value="\n".join(lines)[:1024] or "—",
                inline=False,
            )
        await try_message(ctx.edit(embed=embed), "send on this day")
        print(f"{ctx.author.name} runs /on-this-day {label} in {ctx.guild.name}")

    def _on_this_day(self, guild_id: int, month: int, day: int, user_id: int | None, current_year: int):
        mirror = self.bot.mirror
        snap = mirror.snapshot()
        rows = np.flatnonzero(scope_mask(snap, guild_id, Period(None, None, "all"), user_id=user_id))
        if len(rows) == 0:
            return []
        days = (local_micros(snap.time[rows], self.tz) // MICROS_PER_DAY).astype("datetime64[D]")
        months = days.astype("datetime64[M]")
        month_of = months.astype(np.int64) % 12 + 1
        day_of = (days - months).astype(np.int64) + 1
        year_of = days.astype("datetime64[Y]").astype(np.int64) + 1970
        hit = (month_of == month) & (day_of == day) & (year_of < current_year)
        result = []
        rng = np.random.default_rng(month * 100 + day)
        for year in sorted(set(year_of[hit].tolist()), reverse=True):
            year_rows = rows[hit & (year_of == year)]
            good = year_rows[snap.usable[year_rows] & ~snap.duplicate[year_rows]]
            contents = mirror.contents(good) if len(good) else []
            candidates = [(i, c) for i, c in zip(good, contents) if 25 <= len(c) <= 300 and "<@" not in c]
            if not candidates:
                candidates = list(zip(good, contents))
            picks = [candidates[i] for i in rng.choice(len(candidates), min(2, len(candidates)), replace=False)] if candidates else []
            result.append((year, len(year_rows), picks))
        return result


def _month_day(text: str | None, today: date, lang: str = "en") -> tuple[int, int]:
    from .periods import MONTHS

    if not text or not text.strip():
        return today.month, today.day
    t = text.strip().lower()
    for pattern, order in (
        (r"(\d{4})-(\d{1,2})-(\d{1,2})", "ymd"),
        (r"(\d{1,2})[./](\d{1,2})(?:[./]\d{2,4})?", "dm"),
        (r"(\d{1,2})-(\d{1,2})", "md"),
    ):
        match = re.fullmatch(pattern, t)
        if match:
            parts = list(map(int, match.groups()))
            if order == "ymd":
                month, day = parts[1], parts[2]
            elif order == "dm":
                day, month = parts
            else:
                month, day = parts
            break
    else:
        match = re.fullmatch(r"([^\W\d_]+)\.?\s+(\d{1,2})|(\d{1,2})\.?\s+([^\W\d_]+)", t)
        if not match or (match.group(1) or match.group(4)) not in MONTHS:
            raise ValueError(T(lang, "bad_day"))
        month = MONTHS[match.group(1) or match.group(4)]
        day = int(match.group(2) or match.group(3))
    try:
        date(2000, month, day)  # leap year accepts 29 Feb
    except ValueError:
        raise ValueError(T(lang, "no_such_day")) from None
    return month, day
