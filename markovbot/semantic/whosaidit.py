"""Style commands: guess who would say a phrase (/whosaidit), find
writing-style soulmates (/soulmate) and likely alt accounts
(/altdetector). /whosaidit and /altdetector use the stylometry models;
/soulmate compares embedding centroids."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import discord

from .. import i18n
from ..i18n import Strings
from ..insights import poster
from ..util import ephemeral_notice, is_blocked, safe_defer, try_message
from .embedder import get_embedder
from .store import MIN_STYLE_MESSAGES, AltEvidence
from .stylometry import AltPair, SharedHabit

if TYPE_CHECKING:
    from ..bot import MarkovBot

T = Strings({
    "server_only": ("Cannot run command here.", "Bu komut burada çalışmaz."),
    "semantic_unavailable": (
        "Semantic features are not set up on this server's database"
        " — ask the bot owner to run /embed.",
        "Anlamsal özellikler bu sunucunun veritabanında kurulu değil"
        " — bot sahibinden /embed çalıştırmasını iste.",
    ),
    "embedder_missing": (
        "The embedding model dependencies are missing — ask the bot owner"
        " to install them and run /embed.",
        "Gömme modelinin bağımlılıkları eksik — bot sahibinden bunları"
        " kurup /embed çalıştırmasını iste.",
    ),
    "no_profiles": (
        "No style profiles yet — ask the bot owner to run /embed.",
        "Henüz üslup profili yok — bot sahibinden /embed çalıştırmasını iste.",
    ),
    "not_enough": (
        "Not enough embedded messages from {name} yet.",
        "Henüz yeterince gömülmüş mesaj yok (kullanıcı: {name}).",
    ),
    "training": (
        "Still learning this server's writing styles — try again in a few minutes.",
        "Bu sunucunun yazım üslupları hâlâ öğreniliyor — birkaç dakika sonra tekrar dene.",
    ),
    "low_confidence": (
        "Low confidence: this phrase doesn't point clearly at anyone.",
        "Düşük güven: bu ifade belirgin biçimde kimseyi işaret etmiyor.",
    ),
    "no_pairs": (
        "No pair of users stands out (or fewer than 3 style profiles yet).",
        "Öne çıkan bir kullanıcı çifti yok (ya da henüz 3'ten az üslup profili var).",
    ),
    "no_alts": (
        "No likely alts for {name}: nobody's writing stands out as theirs.",
        "{name} için olası yan hesap yok: kimsenin yazımı belirgin biçimde ona benzemiyor.",
    ),
    "user_subtitle": (
        "likely alts among {profiles} style profiles · at least {threshold} messages each",
        "{profiles} üslup profili arasında olası yan hesaplar · her biri en az {threshold} mesaj",
    ),
    "why": ("Why", "Neden"),
    "overall": ("Overall", "Genel"),
    "pair_rank": ("#{rank} most alike of {total} pairs", "{total} çift içinde en benzer {rank}."),
    "signal_chars": ("Spelling", "Yazım"),
    "signal_words": ("Vocabulary", "Kelime dağarcığı"),
    "signal_topics": ("Topics", "Konular"),
    "signal_habits": ("Habits", "Alışkanlıklar"),
    "habit_value": ("{a} / {b} · server {server}", "{a} / {b} · sunucu {server}"),
    "chars_value": ("{n} characters", "{n} karakter"),
    "per_100": ("{n} per 100 characters", "100 karakterde {n}"),
    "active": ("Active", "Aktiflik"),
    "active_value": ("{a}: {a_from} – {a_to} · {b}: {b_from} – {b_to}", "{a}: {a_from} – {a_to} · {b}: {b_from} – {b_to}"),
    "never_overlap": ("never active in the same period", "hiç aynı dönemde aktif olmamışlar"),
    "peak_hours": ("Peak hours", "Yoğun saatler"),
    "hours_value": ("{a}: {a_hours} · {b}: {b_hours}", "{a}: {a_hours} · {b}: {b_hours}"),
    "shared_channels": ("Shared channels", "Ortak kanallar"),
    "shared_words": ("Words they both lean on", "İkisinin de sık kullandığı kelimeler"),
    "similar_messages": ("Similar messages", "Benzer mesajlar"),
    "similar": ("{pct} similar", "{pct} benzer"),
    "habit_length": ("Message length", "Mesaj uzunluğu"),
    "habit_capitals": ("Capital letters", "Büyük harf oranı"),
    "habit_capitalized": ("Starts with a capital", "Büyük harfle başlama"),
    "habit_full_stop": ("Ends with . ! or ?", ". ! ya da ? ile bitirme"),
    "habit_commas": ("Commas", "Virgül"),
    "habit_ellipsis": ("Uses “...”", "“...” kullanımı"),
    "habit_question": ("Questions", "Soru"),
    "habit_exclaim": ("Exclamation marks", "Ünlem"),
    "habit_lowercase": ("All lowercase", "Tamamen küçük harf"),
    "habit_emoji": ("Emoji", "Emoji"),
    "habit_custom_emoji": ("Server emoji", "Sunucu emojisi"),
    "habit_laugh": ("Laughing (haha, lol, xd)", "Gülme (haha, lol, xd)"),
    "habit_link": ("Links", "Bağlantı"),
    "habit_mention": ("Mentions", "Etiketleme"),
    "habit_stretched": ("Stretched letters (sooo)", "Uzatılmış harfler (çoook)"),
    "habit_apostrophe": ("Apostrophes", "Kesme işareti"),
    "habit_quotes": ("Quotation marks", "Tırnak işareti"),
    "strong": ("strong", "güçlü"),
    "possible": ("possible", "olası"),
    "mutual": ("each other's closest match", "birbirinin en yakın eşi"),
    "alts_title": ("Possible alts", "Olası yan hesaplar"),
    "alts_footer": (
        "Style similarity is a hint, not proof.",
        "Üslup benzerliği bir ipucudur, kanıt değil.",
    ),
    "whosaidit_kicker": ("Who said it", "Kim söyler"),
    "most_likely": ("Most likely", "En olası"),
    "soulmates_kicker": ("Style soulmates", "Üslup ruh eşleri"),
    "closest": ("Closest voices", "En yakın üsluplar"),
    "alts_kicker": ("Alt detector", "Yan hesap dedektörü"),
    "alts_subtitle": (
        "pairs whose writing stands out as alike, among {profiles} style profiles"
        " · at least {threshold} messages each",
        "{profiles} üslup profili arasında yazımı belirgin biçimde benzeyen çiftler"
        " · her biri en az {threshold} mesaj",
    ),
    "messages": ("{count} messages", "{count} mesaj"),
    "pair_messages": ("{a} / {b} messages", "{a} / {b} mesaj"),
})


# /whosaidit flags its guess as weak below this top probability.
CONFIDENT_PROBABILITY = 0.3
# /altdetector pair scores are standard deviations above the average
# pair, after the hubness correction. With one account's messages split
# in two on real servers, the halves mostly scored 2-4 and few unrelated
# pairs passed 3.5. Pairs under ALT_MIN_SCORE are not shown; pairs at
# ALT_STRONG_SCORE or more that are each other's closest match are
# labelled strong.
ALT_MIN_SCORE = 2.5
ALT_STRONG_SCORE = 3.5
ALT_LIMIT = 10
# /altdetector user: at most this many matches, each scoring at least
# ALT_USER_MIN_SCORE and among the user's ALT_NEAREST closest profiles
# (or with the user among theirs). With accounts split in two on real
# servers, this found 23-38 of 40 halves with 300 messages while giving
# a match to 4-10% of all users; at the pair list's 2.5 it was 20-33%.
ALT_USER_LIMIT = 3
ALT_USER_MIN_SCORE = 3.0
ALT_NEAREST = 3


def _truncate(text: str, length: int) -> str:
    return text if len(text) <= length else text[: length - 1] + "…"


class StyleCog(discord.Cog):
    def __init__(self, bot: "MarkovBot") -> None:
        self.bot = bot

    async def _guard(
        self,
        ctx: discord.ApplicationContext,
        lang: str,
        *,
        needs_embedder: bool = True,
    ) -> bool:
        if is_blocked(self.bot, ctx):
            await try_message(ctx.delete(), "delete deferred reply")
            return False
        if ctx.guild is None:
            await ephemeral_notice(ctx, T(lang, "server_only"))
            return False
        if not self.bot.semantic.available:
            await ephemeral_notice(ctx, T(lang, "semantic_unavailable"))
            return False
        if not self.bot.semantic.ready:
            await ephemeral_notice(ctx, self.bot.semantic.warming_up_notice(lang))
            return False
        if needs_embedder and not await get_embedder(self.bot.config).available():
            await ephemeral_notice(ctx, T(lang, "embedder_missing"))
            return False
        return True

    async def _ranking(
        self,
        ctx: discord.ApplicationContext,
        title: str,
        matches: list[tuple[int, float, int]],
        lang: str,
    ) -> poster.Ranking:
        found = await poster.people(self.bot, ctx.guild, [u for u, _, _ in matches], lang)
        return poster.Ranking(title, [
            poster.Row(
                found[user_id].name,
                i18n.pct(lang, max(similarity, 0.0)),
                max(similarity, 0.0),
                T(lang, "messages", count=i18n.num(lang, message_count)),
                found[user_id],
            )
            for user_id, similarity, message_count in matches
        ])

    @discord.slash_command(
        name="whosaidit",
        description="Guess which user would say a phrase",
    )
    @discord.option("phrase", str, description="Phrase to attribute.")
    async def whosaidit(
        self, ctx: discord.ApplicationContext, phrase: str
    ) -> None:
        if not await safe_defer(ctx):
            return
        lang = i18n.of(self.bot, ctx)
        if not await self._guard(ctx, lang, needs_embedder=False):
            return

        models, building = await self.bot.semantic.style_models(ctx.guild.id)
        if models is None:
            await ephemeral_notice(ctx, T(lang, "training"))
            return
        if models.attribution is None:
            await ephemeral_notice(
                ctx, T(lang, "training" if building else "no_profiles")
            )
            return
        matches = await asyncio.to_thread(models.attribution.rank, phrase, 3)

        print(
            f"{ctx.author.name} plays whosaidit in {ctx.guild.name}"
            f" with phrase {phrase}"
        )
        card = poster.Poster(
            "whosaidit",
            f"{T(lang, 'whosaidit_kicker')}  ·  {ctx.guild.name}",
            _truncate(poster.plain(phrase, ctx.guild, lang), 160),
            title_style="quote",
            blocks=[await self._ranking(ctx, T(lang, "most_likely"), matches, lang)],
            lang=lang,
        )
        if matches[0][1] < CONFIDENT_PROBABILITY:
            card.blocks.append(poster.Note(T(lang, "low_confidence")))
        await poster.send(ctx, card, "send whosaidit results")

    @discord.slash_command(
        name="soulmate",
        description="Find whose writing style matches a user's",
    )
    @discord.option("user", discord.Member, description="User to match.")
    async def soulmate(
        self, ctx: discord.ApplicationContext, user: discord.Member
    ) -> None:
        if not await safe_defer(ctx):
            return
        lang = i18n.of(self.bot, ctx)
        if not await self._guard(ctx, lang):
            return

        centroid = await self.bot.semantic.user_centroid(
            ctx.guild.id, user.id
        )
        if centroid is None:
            await ephemeral_notice(
                ctx, T(lang, "not_enough", name=user.display_name)
            )
            return

        matches = await self.bot.semantic.top_style_matches(
            ctx.guild.id, centroid, limit=3, exclude_user_id=user.id
        )
        if not matches:
            await ephemeral_notice(ctx, T(lang, "no_profiles"))
            return

        print(
            f"{ctx.author.name} finds soulmates for {user.display_name}"
            f" in {ctx.guild.name}"
        )
        card = poster.Poster(
            "soulmate",
            f"{T(lang, 'soulmates_kicker')}  ·  {ctx.guild.name}",
            user.display_name,
            person=await poster.member_person(self.bot, user),
            blocks=[await self._ranking(ctx, T(lang, "closest"), matches, lang)],
            lang=lang,
        )
        await poster.send(ctx, card, "send soulmate results")

    def _alt_pair(
        self, pair: AltPair, found: dict, lang: str
    ) -> poster.Pair:
        strong = pair.mutual and pair.score >= ALT_STRONG_SCORE
        note = T(
            lang,
            "pair_messages",
            a=i18n.num(lang, pair.count_a),
            b=i18n.num(lang, pair.count_b),
        )
        if pair.mutual:
            note = f"{note} · {T(lang, 'mutual')}"
        return poster.Pair(
            found[pair.user_a],
            found[pair.user_b],
            T(lang, "strong" if strong else "possible"),
            min(pair.score / (ALT_STRONG_SCORE * 1.5), 1.0),  # meter full at 5.25
            note,
        )

    @discord.slash_command(
        name="altdetector",
        description="Find users with suspiciously similar writing styles",
    )
    @discord.option(
        "threshold",
        int,
        description="Minimum messages each account needs to be listed.",
        required=False,
        default=MIN_STYLE_MESSAGES,
        min_value=MIN_STYLE_MESSAGES,
        max_value=100_000,
    )
    @discord.option(
        "user",
        discord.Member,
        description="Show this user's likely alts, with the evidence.",
        required=False,
        default=None,
    )
    async def altdetector(
        self,
        ctx: discord.ApplicationContext,
        threshold: int,
        user: discord.Member | None,
    ) -> None:
        if not await safe_defer(ctx):
            return
        lang = i18n.of(self.bot, ctx)
        if not await self._guard(ctx, lang, needs_embedder=False):
            return

        models, building = await self.bot.semantic.style_models(ctx.guild.id, user.id if user else None)
        if models is None or (models.alts is None and building):
            await ephemeral_notice(ctx, T(lang, "training"))
            return
        threshold = max(int(threshold), MIN_STYLE_MESSAGES)
        if user is not None:
            await self._user_alts(ctx, models.alts, user, threshold, lang)
            return
        pairs = [] if models.alts is None else models.alts.pairs(
            min_score=ALT_MIN_SCORE, limit=ALT_LIMIT, min_messages=threshold
        )
        if not pairs:
            await ephemeral_notice(ctx, T(lang, "no_pairs"))
            return

        print(
            f"{ctx.author.name} runs altdetector in {ctx.guild.name}"
            f" (threshold {threshold})"
        )
        found = await poster.people(
            self.bot,
            ctx.guild,
            [u for pair in pairs for u in (pair.user_a, pair.user_b)],
            lang,
        )
        profiles = int((models.alts.counts >= threshold).sum())
        card = poster.Poster(
            "altdetector",
            f"{T(lang, 'alts_kicker')}  ·  {ctx.guild.name}",
            T(lang, "alts_title"),
            subtitle=T(
                lang,
                "alts_subtitle",
                profiles=i18n.num(lang, profiles),
                threshold=i18n.num(lang, threshold),
            ),
            blocks=[
                poster.Pairs("", [self._alt_pair(p, found, lang) for p in pairs]),
                poster.Note(T(lang, "alts_footer")),
            ],
            lang=lang,
        )
        await poster.send(ctx, card, "send altdetector results")

    async def _user_alts(
        self,
        ctx: discord.ApplicationContext,
        index,
        user: discord.Member,
        threshold: int,
        lang: str,
    ) -> None:
        matches = None if index is None else index.matches(
            user.id,
            min_score=ALT_USER_MIN_SCORE,
            limit=ALT_USER_LIMIT,
            min_messages=threshold,
            nearest=ALT_NEAREST,
        )
        if matches is None:
            await ephemeral_notice(ctx, T(lang, "not_enough", name=user.display_name))
            return
        if not matches:
            await ephemeral_notice(ctx, T(lang, "no_alts", name=user.display_name))
            return

        print(
            f"{ctx.author.name} runs altdetector for {user.display_name}"
            f" in {ctx.guild.name} (threshold {threshold})"
        )
        found = await poster.people(
            self.bot, ctx.guild, [user.id] + [m.user_b for m in matches], lang
        )
        evidence = await asyncio.gather(*(
            self.bot.semantic.alt_evidence(ctx.guild.id, index, user.id, m.user_b)
            for m in matches
        ))
        blocks: list = []
        for match, proof in zip(matches, evidence):
            blocks.append(poster.Pairs("", [self._alt_pair(match, found, lang)]))
            blocks.extend(self._evidence_blocks(
                ctx.guild, found[user.id], found[match.user_b], proof, lang
            ))
        blocks.append(poster.Note(T(lang, "alts_footer")))
        profiles = int((index.counts >= threshold).sum())
        card = poster.Poster(
            "altdetector",
            f"{T(lang, 'alts_kicker')}  ·  {ctx.guild.name}",
            user.display_name,
            subtitle=T(
                lang,
                "user_subtitle",
                profiles=i18n.num(lang, profiles),
                threshold=i18n.num(lang, threshold),
            ),
            person=found[user.id],
            blocks=blocks,
            lang=lang,
        )
        await poster.send(ctx, card, "send altdetector user results")

    def _evidence_blocks(
        self, guild, a: poster.Person, b: poster.Person, proof: AltEvidence, lang: str
    ) -> list:
        facts = []
        for key in ("overall", "chars", "words", "topics", "habits"):
            if key not in proof.signals:
                continue
            label = T(lang, "overall" if key == "overall" else f"signal_{key}")
            _, rank, total = proof.signals[key]
            facts.append((label, T(
                lang, "pair_rank", rank=i18n.num(lang, rank), total=i18n.num(lang, total)
            )))
        for habit in proof.habits:
            facts.append((T(lang, f"habit_{habit.key}"), _habit_value(habit, lang)))
        (a_from, a_to), (b_from, b_to) = proof.spans
        active = T(
            lang, "active_value", a=a.name, b=b.name,
            a_from=i18n.fmt_date(lang, a_from, "month"), a_to=i18n.fmt_date(lang, a_to, "month"),
            b_from=i18n.fmt_date(lang, b_from, "month"), b_to=i18n.fmt_date(lang, b_to, "month"),
        )
        if a_to < b_from or b_to < a_from:
            active = f"{active} · {T(lang, 'never_overlap')}"
        facts.append((T(lang, "active"), active))
        facts.append((T(lang, "peak_hours"), T(
            lang, "hours_value", a=a.name, b=b.name,
            a_hours=_peak_hours(proof.hours[0]), b_hours=_peak_hours(proof.hours[1]),
        )))
        if proof.channels:
            facts.append((T(lang, "shared_channels"), ", ".join(
                f"{poster.channel_name(guild, channel)}"
                f" ({i18n.pct(lang, share_a)} / {i18n.pct(lang, share_b)})"
                for channel, share_a, share_b in proof.channels
            )))
        blocks: list = [poster.Facts(T(lang, "why"), facts)]
        if proof.words:
            blocks.append(poster.Words(T(lang, "shared_words"), proof.words))
        if proof.examples:
            quotes = []
            for text_a, text_b, similarity in proof.examples:
                quotes.append(poster.Quote(poster.plain(text_a, guild, lang), who=a))
                quotes.append(poster.Quote(
                    poster.plain(text_b, guild, lang), who=b,
                    value=T(lang, "similar", pct=i18n.pct(lang, max(similarity, 0.0))),
                ))
            blocks.append(poster.Quotes(T(lang, "similar_messages"), quotes, size=20))
        return blocks


def _habit_value(habit: SharedHabit, lang: str) -> str:
    if habit.key == "length":
        def show(v):
            return T(lang, "chars_value", n=i18n.num(lang, v))
    elif habit.key == "commas":
        def show(v):
            return T(lang, "per_100", n=i18n.num(lang, v * 100, 1))
    else:
        def show(v):
            return i18n.pct(lang, v)
    return T(
        lang, "habit_value",
        a=show(habit.value_a), b=show(habit.value_b), server=show(habit.server),
    )


def _peak_hours(shares, width: int = 3) -> str:
    """The busiest ``width``-hour window, wrapping past midnight."""
    totals = [sum(shares[(h + k) % 24] for k in range(width)) for h in range(24)]
    start = max(range(24), key=lambda h: totals[h])
    return f"{start:02d}:00–{(start + width) % 24:02d}:00"
