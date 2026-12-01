"""/guess: a real message is shown, players pick its author from four
buttons within the round time; scores persist in guess_scores."""

from __future__ import annotations

import asyncio
import random
from typing import TYPE_CHECKING

import discord
import numpy as np

from . import embeds, i18n
from .i18n import Strings
from .markov.generator import cache_loading_notice
from .util import ephemeral_notice, is_blocked, safe_defer, snippet, try_message

if TYPE_CHECKING:
    from .bot import MarkovBot

ROUND_SECONDS = 30
MIN_AUTHOR_MESSAGES = 100
MIN_LENGTH = 40
MAX_SHOWN = 400
CHOICES = 4
PICK_ATTEMPTS = 25

T = Strings({
    "unknown_user": ("User {id}", "Kullanıcı {id}"),
    "round_over": ("This round is over.", "Bu tur bitti."),
    "already_guessed": ("You already locked in a guess.", "Tahminini zaten yaptın."),
    "locked_in": ("Locked in: **{name}**", "Tahminin: **{name}**"),
    "cannot_run_here": ("Cannot run command here.", "Bu komut burada kullanılamaz."),
    "already_running": ("A round is already running here.", "Burada zaten bir tur sürüyor."),
    "not_enough_players": (
        "Need at least {choices} people with {messages}+ imported messages to play.",
        "Oynamak için en az {messages} içe aktarılmış mesajı olan {choices} kişi gerekiyor.",
    ),
    "question_title": ("Who said it?", "Bunu kim söyledi?"),
    "question_footer": (
        "{seconds} seconds · one guess each",
        "{seconds} saniye · herkesin tek tahmin hakkı var",
    ),
    "answer_title": ("It was {name}", "Cevap: {name}"),
    "jump": ("Jump", "Mesaja git"),
    "first": ("**First:** {mention}", "**İlk bilen:** {mention}"),
    "also_right": (" · also right: {mentions}", " · doğru bilen diğerleri: {mentions}"),
    "nobody_right": ("Nobody got it.", "Kimse bilemedi."),
    "nobody_guessed": ("Nobody guessed.", "Kimse tahmin etmedi."),
    "no_games": ("Nobody has played /guess here yet.", "Burada henüz kimse /guess oynamadı."),
    "leaderboard_title": ("/guess leaderboard", "/guess sıralaması"),
    "leaderboard_row": (
        "**{rank}.** {mention} — {correct} right of {played} ({share})",
        "**{rank}.** {mention} — {played} tahminde {correct} doğru ({share})",
    ),
})


async def display_name(
    bot: "MarkovBot", guild: discord.Guild, user_id: int, lang: str = i18n.DEFAULT
) -> str:
    member = guild.get_member(user_id)
    if member is None:
        try:
            member = await guild.fetch_member(user_id)
        except discord.HTTPException:
            member = None
    if member is not None:
        return member.display_name
    user = bot.get_user(user_id)
    if user is None:
        try:
            user = await bot.fetch_user(user_id)
        except discord.HTTPException:
            return T(lang, "unknown_user", id=user_id)
    return user.display_name


class GuessView(discord.ui.View):
    def __init__(
        self, options: list[tuple[int, str]], answer: int, lang: str = i18n.DEFAULT
    ) -> None:
        super().__init__(timeout=None)
        self.answer = answer
        self.lang = lang
        self.guesses: dict[int, int] = {}  # player -> chosen user id
        self.order: list[int] = []  # players in guessing order
        self.closed = False
        for user_id, name in options:
            button = discord.ui.Button(
                label=name[:80], style=discord.ButtonStyle.secondary
            )
            button.callback = self._make_callback(user_id, name)
            self.add_item(button)
        self.option_ids = [user_id for user_id, _ in options]

    def _make_callback(self, user_id: int, name: str):
        async def callback(interaction: discord.Interaction) -> None:
            player = interaction.user.id
            if self.closed:
                await interaction.response.send_message(
                    T(self.lang, "round_over"), ephemeral=True
                )
                return
            if player in self.guesses:
                await interaction.response.send_message(
                    T(self.lang, "already_guessed"), ephemeral=True
                )
                return
            self.guesses[player] = user_id
            self.order.append(player)
            await interaction.response.send_message(
                T(self.lang, "locked_in", name=discord.utils.escape_markdown(name)),
                ephemeral=True,
            )

        return callback

    def reveal(self) -> None:
        self.closed = True
        for button, user_id in zip(self.children, self.option_ids):
            button.disabled = True
            if user_id == self.answer:
                button.style = discord.ButtonStyle.success


class GuessCog(discord.Cog):
    def __init__(self, bot: "MarkovBot") -> None:
        self.bot = bot
        self._running: set[int] = set()

    def _pick(self, guild_id: int):
        """A random message (mirror idx) and three decoy authors, chosen
        among the closest writing styles when profiles exist."""
        snap = self.bot.mirror.snapshot()
        ignored = {int(u) for u in self.bot.config.semantic_ignored_user_ids}
        mask = (snap.guild_id == guild_id) & snap.usable & ~snap.deleted & ~snap.duplicate
        rows = np.flatnonzero(mask)
        if len(rows) == 0:
            return None
        users, counts = np.unique(snap.user_id[rows], return_counts=True)
        active = {
            int(u) for u, c in zip(users, counts)
            if c >= MIN_AUTHOR_MESSAGES and int(u) not in ignored
        }
        if len(active) < CHOICES:
            return None
        rng = np.random.default_rng()
        eligible = rows[np.isin(snap.user_id[rows], list(active))]
        for _ in range(PICK_ATTEMPTS):
            idx = int(rng.choice(eligible))
            content = self.bot.mirror.contents([idx])[0]
            if len(content) >= MIN_LENGTH and "<@" not in content:
                return idx, content, int(snap.user_id[idx]), sorted(active)
        return None

    async def _decoys(self, guild_id: int, author: int, active: list[int]) -> list[int]:
        others = [u for u in active if u != author]
        if self.bot.semantic.ready:
            try:
                own = await self.bot.semantic.user_centroid(guild_id, author)
                if own is not None:
                    matches = await self.bot.semantic.top_style_matches(
                        guild_id, own, limit=8, exclude_user_id=author
                    )
                    near = [u for u, _, _ in matches if u in set(others)]
                    if len(near) >= CHOICES - 1:
                        picked = random.sample(near[:6], CHOICES - 2)
                        rest = [u for u in others if u not in picked]
                        return picked + random.sample(rest, 1)
            except Exception as exc:
                print(f"/guess: style decoys unavailable: {exc!r}")
        return random.sample(others, CHOICES - 1)

    @discord.slash_command(name="guess", description="Guess who wrote a real message")
    async def guess(self, ctx: discord.ApplicationContext) -> None:
        if not await safe_defer(ctx):
            return
        if is_blocked(self.bot, ctx):
            await try_message(ctx.delete(), "delete deferred reply")
            return
        lang = i18n.of(self.bot, ctx)
        guild = ctx.guild
        if guild is None:
            await ephemeral_notice(ctx, T(lang, "cannot_run_here"))
            return
        if not self.bot.mirror.messages_ready.is_set():
            await ephemeral_notice(ctx, cache_loading_notice(lang, self.bot.mirror))
            return
        if guild.id in self._running:
            await ephemeral_notice(ctx, T(lang, "already_running"))
            return

        picked = await asyncio.to_thread(self._pick, guild.id)
        if picked is None:
            await ephemeral_notice(
                ctx,
                T(
                    lang,
                    "not_enough_players",
                    choices=CHOICES,
                    messages=i18n.num(lang, MIN_AUTHOR_MESSAGES),
                ),
            )
            return
        idx, content, author, active = picked
        decoys = await self._decoys(guild.id, author, active)
        options = [author, *decoys]
        random.shuffle(options)
        names = await asyncio.gather(
            *(display_name(self.bot, guild, u, lang) for u in options)
        )
        view = GuessView(list(zip(options, names)), author, lang)

        question = embeds.info(T(lang, "question_title"), lang=lang)
        question.description = f"> {snippet(content, MAX_SHOWN)}"
        question.set_footer(text=T(lang, "question_footer", seconds=ROUND_SECONDS))

        self._running.add(guild.id)
        try:
            message = await ctx.followup.send(embed=question, view=view, wait=True)
            await asyncio.sleep(ROUND_SECONDS)
            view.reveal()
            view.stop()
            snap = self.bot.mirror.snapshot()
            winners = [p for p in view.order if view.guesses[p] == author]
            url = (
                f"https://discord.com/channels/{guild.id}"
                f"/{int(snap.channel_id[idx])}/{int(snap.message_id[idx])}"
            )
            unix = int(snap.time[idx] // 1_000_000)
            answer = embeds.success(
                T(lang, "answer_title", name=names[options.index(author)]), lang=lang
            )
            answer.description = (
                question.description
                + f"\n\n<@{author}> · <t:{unix}:D> · [{T(lang, 'jump')}]({url})\n"
            )
            if winners:
                answer.description += T(lang, "first", mention=f"<@{winners[0]}>") + (
                    T(
                        lang,
                        "also_right",
                        mentions=", ".join(f"<@{p}>" for p in winners[1:]),
                    )
                    if len(winners) > 1
                    else ""
                )
            else:
                answer.description += T(
                    lang, "nobody_right" if view.guesses else "nobody_guessed"
                )
            await try_message(message.edit(embed=answer, view=view), "reveal guess round")
            try:
                await self.bot.db.record_guesses(
                    guild.id,
                    [(p, view.guesses[p] == author) for p in view.order],
                )
            except Exception as exc:
                print(f"/guess: could not record scores: {exc!r}")
            print(
                f"{ctx.author.name} ran /guess in {guild.name}:"
                f" {len(view.guesses)} guesses, {len(winners)} right"
            )
        finally:
            self._running.discard(guild.id)

    @discord.slash_command(name="guess-leaderboard", description="Top /guess players")
    async def leaderboard(self, ctx: discord.ApplicationContext) -> None:
        if not await safe_defer(ctx):
            return
        lang = i18n.of(self.bot, ctx)
        if ctx.guild is None:
            await ephemeral_notice(ctx, T(lang, "cannot_run_here"))
            return
        rows = await self.bot.db.guess_leaderboard(ctx.guild.id)
        if not rows:
            await ephemeral_notice(ctx, T(lang, "no_games"))
            return
        board = embeds.info(T(lang, "leaderboard_title"), lang=lang)
        board.description = "\n".join(
            T(
                lang,
                "leaderboard_row",
                rank=rank,
                mention=f"<@{user}>",
                correct=i18n.num(lang, correct),
                played=i18n.num(lang, played),
                share=i18n.pct(lang, correct / played),
            )
            for rank, (user, correct, played) in enumerate(rows, start=1)
        )
        await try_message(ctx.edit(embed=board), "send guess leaderboard")
