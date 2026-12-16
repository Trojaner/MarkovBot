"""The analysis behind /stats: a behavioural, lexical and semantic profile
of one member, computed from the local mirror with vectorized passes over
the whole guild (so every trait is ranked against the other members).

Techniques, roughly in order of appearance:

* circular statistics over the hour of day (mean direction and resultant
  length) for the chronotype, and a weekday x hour activity matrix;
* inter-event analysis of the message stream: sessions, the burstiness
  coefficient of Goh & Barabasi, double-texting runs;
* a reply graph from channel order (who speaks right after whom) with
  lift against the volume each partner would draw at random;
* change-point detection (optimal partitioning with a BIC-style penalty
  on log monthly volume) to split the history into eras;
* log-odds ratios with an informative Dirichlet prior (Monroe et al.) for
  signature words and phrases against the server, and for words picked
  up recently against the member's own past;
* rarefaction (expected distinct words in a fixed-size sample) for
  vocabulary richness that does not grow with message count;
* k-means topics over sentence embeddings with per-topic momentum, a
  style twin from server-centered embedding centroids, and the most
  characteristic message by centered cosine similarity.

Guild-wide pieces that do not depend on the member (per-row style markers,
per-user aggregates, embedding centroids) are cached for a few minutes."""

from __future__ import annotations

import math
import re
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import TYPE_CHECKING

import numpy as np

from ..mirror import STATE_EMBEDDED, Snapshot
from .data import EPOCH, MICROS_PER_DAY, MICROS_PER_HOUR, local_micros
from .emojis import EmojiCounts, EmojiUse, in_messages

if TYPE_CHECKING:
    from ..mirror import Mirror

MICROS_PER_SECOND = 1_000_000
MIN_POPULATION_MESSAGES = 300  # members ranked against each other
REPLY_WINDOW_S = 300  # "spoke right after" counts as a reply
LATENCY_WINDOW_S = 1800
STARTER_GAP_S = 3600  # channel silence before an opener / after a closer
SESSION_GAP_S = 1800
RAREFACTION_TOKENS = 2000
GUILD_CACHE_TTL_S = 600.0
CENTROID_SAMPLE = 200_000
CENTROID_MIN_ROWS = 150
TOPIC_SAMPLE = 5000
MIN_TOPIC_ROWS = 300
RECENT_DAYS = 90

# Per-row style marker bits.
QUESTION = 1 << 0
EXCLAIM = 1 << 1
CAPS = 1 << 2
LAUGH = 1 << 3
EMOJI = 1 << 4
LINK = 1 << 5
MENTION = 1 << 6
MEDIA = 1 << 7  # no text: attachment, sticker or embed only
SPICE = 1 << 8

_LAUGH = re.compile(
    r"(?:\b(?:a?(?:ha){2,}h?|(?:he){2,}|(?:hi){2,}|lo+l|lmf?ao+|rofl|x+d+|kekw?"
    r"|(?:js){2,}j?|(?:sj){2,}s?|(?:ks){2,}k?|(?:sk){2,}s?|asd\w*|sdf\w*|(?:ah){3,})\b"
    r"|:d+\b|:\){2,}|=\)|\U0001F602|\U0001F923|\U0001F480)",
    re.IGNORECASE,
)
_EMOJI = re.compile(
    r"[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B50\u2764]|<a?:\w+:\d+>"
    r"|(?<![\w:/])[:;=]['\-]?[)(DPp\]\[/|]+(?!\w)"
)
_SMASH = re.compile(r"[^\W\d_]{7,}")
_LETTERS = re.compile(r"[^\W\d_]")
_VOWELS = set("aeiouyıöüäâîûAEIOUYIİÖÜÄÂÎÛ")
_SPICE = re.compile(
    r"\b(?:amk\w*|aq|amq|amına|siktir\w*|sik\w*|orospu\w*|piç\w*|yarra\w*|göt\w*"
    r"|fuck\w*|shit\w*|bitch\w*|damn|wtf|scheiß\w*|scheiss\w*|verdammt)\b",
    re.IGNORECASE,
)
_TURKISH_LETTERS = set("ğışİĞŞı")
_GERMAN_LETTERS = set("äßÄ")


def _markers(contents: list[str]) -> np.ndarray:
    """Style marker bits per message. The regexes run once over the
    joined text (matches mapped back by offset), which is far faster than
    a search per message."""
    n = len(contents)
    bits = np.zeros(n, dtype=np.uint16)
    if n == 0:
        return bits
    joined = "\n\x00".join(contents)  # matches cannot span messages
    lengths = np.fromiter((len(c) + 2 for c in contents), dtype=np.int64, count=n)
    starts = np.concatenate(([0], np.cumsum(lengths)[:-1]))

    def owner(pattern: re.Pattern, *, check=None) -> np.ndarray:
        positions = [m.start() for m in pattern.finditer(joined) if check is None or check(m.group())]
        return np.searchsorted(starts, np.asarray(positions, dtype=np.int64), side="right") - 1

    for pattern, bit in ((_LAUGH, LAUGH), (_EMOJI, EMOJI), (_SPICE, SPICE)):
        bits[owner(pattern)] |= bit
    smash = lambda word: sum(ch in _VOWELS for ch in word) / len(word) < 0.2  # noqa: E731
    bits[owner(_SMASH, check=smash)] |= LAUGH
    for i, text in enumerate(contents):
        if not text.strip():
            bits[i] |= MEDIA
            continue
        if "?" in text:
            bits[i] |= QUESTION
        if "!" in text:
            bits[i] |= EXCLAIM
        if "http://" in text or "https://" in text:
            bits[i] |= LINK
        if "<@" in text:
            bits[i] |= MENTION
        if text == text.upper() and text != text.lower() and len(_LETTERS.findall(text)) >= 5:
            bits[i] |= CAPS
    return bits


# ---------------------------------------------------------------- results


@dataclass
class Trait:
    """One habit. ``value`` is the member's own figure (a share of
    messages, words, seconds...; its meaning depends on ``key``) and the
    text for it is written at render time, in the server's language."""

    key: str
    value: float | None
    percentile: float | None  # vs members with enough messages


@dataclass
class Partner:
    user_id: int
    count: int
    lift: float


@dataclass
class Era:
    start: datetime
    end: datetime  # exclusive, month start
    per_month: float


@dataclass
class TopicShare:
    label: str
    share: float
    change: float  # recent vs before, relative
    example: str


@dataclass
class Profile:
    user_id: int
    guild_id: int
    tz: str
    count: int
    rank: int
    members: int
    server_share: float
    first: datetime
    last: datetime
    active_days: int
    span_days: int
    streak: int
    words_per_message: float
    heat: np.ndarray  # 7 x 24, Monday first
    hours: np.ndarray  # 24
    circular_hour: float
    rhythm_strength: float  # mean resultant length, 0..1
    chronotype: str
    weekend_lift: float
    months: list[datetime]
    monthly: np.ndarray
    eras: list[Era]
    momentum: float | None  # last 90 days vs the 90 before
    sessions: int
    session_median_msgs: float
    session_median_minutes: float
    longest_session: tuple[datetime, int, float] | None  # start, msgs, minutes
    burstiness: float
    run_length: float
    starter_rate: float
    closer_rate: float
    reply_latency_s: float | None
    partners: list[Partner]
    channels: list[tuple[int, int]]
    channel_focus: float  # 1 - normalized entropy
    traits: list[Trait]
    archetype: tuple[str, str]  # (chronotype key, archetype key)
    archetype_detail: list[tuple[str, int]]  # (trait key, top N percent)
    words: list[tuple[str, float, int]]  # word, z, count
    phrases: list[tuple[str, float, int]]
    lately: list[tuple[str, int]]
    catchphrases: list[tuple[str, int]]
    languages: list[tuple[str, float]]
    richness: float | None
    topics: list[TopicShare] = field(default_factory=list)
    twin: tuple[int, float] | None = None
    distinctiveness: float | None = None
    semantic_range: float | None = None
    quote: str | None = None
    quote_time: datetime | None = None
    written_emojis: EmojiCounts = field(default_factory=EmojiCounts)
    emojis: list[EmojiUse] = field(default_factory=list)  # most used, reactions included
    embedded: int = 0
    elapsed: float = 0.0


# ------------------------------------------------------------ guild cache


@dataclass
class _GuildCache:
    built: float
    size: int
    rows: np.ndarray  # guild rows (not deleted)
    marks: np.ndarray  # uint16 per guild row
    tokens: np.ndarray  # token count per guild row
    centroid_users: np.ndarray | None = None
    centroids: np.ndarray | None = None  # centered, unit length
    centroid_norms: np.ndarray | None = None
    guild_mean: np.ndarray | None = None
    spreads: np.ndarray | None = None
    richness_users: np.ndarray | None = None
    richness: np.ndarray | None = None
    # Token stream of the usable, non-duplicate guild rows.
    text_rows: np.ndarray | None = None  # guild rows with text
    text_users: np.ndarray | None = None  # author per text row
    tok: np.ndarray | None = None  # canonical token ids, concatenated
    tok_msg: np.ndarray | None = None  # text-row index per token
    vocab: int = 1
    bg_words: tuple[np.ndarray, np.ndarray] | None = None  # per-document
    bg_grams: dict[int, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)


class ProfileEngine:
    """Builds profiles; holds the per-row marker cache (rows are
    append-only in the mirror) and the per-guild aggregates."""

    def __init__(self, mirror: "Mirror", stopwords: frozenset[str], languages: tuple[str, ...]) -> None:
        self.mirror = mirror
        self.stopwords = stopwords
        self.languages = languages
        self._lock = threading.Lock()
        self._marks = np.zeros(0, dtype=np.uint16)
        self._marked = np.zeros(0, dtype=bool)
        self._guilds: dict[tuple[int, int | None], _GuildCache] = {}
        self._language_words = _language_words(languages)

    # --------------------------------------------------------- caches

    def _row_marks(self, rows: np.ndarray) -> np.ndarray:
        size = self.mirror.size
        if len(self._marks) < size:
            grow = max(size, len(self._marks) * 3 // 2)
            marks = np.zeros(grow, dtype=np.uint16)
            marks[: len(self._marks)] = self._marks
            marked = np.zeros(grow, dtype=bool)
            marked[: len(self._marked)] = self._marked
            self._marks, self._marked = marks, marked
        missing = rows[~self._marked[rows]]
        if len(missing):
            contents = self.mirror.contents(missing)
            self._marks[missing] = _markers(contents)
            self._marked[missing] = True
        return self._marks[rows]

    def _guild(
        self, snap: Snapshot, guild_id: int, semantic: bool, bot_id: int | None = None
    ) -> _GuildCache:
        """``bot_id`` compares a bot with the server's people. Only the
        last bot asked about is kept."""
        key = (guild_id, bot_id)
        cache = self._guilds.get(key)
        now = time.monotonic()
        if cache is None or now - cache.built > GUILD_CACHE_TTL_S or cache.size > snap.size:
            rows = np.flatnonzero((snap.guild_id == guild_id) & snap.visible(bot_id))
            marks = self._row_marks(rows)
            tokens = np.asarray(self.mirror.corpus.row_lengths(rows.astype(np.uint32).tolist()), dtype=np.int32)
            cache = _GuildCache(time.monotonic(), snap.size, rows, marks, tokens)
            self._richness(snap, cache)
            if bot_id is not None:
                self._guilds = {k: c for k, c in self._guilds.items() if k[1] is None}
            self._guilds[key] = cache
        if semantic and cache.centroids is None:
            self._centroids(snap, cache)
        return cache

    def _richness(self, snap: Snapshot, cache: _GuildCache) -> None:
        """Rarefied vocabulary per user: expected distinct words in a random
        sample of RAREFACTION_TOKENS of their tokens (hypergeometric)."""
        from scipy.special import gammaln

        rows = cache.rows[snap.usable[cache.rows] & ~snap.duplicate[cache.rows]]
        users = snap.user_id[rows]
        token_lists = self.mirror.corpus.row_canonical_ids(rows.astype(np.uint32).tolist())
        lengths = np.fromiter(map(len, token_lists), dtype=np.int64, count=len(token_lists))
        flat = np.fromiter(
            (t for ids in token_lists for t in ids), dtype=np.int64, count=int(lengths.sum())
        )
        del token_lists
        vocab = int(flat.max(initial=0)) + 1
        cache.text_rows, cache.text_users = rows, users
        cache.tok, cache.tok_msg, cache.vocab = flat, np.repeat(np.arange(len(rows)), lengths), vocab
        cache.bg_words = _doc_counts(flat, cache.tok_msg, vocab)
        for n in (2, 3):
            cache.bg_grams[n] = _gram_counts(flat, cache.tok_msg, vocab, n)
        owner = np.repeat(users, lengths)
        user_ids, owner_index = np.unique(owner, return_inverse=True)
        totals = np.bincount(owner_index, minlength=len(user_ids))
        keys = owner_index.astype(np.int64) * vocab + flat
        pair_keys, freqs = np.unique(keys, return_counts=True)
        pair_user = (pair_keys // vocab).astype(np.int64)
        n = RAREFACTION_TOKENS
        big = totals[pair_user]
        rest = big - freqs
        # P(word absent from the sample) = C(N - f, n) / C(N, n)
        with np.errstate(invalid="ignore"):
            log_absent = (
                gammaln(rest + 1) - gammaln(rest - n + 1) - gammaln(big + 1) + gammaln(big - n + 1)
            )
        absent = np.where(rest >= n, np.exp(log_absent), 0.0)
        expected = np.bincount(pair_user, weights=1.0 - absent, minlength=len(user_ids))
        ok = totals >= n
        cache.richness_users = user_ids[ok]
        cache.richness = expected[ok]

    def _centroids(self, snap: Snapshot, cache: _GuildCache) -> None:
        rows = cache.rows[(snap.state[cache.rows] == STATE_EMBEDDED) & ~snap.duplicate[cache.rows]]
        if len(rows) < CENTROID_MIN_ROWS:
            return
        if len(rows) > CENTROID_SAMPLE:
            rows = np.sort(np.random.default_rng(0).choice(rows, CENTROID_SAMPLE, replace=False))
        vectors = np.asarray(snap.embeddings[rows], dtype=np.float32)
        vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
        users, index = np.unique(snap.user_id[rows], return_inverse=True)
        counts = np.bincount(index, minlength=len(users))
        order = np.argsort(index, kind="stable")
        starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
        sums = np.add.reduceat(vectors[order], starts, axis=0)
        means = sums / counts[:, None]
        spreads = 1.0 - np.linalg.norm(means, axis=1)  # semantic range
        guild_mean = vectors.mean(axis=0)
        centered = means - guild_mean
        norms = np.linalg.norm(centered, axis=1)
        keep = counts >= CENTROID_MIN_ROWS
        cache.centroid_users = users[keep]
        cache.centroid_norms = norms[keep]
        cache.centroids = centered[keep] / np.maximum(norms[keep, None], 1e-12)
        cache.guild_mean = guild_mean
        cache.spreads = spreads[keep]

    def warm(self, guild_id: int, semantic: bool) -> None:
        with self._lock:
            self._guild(self.mirror.snapshot(), guild_id, semantic)

    # --------------------------------------------------------- profile

    def build(
        self,
        guild_id: int,
        user_id: int,
        tz: str,
        *,
        semantic: bool,
        ignored: frozenset[int] = frozenset(),
    ) -> Profile | None:
        started = time.perf_counter()
        with self._lock:
            snap = self.mirror.snapshot()
            cache = self._guild(snap, guild_id, semantic, user_id if snap.is_bot(user_id) else None)
        rows_g = cache.rows
        authors = snap.user_id[rows_g]
        mine = authors == user_id
        rows = rows_g[mine]
        if len(rows) == 0:
            return None

        times = snap.time[rows]
        local = local_micros(times, tz)
        days = local // MICROS_PER_DAY
        hour_float = (local % MICROS_PER_DAY) / MICROS_PER_HOUR
        hours = np.bincount(hour_float.astype(np.int64), minlength=24)
        weekday = ((days + 3) % 7).astype(np.int64)
        heat = np.bincount(weekday * 24 + hour_float.astype(np.int64), minlength=168).reshape(7, 24)

        # Population: members with enough messages, bots excluded.
        user_ids, user_index = np.unique(authors, return_inverse=True)
        per_user = np.bincount(user_index, minlength=len(user_ids))
        me = int(np.searchsorted(user_ids, user_id))
        population = (per_user >= MIN_POPULATION_MESSAGES) & ~np.isin(user_ids, list(ignored))
        rank = int((per_user > per_user[me]).sum()) + 1

        # Circular statistics over the time of day.
        angles = hour_float * (2 * math.pi / 24)
        c, s = float(np.cos(angles).mean()), float(np.sin(angles).mean())
        strength = math.hypot(c, s)
        mean_hour = (math.degrees(math.atan2(s, c)) % 360) / 15
        chronotype = _chronotype(mean_hour, strength)
        weekend_share = float((weekday >= 5).mean())
        weekend_lift = weekend_share / (2 / 7)

        unique_days = np.unique(days)
        streak = _longest_run(unique_days)
        first_local, last_local = int(local.min()), int(local.max())
        first = EPOCH + timedelta(microseconds=first_local)
        last = EPOCH + timedelta(microseconds=last_local)
        span_days = int(unique_days[-1] - unique_days[0]) + 1

        months, monthly = _monthly(local)
        eras = _eras(months, monthly)
        now_local = int(local_micros(np.array([snap.time.max()]), tz)[0])
        recent = (local > now_local - RECENT_DAYS * MICROS_PER_DAY).sum()
        before = ((local <= now_local - RECENT_DAYS * MICROS_PER_DAY) & (local > now_local - 2 * RECENT_DAYS * MICROS_PER_DAY)).sum()
        momentum = (recent - before) / before if before >= 20 else None

        # Sessions and burstiness over the member's own stream.
        ordered = np.sort(times)
        gaps = np.diff(ordered) / MICROS_PER_SECOND
        breaks = np.flatnonzero(gaps > SESSION_GAP_S)
        bounds = np.concatenate(([0], breaks + 1, [len(ordered)]))
        session_sizes = np.diff(bounds)
        session_minutes = (ordered[bounds[1:] - 1] - ordered[bounds[:-1]]) / (60 * MICROS_PER_SECOND)
        longest = None
        if len(session_sizes):
            best = int(np.argmax(session_minutes))
            start_local = int(local_micros(np.array([ordered[bounds[best]]]), tz)[0])
            longest = (EPOCH + timedelta(microseconds=start_local), int(session_sizes[best]), float(session_minutes[best]))
        if len(gaps) >= 10:
            mu, sigma = float(gaps.mean()), float(gaps.std())
            burstiness = (sigma - mu) / (sigma + mu) if sigma + mu else 0.0
        else:
            burstiness = 0.0

        # Channel order: who spoke before / after each message.
        conv = _conversation(snap, rows_g, authors, user_ids, user_index, per_user, me, population, ignored)

        channels, channel_counts = np.unique(snap.channel_id[rows], return_counts=True)
        order = np.argsort(-channel_counts)
        p = channel_counts / channel_counts.sum()
        entropy = float(-(p * np.log(p)).sum())
        focus = 1.0 - entropy / math.log(len(p)) if len(p) > 1 else 1.0

        # Style markers, per member, ranked within the population.
        marks = cache.marks
        tokens = cache.tokens
        texty = (marks & MEDIA) == 0
        traits: list[Trait] = []

        def rate(bit: int, *, among_text: bool = True) -> np.ndarray:
            base = texty if among_text else np.ones(len(marks), dtype=bool)
            hits = np.bincount(user_index, weights=((marks & bit) != 0) & base, minlength=len(user_ids))
            totals = np.bincount(user_index, weights=base, minlength=len(user_ids))
            return hits / np.maximum(totals, 1)

        words_per = np.bincount(user_index, weights=np.where(texty, tokens, 0), minlength=len(user_ids)) / np.maximum(
            np.bincount(user_index, weights=texty, minlength=len(user_ids)), 1
        )
        night = np.bincount(
            user_index,
            weights=((local_micros(snap.time[rows_g], tz) % MICROS_PER_DAY) // MICROS_PER_HOUR) < 5,
            minlength=len(user_ids),
        ) / np.maximum(per_user, 1)

        def add(key: str, values: np.ndarray, own: float | None = None, *, higher: bool = True) -> None:
            value = float(values[me]) if own is None else own
            traits.append(Trait(key, value if np.isfinite(value) else None, _percentile(values, me, population, higher)))

        add("length", words_per)
        if cache.richness_users is not None and len(cache.richness_users):
            pos = np.searchsorted(cache.richness_users, user_id)
            has = pos < len(cache.richness_users) and cache.richness_users[pos] == user_id
            richness = float(cache.richness[pos]) if has else None
            pop_rich = np.isin(cache.richness_users, user_ids[population])
            pct = None
            if has and pop_rich.sum() >= 3:
                values = cache.richness[pop_rich]
                pct = _rank_pct(values, richness)
            traits.append(Trait("richness", richness, pct))
        else:
            richness = None
        for key, bit in (
            ("questions", QUESTION),
            ("exclaim", EXCLAIM),
            ("caps", CAPS),
            ("laugh", LAUGH),
            ("emoji", EMOJI),
            ("links", LINK),
            ("mentions", MENTION),
            ("spice", SPICE),
        ):
            add(key, rate(bit))
        add("media", rate(MEDIA, among_text=False))
        add("night", night)
        add("starter", conv["starter"])
        add("closer", conv["closer"])
        latency = conv["latency"]
        add("speed", -latency, float(latency[me]))
        archetype, archetype_detail = _archetype(chronotype, traits)

        # Language: signature words, phrases, catchphrases, recent words.
        own_msgs = np.flatnonzero(cache.text_users == user_id)
        own_tok = cache.text_users[cache.tok_msg] == user_id
        tok, tok_msg = cache.tok[own_tok], cache.tok_msg[own_tok]
        words = self._signature_words(tok, tok_msg, len(own_msgs), cache)
        phrases = self._signature_phrases(tok, tok_msg, len(own_msgs), cache)
        own_local = local_micros(snap.time[cache.text_rows[own_msgs]], tz)
        cut = now_local - RECENT_DAYS * MICROS_PER_DAY
        recent_msgs = own_msgs[own_local > cut]
        lately = []
        if len(recent_msgs) >= 150 and len(own_msgs) - len(recent_msgs) >= 500:
            is_recent = np.isin(tok_msg, recent_msgs)
            lately = [
                (w, n)
                for w, _, n in self._log_odds_words(
                    _doc_counts(tok[is_recent], tok_msg[is_recent], cache.vocab),
                    len(recent_msgs),
                    _doc_counts(tok[~is_recent], tok_msg[~is_recent], cache.vocab),
                    len(own_msgs) - len(recent_msgs),
                    limit=6,
                    min_count=4,
                    exclude_group=False,
                )
            ]
        languages = self._languages(tok, tok_msg)
        contents = self.mirror.contents(rows)
        catchphrases = _catchphrases(contents)

        profile = Profile(
            user_id=user_id,
            guild_id=guild_id,
            tz=tz,
            count=len(rows),
            rank=rank,
            members=len(user_ids),
            server_share=len(rows) / len(rows_g),
            first=first,
            last=last,
            active_days=len(unique_days),
            span_days=span_days,
            streak=streak,
            words_per_message=float(words_per[me]),
            heat=heat,
            hours=hours,
            circular_hour=mean_hour,
            rhythm_strength=strength,
            chronotype=chronotype,
            weekend_lift=weekend_lift,
            months=months,
            monthly=monthly,
            eras=eras,
            momentum=momentum,
            sessions=len(session_sizes),
            session_median_msgs=float(np.median(session_sizes)),
            session_median_minutes=float(np.median(session_minutes)),
            longest_session=longest,
            burstiness=burstiness,
            run_length=conv["run"],
            starter_rate=float(conv["starter"][me]),
            closer_rate=float(conv["closer"][me]),
            reply_latency_s=float(latency[me]) if np.isfinite(latency[me]) else None,
            partners=conv["partners"],
            channels=[(int(channels[i]), int(channel_counts[i])) for i in order[:5]],
            channel_focus=focus,
            traits=traits,
            archetype=archetype,
            archetype_detail=archetype_detail,
            words=words,
            phrases=phrases,
            lately=lately,
            catchphrases=catchphrases,
            languages=languages,
            richness=richness,
            written_emojis=in_messages(contents),
        )
        if semantic:
            self._semantic(snap, cache, profile, rows, tz, ignored)
        profile.elapsed = time.perf_counter() - started
        return profile

    # ------------------------------------------------------ language

    def _log_odds_words(self, group, n_group, background, n_bg, *, limit, min_count, exclude_group):
        ids, counts = group
        if len(ids) == 0:
            return []
        z = _log_odds(ids, counts, n_group, background[0], background[1], n_bg, exclude_group)
        eligible = np.flatnonzero(counts >= min_count)
        ranked = eligible[np.argsort(-z[eligible])][: limit * 6]
        words = self.mirror.corpus.words(ids[ranked].astype(np.uint32).tolist())
        result = []
        for word, index in zip(words, ranked):
            if z[index] <= 2.5 or not _is_wordish(word) or word in self.stopwords:
                continue
            result.append((word, float(z[index]), int(counts[index])))
            if len(result) == limit:
                break
        return result

    def _signature_words(self, tok, tok_msg, n_msgs, cache):
        return self._log_odds_words(
            _doc_counts(tok, tok_msg, cache.vocab), n_msgs, cache.bg_words, len(cache.text_rows),
            limit=14, min_count=6, exclude_group=True,
        )

    def _signature_phrases(self, tok, tok_msg, n_msgs, cache):
        """Bigrams and trigrams the member uses far more than the server,
        counted once per message."""
        vocab = cache.vocab
        found: list[tuple[str, float, int, tuple[int, ...]]] = []
        for n, min_count in ((3, 5), (2, 6)):
            if n not in cache.bg_grams:
                continue
            ids, counts = _gram_counts(tok, tok_msg, vocab, n)
            if len(ids) == 0:
                continue
            bg, bg_counts = cache.bg_grams[n]
            z = _log_odds(ids, counts, n_msgs, bg, bg_counts, len(cache.text_rows), True)
            eligible = np.flatnonzero(counts >= min_count)
            for index in eligible[np.argsort(-z[eligible])][:40]:
                if z[index] <= 3:
                    break
                key = int(ids[index])
                parts = []
                for _ in range(n):
                    parts.append(key % vocab)
                    key //= vocab
                parts.reverse()
                tokens = self.mirror.corpus.words([int(p) for p in parts])
                if not all(_is_wordish(t) for t in tokens):
                    continue
                if all(t in self.stopwords for t in tokens) and z[index] < 8:
                    continue
                if any(set(parts) <= set(other) for *_, other in found):
                    continue
                found.append((" ".join(tokens), float(z[index]), int(counts[index]), tuple(parts)))
        found.sort(key=lambda f: -f[1])
        return [(text, z, n) for text, z, n, _ in found[:8]]

    def _languages(self, tok, tok_msg) -> list[tuple[str, float]]:
        """Share of messages per language, by stopword votes (words that
        are stopwords in several languages abstain) plus letters only
        one of the languages uses."""
        if not self._language_words or len(tok) == 0:
            return []
        unique, inverse = np.unique(tok, return_inverse=True)
        words = self.mirror.corpus.words(unique.astype(np.uint32).tolist())
        names = list(self._language_words)
        membership = np.zeros((len(unique), len(names)), dtype=np.float32)
        for j, name in enumerate(names):
            vocab = self._language_words[name]
            membership[:, j] = [w in vocab for w in words]
        ambiguous = (membership >= 1).sum(axis=1) > 1
        membership[ambiguous] = 0
        for j, name in enumerate(names):
            letters = _TURKISH_LETTERS if name == "tr" else _GERMAN_LETTERS if name == "de" else None
            if letters:
                membership[:, j] += [0.5 if letters & set(w) else 0.0 for w in words]
        msgs, starts = np.unique(tok_msg, return_index=True)
        scores = np.add.reduceat(membership[inverse], starts, axis=0)
        best = np.where(scores.max(axis=1) > 0, scores.argmax(axis=1), -1)
        votes = np.bincount(best[best >= 0], minlength=len(names))
        known = votes.sum()
        if known == 0:
            return []
        return sorted(
            ((name, float(votes[j] / known)) for j, name in enumerate(names) if votes[j]),
            key=lambda x: -x[1],
        )

    # ------------------------------------------------------ semantic

    def _semantic(self, snap, cache, profile: Profile, rows, tz, ignored) -> None:
        from ..semantic.topics import cluster_topics
        from .data import assign_clusters

        embedded = rows[(snap.state[rows] == STATE_EMBEDDED) & ~snap.duplicate[rows]]
        profile.embedded = len(embedded)
        if len(embedded) < MIN_TOPIC_ROWS:
            return
        sample = embedded
        if len(sample) > TOPIC_SAMPLE:
            sample = np.sort(np.random.default_rng(profile.user_id % 2**32).choice(sample, TOPIC_SAMPLE, replace=False))
        matrix = np.asarray(snap.embeddings[sample], dtype=np.float32)
        contents = self.mirror.contents(sample)
        topics = cluster_topics(contents, matrix, self.stopwords)
        if topics:
            centers = np.stack([t.center for t in topics])
            labels = assign_clusters(snap, embedded, centers)
            local = local_micros(snap.time[embedded], tz)
            split = np.quantile(local, 2 / 3)
            recent = local >= split
            for i, topic in enumerate(topics[:6]):
                hit = labels == i
                share = float(hit.mean())
                before = hit[~recent].mean() if (~recent).any() else 0.0
                after = hit[recent].mean() if recent.any() else 0.0
                change = (after - before) / before if before else 0.0
                profile.topics.append(TopicShare(topic.label, share, float(change), topic.example))

        if cache.centroids is None:
            return
        vectors = matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)
        centered_mean = vectors.mean(axis=0) - cache.guild_mean
        mine = centered_mean / max(float(np.linalg.norm(centered_mean)), 1e-12)
        users = cache.centroid_users
        eligible = ~np.isin(users, list(ignored)) & (users != profile.user_id)
        if eligible.any():
            sims = cache.centroids @ mine
            sims[~eligible] = -np.inf
            best = int(np.argmax(sims))
            profile.twin = (int(users[best]), float(sims[best]))
        pos = np.searchsorted(users, profile.user_id)
        if pos < len(users) and users[pos] == profile.user_id:
            population = ~np.isin(users, list(ignored))
            profile.distinctiveness = _rank_pct(cache.centroid_norms[population], float(cache.centroid_norms[pos]))
            profile.semantic_range = _rank_pct(cache.spreads[population], float(cache.spreads[pos]))

        # The most characteristic message: closest to the member's
        # server-centered direction, among readable mid-length ones.
        scores = (vectors - cache.guild_mean) @ mine
        lengths = np.fromiter((len(c) for c in contents), dtype=np.int64, count=len(contents))
        readable = np.array(
            [
                28 <= n <= 170 and "http" not in c and "<@" not in c and "<:" not in c and len(c.split()) >= 4
                for c, n in zip(contents, lengths)
            ]
        )
        if readable.any():
            scores[~readable] = -np.inf
            best = int(np.argmax(scores))
            profile.quote = " ".join(contents[best].split())
            moment = int(local_micros(np.array([snap.time[sample[best]]]), tz)[0])
            profile.quote_time = EPOCH + timedelta(microseconds=moment)


# ------------------------------------------------------------- helpers


def _conversation(snap, rows_g, authors, user_ids, user_index, per_user, me, population, ignored):
    channel = snap.channel_id[rows_g]
    times = snap.time[rows_g]
    order = np.lexsort((times, channel))
    ch, t, a, ui = channel[order], times[order], authors[order], user_index[order]
    same_prev = np.concatenate(([False], ch[1:] == ch[:-1]))
    gap_prev = np.full(len(t), np.inf)
    gap_prev[1:] = (t[1:] - t[:-1]) / MICROS_PER_SECOND
    gap_prev[~same_prev] = np.inf
    prev_author = np.concatenate(([-1], a[:-1]))
    prev_index = np.concatenate(([-1], ui[:-1]))
    same_next = np.concatenate((ch[1:] == ch[:-1], [False]))
    gap_next = np.full(len(t), np.inf)
    gap_next[:-1] = (t[1:] - t[:-1]) / MICROS_PER_SECOND
    has_next = same_next.copy()
    gap_next[~same_next] = np.inf

    n_users = len(user_ids)
    starter = np.bincount(ui, weights=gap_prev >= STARTER_GAP_S, minlength=n_users) / np.maximum(per_user, 1)
    # A closer needs a later message in the channel to be judged.
    judged = has_next | (gap_prev < np.inf)
    closer_hits = has_next & (gap_next >= STARTER_GAP_S)
    closer = np.bincount(ui, weights=closer_hits, minlength=n_users) / np.maximum(
        np.bincount(ui, weights=judged, minlength=n_users), 1
    )

    replying = same_prev & (prev_author != a) & (gap_prev <= LATENCY_WINDOW_S)
    latency = np.full(n_users, np.nan)
    if replying.any():
        idx = ui[replying]
        gaps = gap_prev[replying]
        sort = np.lexsort((gaps, idx))
        idx, gaps = idx[sort], gaps[sort]
        starts = np.searchsorted(idx, np.arange(n_users), side="left")
        ends = np.searchsorted(idx, np.arange(n_users), side="right")
        enough = ends - starts >= 20
        mids = (starts + ends - 1) // 2
        latency[enough] = gaps[mids[enough]]

    # Reply graph within REPLY_WINDOW_S, both directions, with lift.
    edge = same_prev & (prev_author != a) & (gap_prev <= REPLY_WINDOW_S)
    ignored_mask = np.isin(user_ids, list(ignored))
    src, dst = ui[edge], prev_index[edge]
    keep = ~ignored_mask[src] & ~ignored_mask[dst]
    src, dst = src[keep], dst[keep]
    out_mine = np.bincount(dst[src == me], minlength=n_users)
    in_mine = np.bincount(src[dst == me], minlength=n_users)
    together = out_mine + in_mine
    total_edges = max(len(src), 1)
    involvement = np.bincount(src, minlength=n_users) + np.bincount(dst, minlength=n_users)
    my_edges = together.sum()
    expected = my_edges * involvement / max(2 * total_edges - involvement[me], 1)
    partners = []
    for j in np.argsort(-together)[:6]:
        if together[j] <= 0 or j == me:
            continue
        lift = together[j] / expected[j] if expected[j] > 0 else 0.0
        partners.append(Partner(int(user_ids[j]), int(together[j]), float(lift)))
    partners = partners[:5]

    mine = a == user_ids[me]
    runs = np.flatnonzero(mine & ~(same_prev & (prev_author == a)))
    run = float(mine.sum() / max(len(runs), 1))
    return {
        "starter": starter,
        "closer": closer,
        "latency": latency,
        "partners": partners,
        "run": run,
    }


def _doc_counts(tok: np.ndarray, tok_msg: np.ndarray, vocab: int) -> tuple[np.ndarray, np.ndarray]:
    """Document frequency per token id (a message repeating a word
    counts once)."""
    if len(tok) == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    keys = np.unique(tok_msg.astype(np.int64) * vocab + tok)
    return np.unique(keys % vocab, return_counts=True)


def _gram_counts(tok: np.ndarray, tok_msg: np.ndarray, vocab: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Document frequency per n-gram (keys in base ``vocab``), n-grams
    never spanning two messages."""
    empty = (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64))
    if len(tok) < n or vocab**n >= 2**62:
        return empty
    m = len(tok) - n + 1
    valid = tok_msg[: m] == tok_msg[n - 1 :]
    if not valid.any():
        return empty
    key = tok[:m].astype(np.int64)
    for k in range(1, n):
        key = key * vocab + tok[k : m + k]
    key, msg = key[valid], tok_msg[:m][valid]
    order = np.lexsort((msg, key))
    key, msg = key[order], msg[order]
    first = np.ones(len(key), dtype=bool)
    first[1:] = (key[1:] != key[:-1]) | (msg[1:] != msg[:-1])
    return np.unique(key[first], return_counts=True)


def _log_odds(ids, counts, n_group, bg_ids, bg_counts, n_bg, exclude_group: bool) -> np.ndarray:
    """z-scored log-odds with an informative Dirichlet prior (Monroe,
    Colaresi & Quinn 2008), group vs (background minus group)."""
    ids = np.asarray(ids, dtype=np.int64)
    counts = np.asarray(counts, dtype=np.float64)
    bg_ids = np.asarray(bg_ids, dtype=np.int64)
    bg_counts = np.asarray(bg_counts, dtype=np.float64)
    if len(bg_ids):
        pos = np.minimum(np.searchsorted(bg_ids, ids), len(bg_ids) - 1)
        bg = np.where(bg_ids[pos] == ids, bg_counts[pos], 0.0)
    else:
        bg = np.zeros(len(ids))
    if exclude_group:
        rest = np.maximum(bg - counts, 0.0)
        rest_n = max(n_bg - n_group, 1.0)
    else:
        rest, rest_n = bg, max(n_bg, 1.0)
    prior = (bg + counts + 1.0) / (n_bg + n_group + 1.0) * 10.0
    a0 = float(prior.sum()) or 1.0
    delta = np.log((counts + prior) / np.maximum(n_group + a0 - counts - prior, 1e-9)) - np.log(
        (rest + prior) / np.maximum(rest_n + a0 - rest - prior, 1e-9)
    )
    variance = 1.0 / (counts + prior) + 1.0 / (rest + prior)
    return delta / np.sqrt(variance)


def _is_wordish(word: str) -> bool:
    return (
        len(word) >= 2
        and not word.startswith("<")
        and "http" not in word
        and "/" not in word
        and any(ch.isalpha() for ch in word)
    )


def _catchphrases(contents: list[str]) -> list[tuple[str, int]]:
    said = Counter()
    for content in contents:
        flat = " ".join(content.lower().split())
        if len(flat) < 3 or "http" in flat or flat.startswith("<") or not any(ch.isalpha() for ch in flat):
            continue
        said[flat] += 1
    return [(text, n) for text, n in said.most_common(5) if n >= 5]


def _percentile(values: np.ndarray, me: int, population: np.ndarray, higher: bool) -> float | None:
    pool = values[population]
    pool = pool[np.isfinite(pool)]
    value = values[me]
    if len(pool) < 3 or not np.isfinite(value):
        return None
    pct = _rank_pct(pool, float(value))
    return pct if higher else 100.0 - pct


def _rank_pct(pool: np.ndarray, value: float) -> float:
    below = float((pool < value).sum())
    ties = float((pool == value).sum())
    return 100.0 * (below + 0.5 * ties) / len(pool)


def _longest_run(days: np.ndarray) -> int:
    if len(days) == 0:
        return 0
    breaks = np.flatnonzero(np.diff(days) != 1)
    bounds = np.concatenate(([-1], breaks, [len(days) - 1]))
    return int(np.diff(bounds).max())


def _monthly(local: np.ndarray) -> tuple[list[datetime], np.ndarray]:
    first = EPOCH + timedelta(microseconds=int(local.min()))
    last = EPOCH + timedelta(microseconds=int(local.max()))
    months = []
    year, month = first.year, first.month
    while (year, month) <= (last.year, last.month):
        months.append(datetime(year, month, 1))
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    edges = [int((m - EPOCH) / timedelta(microseconds=1)) for m in months]
    nxt = months[-1].replace(year=months[-1].year + 1, month=1) if months[-1].month == 12 else months[-1].replace(month=months[-1].month + 1)
    edges.append(int((nxt - EPOCH) / timedelta(microseconds=1)))
    counts, _ = np.histogram(local, bins=np.asarray(edges, dtype=np.int64))
    return months, counts


def segments(values: np.ndarray, min_len: int = 3, max_segments: int = 6) -> list[tuple[int, int]]:
    """Optimal partitioning of log1p(values) into constant-mean segments,
    penalized by 4 * sigma^2 * log(n) per change (sigma from first
    differences, robust to the changes themselves); neighbours with the
    closest levels merge until at most ``max_segments`` remain."""
    n = len(values)
    if n == 0:
        return []
    if n < 2 * min_len:
        return [(0, n)]
    y = np.log1p(np.asarray(values, dtype=np.float64))
    diffs = np.diff(y)
    sigma = float(np.median(np.abs(diffs - np.median(diffs)))) * 1.4826 / math.sqrt(2)
    sigma = max(sigma, 0.15)
    penalty = 4.0 * sigma**2 * math.log(n)
    s1 = np.concatenate(([0.0], np.cumsum(y)))
    s2 = np.concatenate(([0.0], np.cumsum(y * y)))
    best = np.full(n + 1, np.inf)
    best[0] = -penalty
    back = np.zeros(n + 1, dtype=np.int64)
    for j in range(min_len, n + 1):
        i = np.arange(0, j - min_len + 1)
        i = i[(i == 0) | (i >= min_len)]
        length = j - i
        total = s1[j] - s1[i]
        cost = (s2[j] - s2[i]) - total * total / length
        value = best[i] + cost + penalty
        k = int(np.argmin(value))
        best[j], back[j] = value[k], i[k]
    cuts = []
    j = n
    while j > 0:
        cuts.append(j)
        j = int(back[j])
    bounds = [0] + sorted(cuts)
    spans = list(zip(bounds[:-1], bounds[1:]))
    while len(spans) > max_segments:
        levels = [y[a:b].mean() for a, b in spans]
        k = int(np.argmin(np.abs(np.diff(levels))))
        spans[k : k + 2] = [(spans[k][0], spans[k + 1][1])]
    return spans


def _eras(months: list[datetime], monthly: np.ndarray, max_eras: int = 6, min_len: int = 3) -> list[Era]:
    return [
        Era(months[a], _next_month(months[b - 1]), float(monthly[a:b].mean()))
        for a, b in segments(monthly, min_len, max_eras)
    ]


def _next_month(day: datetime) -> datetime:
    return day.replace(year=day.year + 1, month=1) if day.month == 12 else day.replace(month=day.month + 1)


def _months_between(a: datetime, b: datetime) -> int:
    return (b.year - a.year) * 12 + b.month - a.month


def _chronotype(mean_hour: float, strength: float) -> str:
    """round | night | early | day | evening (names live in card.py)."""
    if strength < 0.12:
        return "round"
    if mean_hour >= 21 or mean_hour < 4:
        return "night"
    if mean_hour < 9:
        return "early"
    if mean_hour < 17:
        return "day"
    return "evening"


# Traits that can name an archetype (titles live in card.py).
ARCHETYPE_TRAITS = (
    "starter", "closer", "speed", "length", "richness", "questions", "laugh", "caps",
    "links", "emoji", "mentions", "spice", "media", "exclaim", "night",
)


def _archetype(chronotype: str, traits: list[Trait]) -> tuple[tuple[str, str], list[tuple[str, int]]]:
    ranked = sorted(
        (t for t in traits if t.percentile is not None and t.key in ARCHETYPE_TRAITS),
        key=lambda t: -t.percentile,
    )
    if ranked and ranked[0].percentile >= 60:
        if ranked[0].key == "night" and chronotype == "night" and len(ranked) > 1:
            ranked = ranked[1:]
        noun = ranked[0].key
    else:
        noun = "regular"
    detail = [(t.key, max(1, round(100 - t.percentile))) for t in ranked[:3] if t.percentile >= 75]
    return (chronotype, noun), detail


def _language_words(languages: tuple[str, ...]) -> dict[str, frozenset[str]]:
    import stopwordsiso

    from ..markov.generator import _ISO3_TO_ISO1

    result = {}  # ISO 639-1 code -> stopwords; names live in card.py
    for language in languages or ("en",):
        code = _ISO3_TO_ISO1.get(language.strip().lower(), language.strip().lower())
        if stopwordsiso.has_lang(code):
            result[code] = frozenset(stopwordsiso.stopwords(code))
    return result if len(result) >= 2 else {}
