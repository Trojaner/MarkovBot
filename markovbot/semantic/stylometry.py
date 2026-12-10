"""Writing-style models behind /whosaidit and /altdetector.

Sentence embeddings encode what a message is about, not how it is
written, so comparing a phrase with per-user embedding centroids barely
beats always naming the most active member. Two models replace that:

* ``Attribution``: a linear classifier over character and word n-gram
  TF-IDF features, trained on each member's messages. It sees spelling,
  punctuation, slang and casing, and its probabilities are calibrated
  well enough to show: when it is 50% sure it is usually right.
* ``AltIndex``: per-user style profiles (character n-grams, vocabulary,
  embedding centroid and surface habits such as length, casing and
  punctuation), each mean-centered and compared by cosine, standardized
  and summed. A hubness correction (CSLS) then discounts generic users
  who resemble everyone, which otherwise crowd the top of the list.

Both are built from the local mirror in a worker thread. Building is
pure and synchronous here; ``SemanticStore`` owns scheduling and
caching."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

# Attribution: only the most active members are candidates. The
# classifier keeps one weight row per candidate (about 0.4 MB each), and
# on the servers measured, top-1 accuracy was the same with every
# member as with the top 256. Capping messages per member instead cost
# several points of accuracy, so every message is used.
MAX_CANDIDATES = 256
CHAR_FEATURES = 150_000
WORD_FEATURES = 100_000
TRAIN_JOBS = 4

# Alt profiles.
ALT_CHAR_FEATURES = 200_000
ALT_WORD_FEATURES = 100_000
HUBNESS_NEIGHBORS = 10
HABIT_WEIGHT = 0.5

_WORD_TOKENS = r"(?u)\b\w+\b|[^\w\s]"
_EMOJI = re.compile(r"[\U0001F300-\U0001FAFF☀-➿]")
_CUSTOM_EMOJI = re.compile(r"<a?:\w+:\d+>")
_LAUGH = re.compile(r"(?i)\b(?:a?ha(?:ha)+h?|he(?:he)+|lo+l|xd+|sjsj\w*|kdjs\w*|asd\w*)\b")
_REPEAT = re.compile(r"(.)\1{2,}")


def _drop_stop_words(vectorizer) -> None:
    # Older scikit-learn keeps every pruned term in ``stop_words_``,
    # which for a chat corpus is millions of strings nobody needs.
    if hasattr(vectorizer, "stop_words_"):
        vectorizer.stop_words_ = None


def _attribution_vectorizers():
    from sklearn.feature_extraction.text import TfidfVectorizer

    chars = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(2, 4), min_df=3, sublinear_tf=True,
        lowercase=False, max_features=CHAR_FEATURES, dtype=np.float32,
    )
    words = TfidfVectorizer(
        analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True,
        token_pattern=_WORD_TOKENS, max_features=WORD_FEATURES,
        dtype=np.float32,
    )
    return chars, words


@dataclass
class Attribution:
    """Who would write a phrase: calibrated probabilities over the
    server's most active members."""

    user_ids: np.ndarray
    counts: np.ndarray
    chars: object
    words: object
    coef: np.ndarray  # float32 (candidates x features)
    intercept: np.ndarray  # float64

    def _features(self, texts: Sequence[str]):
        from scipy.sparse import hstack

        return hstack(
            [self.chars.transform(texts), self.words.transform(texts)]
        ).tocsr()

    def probabilities(self, texts: Sequence[str]) -> np.ndarray:
        """(texts x candidates) probabilities, rows summing to 1: the
        one-vs-rest sigmoids normalized, as scikit-learn does."""
        X = self._features(texts)
        logits = np.asarray(X @ self.coef.T, dtype=np.float64) + self.intercept
        if len(self.user_ids) == 2:
            # A binary model has one weight row, for the second class.
            p = 1.0 / (1.0 + np.exp(-logits[:, :1]))
            return np.hstack([1.0 - p, p])
        p = 1.0 / (1.0 + np.exp(-logits))
        return p / np.maximum(p.sum(axis=1, keepdims=True), 1e-300)

    def rank(self, text: str, limit: int = 3) -> list[tuple[int, float, int]]:
        """Best candidates for one phrase: (user_id, probability,
        message count), most likely first."""
        p = self.probabilities([text])[0]
        top = np.argsort(-p, kind="stable")[:limit]
        return [
            (int(self.user_ids[i]), float(p[i]), int(self.counts[i]))
            for i in top
        ]


def build_attribution(
    user_ids: np.ndarray,
    texts: Sequence[str],
    *,
    min_messages: int,
    max_candidates: int = MAX_CANDIDATES,
    jobs: int = TRAIN_JOBS,
) -> Attribution | None:
    """Train on one server's messages (parallel sequences). None when
    fewer than two members have ``min_messages``."""
    from scipy.sparse import hstack
    from sklearn.linear_model import SGDClassifier

    users, counts = np.unique(user_ids, return_counts=True)
    order = np.argsort(-counts, kind="stable")
    users, counts = users[order], counts[order]
    eligible = counts >= min_messages
    users, counts = users[eligible][:max_candidates], counts[eligible][:max_candidates]
    if len(users) < 2:
        return None

    rows = np.flatnonzero(np.isin(user_ids, users))
    index = {int(u): i for i, u in enumerate(users)}
    y = np.fromiter((index[int(u)] for u in user_ids[rows]), dtype=np.int64, count=len(rows))

    chars, words = _attribution_vectorizers()
    corpus = [texts[i] for i in rows]
    try:
        X = hstack([chars.fit_transform(corpus), words.fit_transform(corpus)]).tocsr()
    except ValueError:  # empty vocabulary: nothing but emoji and links
        return None
    _drop_stop_words(chars)
    _drop_stop_words(words)
    del corpus

    model = SGDClassifier(
        loss="log_loss", alpha=2e-6, max_iter=15, tol=None,
        random_state=0, n_jobs=jobs,
    )
    model.fit(X, y)
    return Attribution(
        user_ids=users.astype(np.int64),
        counts=counts.astype(np.int64),
        chars=chars,
        words=words,
        coef=model.coef_.astype(np.float32),
        intercept=model.intercept_.astype(np.float64),
    )


# ------------------------------------------------------------------ alts


def habits(texts: Sequence[str]) -> np.ndarray:
    """Surface habits per message (float32 rows): length, casing,
    punctuation, emoji, laughter, links, mentions, repeated letters."""
    out = np.zeros((len(texts), 18), dtype=np.float32)
    for i, t in enumerate(texts):
        length = max(len(t), 1)
        stripped = t.rstrip()
        out[i] = (
            np.log1p(len(t)),
            np.log1p(len(t.split())),
            sum(c.isupper() for c in t) / length,
            t[:1].isupper(),
            stripped[-1:] in (".", "!", "?"),
            t.count(",") / length,
            "..." in t,
            "?" in t,
            "!" in t,
            t == t.lower(),
            _EMOJI.search(t) is not None,
            _CUSTOM_EMOJI.search(t) is not None,
            _LAUGH.search(t) is not None,
            "http" in t,
            "<@" in t,
            _REPEAT.search(t) is not None,
            "'" in t,
            '"' in t,
        )
    return out


def _membership(groups: np.ndarray, n_groups: int):
    """Sparse (groups x rows) averaging matrix."""
    from scipy.sparse import csr_matrix

    sizes = np.bincount(groups, minlength=n_groups).astype(np.float64)
    weights = 1.0 / sizes[groups]
    return csr_matrix(
        (weights, (groups, np.arange(len(groups)))), shape=(n_groups, len(groups))
    )


def centered_cosine(profiles) -> np.ndarray:
    """Cosine similarity between rows after subtracting the mean row.

    Works on sparse profiles without densifying them: the centered Gram
    matrix is G - P·m - (P·m)ᵀ + m·m, with G = P·Pᵀ."""
    from scipy.sparse import issparse

    if issparse(profiles):
        gram = (profiles @ profiles.T).toarray()
        mean = np.asarray(profiles.mean(axis=0)).ravel()
        projected = np.asarray(profiles @ mean).ravel()
    else:
        profiles = np.asarray(profiles, dtype=np.float64)
        gram = profiles @ profiles.T
        mean = profiles.mean(axis=0)
        projected = profiles @ mean
    centered = gram - projected[:, None] - projected[None, :] + float(mean @ mean)
    norms = np.sqrt(np.maximum(np.diag(centered), 1e-12))
    return centered / norms[:, None] / norms[None, :]


def _standardize(similarity: np.ndarray) -> np.ndarray:
    off = similarity[np.triu_indices(len(similarity), 1)]
    return (similarity - off.mean()) / max(float(off.std()), 1e-9)


def hubness_corrected(similarity: np.ndarray, k: int = HUBNESS_NEIGHBORS) -> np.ndarray:
    """CSLS: 2·s(a, b) − r(a) − r(b), where r is a user's mean similarity
    to their k nearest others. A user close to everyone stops ranking
    high with everyone."""
    n = len(similarity)
    k = max(1, min(k, n - 1))
    masked = similarity.copy()
    np.fill_diagonal(masked, -np.inf)
    nearest = np.partition(masked, n - k, axis=1)[:, n - k:]
    radius = nearest.mean(axis=1)
    return 2 * similarity - radius[:, None] - radius[None, :]


# Habit columns from ``habits()``; explanations name them by these keys.
HABIT_KEYS = (
    "length", "words", "capitals", "capitalized", "full_stop", "commas",
    "ellipsis", "question", "exclaim", "lowercase", "emoji", "custom_emoji",
    "laugh", "link", "mention", "stretched", "apostrophe", "quotes",
)
# Shown as explanations; "words" repeats "length" in other units.
EXPLAINED_HABITS = tuple(k for k in HABIT_KEYS if k != "words")
SIGNALS = ("chars", "words", "topics", "habits")
_EXAMPLE_MIN_WORDS = 3
_EXAMPLE_MAX_CHARS = 300


@dataclass
class AltPair:
    user_a: int
    user_b: int
    score: float  # standard deviations above the average pair
    count_a: int
    count_b: int
    mutual: bool  # each is the other's closest match


@dataclass
class SharedHabit:
    key: str  # one of HABIT_KEYS
    value_a: float  # the users' average (a share, or a length for "length")
    value_b: float
    server: float  # the average user's


@dataclass
class AltIndex:
    user_ids: np.ndarray
    counts: np.ndarray
    scores: np.ndarray  # standardized CSLS, (users x users)
    combined: np.ndarray  # standardized sum before the hubness correction
    # Per-signal standardized similarities (float32, users x users), for
    # explaining a pair; a signal missing on a tiny corpus is absent.
    signals: dict = field(default_factory=dict)
    habit_profiles: np.ndarray | None = None  # users x len(HABIT_KEYS), raw averages
    word_profiles: object = None  # sparse users x vocabulary, mean TF-IDF
    word_mean: np.ndarray | None = None
    vocabulary: np.ndarray | None = None  # feature names of word_profiles
    chars: object = None  # fitted character vectorizer, for message examples

    def _position(self, user_id: int) -> int | None:
        hits = np.flatnonzero(self.user_ids == user_id)
        return None if len(hits) == 0 else int(hits[0])

    def _mutual(self, combined: np.ndarray, i: int, j: int) -> bool:
        return bool(combined[i].argmax() == j and combined[j].argmax() == i)

    def pairs(
        self, *, min_score: float, limit: int, min_messages: int = 0, exclude=()
    ) -> list[AltPair]:
        visible = ~np.isin(self.user_ids, np.asarray(list(exclude), dtype=np.int64))
        visible &= self.counts >= min_messages
        idx = np.flatnonzero(visible)
        if len(idx) < 2:
            return []
        scores = self.scores[np.ix_(idx, idx)]
        # "Closest match" is judged among every profile, not just the
        # listed ones, so the threshold never changes what it means.
        combined = self.combined.copy()
        np.fill_diagonal(combined, -np.inf)
        a, b = np.triu_indices(len(idx), 1)
        values = scores[a, b]
        chosen = np.flatnonzero(values >= min_score)
        chosen = chosen[np.argsort(-values[chosen], kind="stable")][:limit]
        return [
            AltPair(
                user_a=int(self.user_ids[idx[a[i]]]),
                user_b=int(self.user_ids[idx[b[i]]]),
                score=float(values[i]),
                count_a=int(self.counts[idx[a[i]]]),
                count_b=int(self.counts[idx[b[i]]]),
                mutual=self._mutual(combined, idx[a[i]], idx[b[i]]),
            )
            for i in chosen
        ]

    def matches(
        self,
        user_id: int,
        *,
        min_score: float,
        limit: int,
        min_messages: int = 0,
        nearest: int = 3,
        exclude=(),
    ) -> list[AltPair] | None:
        """Likely alts of one user: others scoring at least ``min_score``
        with them who are also among their ``nearest`` closest profiles
        (or have them among theirs). None when the user has no profile."""
        me = self._position(user_id)
        if me is None:
            return None
        combined = self.combined.copy()
        np.fill_diagonal(combined, -np.inf)
        k = max(1, min(nearest, len(self.user_ids) - 1))
        mine = set(np.argsort(-combined[me], kind="stable")[:k].tolist())
        excluded = set(int(u) for u in exclude)
        found = []
        for other in np.argsort(-self.scores[me], kind="stable"):
            other = int(other)
            if other == me or self.scores[me, other] < min_score:
                if other != me:
                    break
                continue
            if int(self.user_ids[other]) in excluded or self.counts[other] < min_messages:
                continue
            theirs = np.argsort(-combined[other], kind="stable")[:k]
            if other not in mine and me not in theirs:
                continue
            found.append(AltPair(
                user_a=user_id,
                user_b=int(self.user_ids[other]),
                score=float(self.scores[me, other]),
                count_a=int(self.counts[me]),
                count_b=int(self.counts[other]),
                mutual=self._mutual(combined, me, other),
            ))
            if len(found) >= limit:
                break
        return found

    def signal_breakdown(self, user_a: int, user_b: int) -> dict[str, tuple[float, int, int]]:
        """Per signal, and "overall" for the final score: (standard
        deviations above the average pair, the pair's rank among all
        pairs with 1 the most alike, the number of pairs)."""
        i, j = self._position(user_a), self._position(user_b)
        out = {}
        if i is None or j is None:
            return out
        upper = np.triu_indices(len(self.user_ids), 1)
        total = len(upper[0])

        def ranked(matrix) -> tuple[float, int, int]:
            value = float(matrix[i, j])
            return value, int((matrix[upper] > value).sum()) + 1, total

        out["overall"] = ranked(self.scores)
        for name in SIGNALS:
            if name in self.signals:
                out[name] = ranked(self.signals[name])
        return out

    def shared_habits(
        self, user_a: int, user_b: int, *, min_z: float = 1.0, limit: int = 4
    ) -> list[SharedHabit]:
        """Habits both users have to an unusual degree, in the same
        direction (both far more lowercase than average, say)."""
        i, j = self._position(user_a), self._position(user_b)
        if i is None or j is None or self.habit_profiles is None:
            return []
        profiles = self.habit_profiles
        mean = profiles.mean(axis=0)
        spread = np.maximum(profiles.std(axis=0), 1e-9)
        za, zb = (profiles[i] - mean) / spread, (profiles[j] - mean) / spread
        found = []
        for col, key in enumerate(HABIT_KEYS):
            if key not in EXPLAINED_HABITS or np.sign(za[col]) != np.sign(zb[col]):
                continue
            strength = min(abs(za[col]), abs(zb[col]))
            if strength >= min_z:
                found.append((strength, col, key))
        found.sort(reverse=True)

        def shown(col: int, value: float) -> float:
            return float(np.expm1(value)) if HABIT_KEYS[col] == "length" else float(value)

        return [
            SharedHabit(
                key, shown(col, profiles[i, col]), shown(col, profiles[j, col]),
                shown(col, mean[col]),
            )
            for _, col, key in found[:limit]
        ]

    def shared_words(self, user_a: int, user_b: int, *, limit: int = 8) -> list[str]:
        """Words both users lean on far more than the average user."""
        i, j = self._position(user_a), self._position(user_b)
        if i is None or j is None or self.word_profiles is None:
            return []
        a = np.asarray(self.word_profiles[i].todense()).ravel()
        b = np.asarray(self.word_profiles[j].todense()).ravel()
        floor = self.word_mean * 2 + 1e-6
        both = np.minimum(a, b)
        score = np.where((a > floor) & (b > floor), both - self.word_mean, 0.0)
        found = []
        for col in np.argsort(-score, kind="stable"):
            if score[col] <= 0 or len(found) >= limit:
                break
            word = str(self.vocabulary[col])
            # Mention and channel IDs, stray letters and bare numbers say
            # nothing about style.
            if len(word) < 2 or word.isdigit():
                continue
            found.append(word)
        return found


def similar_messages(
    texts_a: Sequence[str],
    vectors_a: np.ndarray,
    texts_b: Sequence[str],
    vectors_b: np.ndarray,
    chars,
    *,
    limit: int = 2,
) -> list[tuple[str, str, float]]:
    """The closest pairs of messages between two users, each message used
    once: (text_a, text_b, similarity 0..1). Similarity averages wording
    (character n-grams) and meaning (embeddings), so pairs that are
    phrased alike rank above pairs that merely share a topic."""

    def usable(texts, vectors):
        keep = [
            i for i, t in enumerate(texts)
            if len(t.split()) >= _EXAMPLE_MIN_WORDS and len(t) <= _EXAMPLE_MAX_CHARS
        ]
        return [texts[i] for i in keep], np.asarray(vectors, dtype=np.float32)[keep]

    texts_a, vectors_a = usable(texts_a, vectors_a)
    texts_b, vectors_b = usable(texts_b, vectors_b)
    if not texts_a or not texts_b:
        return []

    def unit(m):
        return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)

    meaning = unit(vectors_a) @ unit(vectors_b).T
    wording = (chars.transform(texts_a) @ chars.transform(texts_b).T).toarray()
    similarity = 0.5 * meaning + 0.5 * wording
    found, used_a, used_b, seen = [], set(), set(), set()
    for flat in np.argsort(-similarity, axis=None, kind="stable"):
        i, j = divmod(int(flat), similarity.shape[1])
        key = (texts_a[i].casefold(), texts_b[j].casefold())
        if i in used_a or j in used_b or key in seen:
            continue
        found.append((texts_a[i], texts_b[j], float(similarity[i, j])))
        used_a.add(i)
        used_b.add(j)
        seen.add(key)
        if len(found) >= limit:
            break
    return found


def build_alt_index(
    user_ids: np.ndarray,
    texts: Sequence[str],
    embeddings: np.ndarray,
    *,
    min_messages: int,
    embedding_rows: np.ndarray | None = None,
    chunk_rows: int = 65536,
) -> AltIndex | None:
    """Style profiles for every member with ``min_messages``. ``user_ids``
    and ``texts`` are parallel; message i's embedding is
    ``embeddings[embedding_rows[i]]`` (or ``embeddings[i]`` without
    ``embedding_rows``), read in chunks so a memory-mapped float16 matrix
    is never converted whole. None below three profiles: with fewer
    there is no average style to compare against."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    users, counts = np.unique(user_ids, return_counts=True)
    keep = counts >= min_messages
    users, counts = users[keep], counts[keep]
    if len(users) < 3:
        return None
    rows = np.flatnonzero(np.isin(user_ids, users))
    groups = np.searchsorted(users, user_ids[rows])
    average = _membership(groups, len(users))
    corpus = [texts[i] for i in rows]

    chars = TfidfVectorizer(
        analyzer="char", ngram_range=(1, 3), min_df=5, sublinear_tf=True,
        lowercase=False, max_features=ALT_CHAR_FEATURES, dtype=np.float32,
    )
    words = TfidfVectorizer(
        analyzer="word", token_pattern=r"(?u)\b\w+\b", min_df=5,
        sublinear_tf=True, max_features=ALT_WORD_FEATURES, dtype=np.float32,
    )
    signals: dict[str, np.ndarray] = {}
    word_profiles = word_mean = vocabulary = None
    fitted_chars = None
    try:
        signals["chars"] = _standardize(
            centered_cosine(average @ chars.fit_transform(corpus))
        )
        _drop_stop_words(chars)
        fitted_chars = chars
    except ValueError:  # vocabulary too small for min_df
        pass
    try:
        word_profiles = (average @ words.fit_transform(corpus)).astype(np.float32).tocsr()
        signals["words"] = _standardize(centered_cosine(word_profiles))
        word_mean = np.asarray(word_profiles.mean(axis=0)).ravel()
        vocabulary = words.get_feature_names_out()
    except ValueError:
        word_profiles = None
    lookup = rows if embedding_rows is None else embedding_rows[rows]
    centroids = np.zeros((len(users), embeddings.shape[1]), dtype=np.float64)
    for start in range(0, len(rows), chunk_rows):
        chunk = np.asarray(embeddings[lookup[start:start + chunk_rows]], dtype=np.float32)
        centroids += average[:, start:start + chunk_rows] @ chunk
    signals["topics"] = _standardize(centered_cosine(centroids))
    combined = sum(signals.values())

    habit_profiles = np.asarray(average @ habits(corpus))
    habit = (habit_profiles - habit_profiles.mean(axis=0)) / np.maximum(
        habit_profiles.std(axis=0), 1e-9
    )
    habit = habit / np.maximum(np.linalg.norm(habit, axis=1, keepdims=True), 1e-9)
    signals["habits"] = _standardize(habit @ habit.T)
    combined = combined + HABIT_WEIGHT * signals["habits"]

    scores = _standardize(hubness_corrected(combined))
    return AltIndex(
        user_ids=users.astype(np.int64),
        counts=counts.astype(np.int64),
        scores=scores,
        combined=combined,
        signals={k: v.astype(np.float32) for k, v in signals.items()},
        habit_profiles=habit_profiles.astype(np.float64),
        word_profiles=word_profiles,
        word_mean=word_mean,
        vocabulary=vocabulary,
        chars=fitted_chars,
    )
