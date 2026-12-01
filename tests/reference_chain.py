"""Reference: the original pure-Python chain, kept to check the native port.

Contexts of order 1..max_order live in one flat hash map keyed by tuples of
casefolded, interned tokens (which hash and compare faster than joined
strings), with frequency-weighted successor counts. Generation picks the
order to sample at by Witten-Bell interpolation — the longest matched
context is kept with probability n/(n+d), otherwise it backs off one order —
so well-attested contexts dominate while one-off contexts defer to shorter,
better-evidenced ones. A small novelty chance additionally swaps a
near-deterministic choice for a lower-order context that actually branches,
curbing verbatim replay. Emitted tokens keep their casing."""

from __future__ import annotations

import heapq
import random
from math import ceil
from sys import intern
from typing import Iterable, Sequence

import regex

DEFAULT_TOKEN_PATTERN = r"(?![\p{Z}\p{C}])[\p{L}\p{M}\p{S}\p{N}\p{P}]+"

_EOS = "\x00"
_Successors = list | dict
_Context = tuple[str, ...]
_DETERMINISTIC_SHARE = 0.9
_EDGE_PUNCT = regex.compile(r"^\p{P}+|\p{P}+$")


def _canonical(tokens: Iterable[str]) -> list[str]:
    stripped = (_EDGE_PUNCT.sub("", token) for token in tokens)
    return [token for token in stripped if token]


def _occurrences(successors: _Successors) -> int:
    if type(successors) is list:
        return successors[1]
    return sum(successors.values())


def _top_share(successors: _Successors) -> float:
    if type(successors) is list:
        return 1.0
    values = successors.values()
    return max(values) / sum(values)


class MarkovChain:
    def __init__(
        self,
        min_order: int = 2,
        max_order: int = 4,
        stopwords: Iterable[str] = (),
        token_pattern: str | None = None,
        novelty: float = 0.15,
    ) -> None:
        if min_order < 1 or max_order < min_order:
            raise ValueError("Require 1 <= min_order <= max_order.")

        self._min_order = min_order
        self._max_order = max_order
        self._novelty = novelty
        self._stopwords = frozenset(word.casefold() for word in stopwords)
        self._pattern = regex.compile(token_pattern or DEFAULT_TOKEN_PATTERN)
        self._transitions: dict[_Context, _Successors] = {}
        self._starts: list[tuple[str, ...]] = []
        self._corpus_parts: list[str] = []
        self._corpus_blob: str | None = None

    def __len__(self) -> int:
        return len(self._transitions)

    @property
    def min_order(self) -> int:
        return self._min_order

    @property
    def max_order(self) -> int:
        return self._max_order

    def add_to_corpus(self, text: str) -> None:
        tokens = [intern(token) for token in self._pattern.findall(text)]
        if len(tokens) <= self._min_order:
            return

        folded = tuple(intern(token.casefold()) for token in tokens)
        self._starts.append(tuple(tokens[: self._min_order]))
        part = " ".join(_canonical(folded))
        if part:
            self._corpus_parts.append(part)
            self._corpus_blob = None

        transitions = self._transitions
        max_order = self._max_order
        total = len(tokens)

        for position in range(1, total + 1):
            successor = tokens[position] if position < total else _EOS
            start = position - max_order if position > max_order else 0

            for context_start in range(start, position):
                context = folded[context_start:position]
                current = transitions.get(context)

                if current is None:
                    transitions[context] = [successor, 1]
                elif type(current) is list:
                    if current[0] is successor or current[0] == successor:
                        current[1] += 1
                    else:
                        transitions[context] = {current[0]: current[1], successor: 1}
                else:
                    current[successor] = current.get(successor, 0) + 1

    def random_start(self, rng=random) -> list[str]:
        if not self._starts:
            return []
        return list(rng.choice(self._starts))

    def next_token(
        self,
        sequence: Sequence[str],
        avoid_eos: bool = False,
        rng=random,
        max_order: int | None = None,
    ) -> str | None:
        """Sample the next token for a sequence, or None if the message ends.

        The sampling order is chosen by Witten-Bell interpolation over the
        matched contexts (longest first, down to ``min_order``);
        ``max_order`` caps the context length below the chain's maximum.
        """
        if not sequence:
            return None

        order_cap = self._max_order
        if max_order is not None and max_order < order_cap:
            order_cap = max_order
        window = tuple(token.casefold() for token in sequence[-order_cap:])
        lowest = 1 if len(sequence) < self._min_order else self._min_order

        hits: list[_Successors] = []
        get = self._transitions.get
        length = len(window)
        for order in range(length, lowest - 1, -1):
            successors = get(window[length - order:])
            if successors is not None:
                hits.append(successors)

        if not hits:
            return None

        chosen = len(hits) - 1
        for index in range(len(hits) - 1):
            successors = hits[index]
            if type(successors) is list:
                occurrences, distinct = successors[1], 1
            else:
                occurrences = sum(successors.values())
                distinct = len(successors)
            if rng.random() * (occurrences + distinct) < occurrences:
                chosen = index
                break

        if (
            chosen + 1 < len(hits)
            and rng.random() < self._novelty
            and _top_share(hits[chosen]) >= _DETERMINISTIC_SHARE
        ):
            for index in range(chosen + 1, len(hits)):
                if _top_share(hits[index]) < _DETERMINISTIC_SHARE:
                    chosen = index
                    break

        for successors in (hits[chosen], *hits[:chosen], *hits[chosen + 1:]):
            token = self._sample(successors, avoid_eos, rng)
            if token is None:
                continue
            return None if token == _EOS else token

        return None

    @staticmethod
    def _sample(successors: _Successors, exclude_eos: bool, rng) -> str | None:
        """Weighted-sample a successor; None means nothing eligible here."""
        if type(successors) is list:
            token = successors[0]
            if token == _EOS and exclude_eos:
                return None
            return token

        if exclude_eos and _EOS in successors:
            eligible = [
                (token, count)
                for token, count in successors.items()
                if token != _EOS
            ]
            if not eligible:
                return None
            tokens, weights = zip(*eligible)
            return rng.choices(tokens, weights=weights)[0]

        return rng.choices(
            list(successors.keys()), weights=list(successors.values())
        )[0]

    def overlaps_corpus(
        self,
        text: str,
        max_order: int | None = None,
        overlap_ratio: float = 0.5,
        overlap_cap: int = 15,
    ) -> bool:
        """True if ``text`` substantially replays a training message.

        Rejects any contiguous token run of roughly ``overlap_ratio`` of the
        text (capped at ``overlap_cap``, never shorter than ``max_order`` + 2
        since an order-N walk copies runs of N+1 tokens by construction, and
        clamped to the text length so short texts are checked whole).
        Comparison is casefolded with edge punctuation stripped, so exact
        replays and punctuation-only variants are always caught.
        """
        folded = _canonical(
            token.casefold() for token in self._pattern.findall(text)
        )
        if not folded:
            return False

        blob = self._corpus_blob
        if blob is None:
            blob = "\n " + " \n ".join(self._corpus_parts) + " \n"
            self._corpus_blob = blob

        if f"\n {' '.join(folded)} \n" in blob:
            return True

        order = self._max_order if max_order is None else max_order
        gram_length = max(
            min(overlap_cap, ceil(overlap_ratio * len(folded))), order + 2
        )
        gram_length = min(gram_length, len(folded))

        for start in range(len(folded) - gram_length + 1):
            gram = " ".join(folded[start : start + gram_length])
            if f" {gram} " in blob:
                return True
        return False

    def top_ngram_frequency(
        self, n: int, include_token: str | None = None
    ) -> list[tuple[str, int]]:
        """The n most frequent contexts (all orders) with occurrence counts."""
        needle = include_token.casefold() if include_token else None
        stopwords = self._stopwords

        candidates = (
            (context, _occurrences(successors))
            for context, successors in self._transitions.items()
            if (needle is None or any(needle in token for token in context))
            and not all(token in stopwords for token in context)
        )

        top = heapq.nlargest(n, candidates, key=lambda pair: pair[1])
        return [(" ".join(context), count) for context, count in top]
