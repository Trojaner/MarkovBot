"""The native chain must behave exactly like the original Python chain
(tests/reference_chain.py): same contexts, successor counts, top n-grams
and replay detection; text helpers must match markovbot.util."""

import random

import pytest

from markovbot import _native
from markovbot.util import normalize, usable

from reference_chain import _EOS, MarkovChain

WORDS = (
    "the a and to of in is it you that he was for on are with as I his they"
    " be at one have this from or had by hot word but what some we can out"
    " bir ve bu da de ne için çok ama gibi daha ben sen o İstanbul ŞEKER"
    " ıhlamur Straße groß über Ölçü naïve café ... !! ?? 😀 #tag @user 123"
).split()
PUNCT = ["", "", "", ".", ",", "!", "?", "...", "'", '"']


def make_messages(count: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    messages = []
    for _ in range(count):
        words = []
        for _ in range(rng.randint(1, 18)):
            word = rng.choice(WORDS)
            if rng.random() < 0.2:
                word = word.capitalize()
            words.append(rng.choice(PUNCT[:3]) + word + rng.choice(PUNCT))
        sep = rng.choice([" ", " ", " ", "  ", "\n", "\n\n", "\t "])
        message = sep.join(words)
        if rng.random() < 0.05:
            message = "!" + message
        if rng.random() < 0.03:
            message += " https://example.com"
        if rng.random() < 0.1:
            message = "  " + message + " 　"
        messages.append(message)
    return messages


@pytest.fixture(scope="module")
def chains():
    raw = make_messages(4000, seed=1)
    texts = [text for content in raw if (text := usable(content))]
    reference = MarkovChain(2, 4, stopwords={"the", "a", "bir", "ve"})
    for text in texts:
        reference.add_to_corpus(text)
    corpus = _native.Corpus()
    first, flags = corpus.add(raw)
    rows = [first + i for i, flag in enumerate(flags) if flag]
    native = corpus.build_chain(rows)
    return raw, texts, reference, native


def test_text_helpers_match_python():
    samples = make_messages(3000, seed=2) + [
        "",
        " ",
        "a b",
        "a  b c",
        "aᰀb c d",
        "x\x1c\x1cy z w",
        "```code``` a b c",
        "!cmd a b",
        "! a b",
        "Straße İstanbul ΣΑΣ",
    ]
    for content in samples:
        assert _native.normalize(content) == normalize(content)
        assert _native.usable(content) == usable(content)
        assert _native.casefold(content) == content.casefold()


def test_usable_flags(chains):
    raw, texts, _, _ = chains
    corpus = _native.Corpus()
    _, flags = corpus.add(raw)
    assert sum(flags) == len(texts)


def test_contexts_and_successors_identical(chains):
    _, _, reference, native = chains
    assert len(native) == len(reference)
    for context, successors in reference._transitions.items():
        expected = (
            {successors[0]: successors[1]}
            if type(successors) is list
            else dict(successors)
        )
        expected = {("\x00" if k == _EOS else k): v for k, v in expected.items()}
        assert dict(native.successors(list(context))) == expected, context


@pytest.mark.parametrize("needle", [None, "bir", "the", "ş", "zzz"])
def test_top_ngrams_identical(chains, needle):
    _, _, reference, native = chains
    assert native.top_ngram_frequency(
        30, needle, {"the", "a", "bir", "ve"}
    ) == reference.top_ngram_frequency(30, needle)


def test_overlaps_identical(chains):
    _, texts, reference, native = chains
    rng = random.Random(3)
    probes = []
    for _ in range(1500):
        words = rng.choice(texts).split(" ")
        length = rng.randint(1, len(words))
        start = rng.randint(0, len(words) - length)
        part = words[start : start + length]
        other = rng.choice(texts).split(" ")
        probes += [
            " ".join(part),
            " ".join(part + other[: rng.randint(0, len(other))]),
            " ".join(part).upper(),
            " ".join(rng.choice(WORDS) for _ in range(rng.randint(1, 12))),
        ]
    for order in (2, 3, 4):
        for probe in probes:
            assert native.overlaps_corpus(probe, max_order=order) == (
                reference.overlaps_corpus(probe, max_order=order)
            ), (probe, order)


def test_generation(chains):
    _, _, reference, native = chains
    outputs = [native.generate(None, rng_seed=seed) for seed in range(50)]
    # Walks that replay a training message are rejected, so some seeds
    # legitimately yield nothing on this small random corpus.
    outputs = [text for text in outputs if text]
    assert len(outputs) >= 10
    for text in outputs:
        # Each walk is checked at its own order; order 4 is the most lenient.
        assert not reference.overlaps_corpus(text, max_order=4)
    assert native.generate(None, rng_seed=7) == native.generate(None, rng_seed=7)
    seeded = [native.generate(["bir"], rng_seed=seed) for seed in range(20)]
    assert any(text and text.startswith("bir") for text in seeded)
    assert native.generate(["qqqqunknownqqqq"], rng_seed=1) is None


def test_chain_from_texts_matches_rows(chains):
    raw, texts, _, native = chains
    corpus = _native.Corpus()
    other = corpus.chain_from_texts(texts)
    assert len(other) == len(native)
    assert other.top_ngram_frequency(10) == native.top_ngram_frequency(10)


def test_order_limits():
    corpus = _native.Corpus()
    with pytest.raises(ValueError):
        corpus.chain_from_texts(["a b c"], min_order=0)
    with pytest.raises(ValueError):
        corpus.chain_from_texts(["a b c"], max_order=_native.MAX_ORDER_LIMIT + 1)
