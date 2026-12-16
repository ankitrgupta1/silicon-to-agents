import pytest

from s2a.speculative import (
    best_k,
    expected_tokens_per_pass,
    greedy_verify,
    ngram_propose,
    speedup,
)


def test_cat_sat_on_example():
    # Context "The cat sat on"; draft guesses four tokens.
    draft = ["the", "mat", "and", "purred"]
    # What the target would pick after: on, the, mat, while, ...
    target = ["the", "mat", "while", "it", "slept"]
    assert greedy_verify(draft, target) == ["the", "mat", "while"]


def test_all_accepted_gets_bonus_token():
    assert greedy_verify(["a", "b"], ["a", "b", "c"]) == ["a", "b", "c"]


def test_first_guess_wrong_still_gives_one_token():
    assert greedy_verify(["x", "y"], ["a", "b", "c"]) == ["a"]


def test_verify_needs_bonus_prediction():
    with pytest.raises(ValueError):
        greedy_verify(["a"], ["a"])


def test_expected_tokens_limits():
    assert expected_tokens_per_pass(0.0, 4) == 1
    assert expected_tokens_per_pass(1.0, 4) == 5
    assert expected_tokens_per_pass(0.8, 4) == pytest.approx(1 + 0.8 + 0.64 + 0.512 + 0.4096)


def test_speedup_falls_with_expensive_drafts():
    assert speedup(0.8, 4, 0.0) > speedup(0.8, 4, 0.1) > speedup(0.8, 4, 0.5)
    assert speedup(0.0, 4, 0.1) < 1  # bad guesser: pure overhead


def test_better_guesser_wants_longer_drafts():
    assert best_k(0.9, 0.05) > best_k(0.6, 0.05)
    assert best_k(0.1, 0.5) == 0


def test_ngram_copies_repeated_code():
    tokens = "def f ( x ) : return x + 1 \n # edited \n def f ( x ) :".split(" ")
    assert ngram_propose(tokens, n=3, k=3) == ["return", "x", "+"]


def test_ngram_no_match():
    assert ngram_propose(["a", "b", "c", "d"], n=2) == []
