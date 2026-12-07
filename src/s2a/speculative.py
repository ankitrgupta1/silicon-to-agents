"""Speculative decoding: guess several tokens cheaply, check them in one pass.

A cheap proposer (a small draft model, extra heads such as Medusa/EAGLE, or
n-gram lookup) guesses the next k tokens. The target model runs those k
tokens through in one forward pass, which yields its own prediction at every
position. Guesses are kept up to the first disagreement, and the target's
own token is added at that point (or after the last guess, if all match).
So each pass produces between 1 and k + 1 tokens, and with greedy decoding
the output is exactly what the target alone would have written.

The win comes from decode being memory-bound: checking k + 1 positions reads
the weights once, about the same cost as producing one token.
"""

from __future__ import annotations

from typing import Sequence


def greedy_verify(draft: Sequence, target_preds: Sequence) -> list:
    """Tokens accepted in one verification pass (greedy decoding).

    `target_preds[i]` is the target model's choice for position i, i.e. what
    it predicts after the context plus draft[:i]. It must have
    len(draft) + 1 entries, the last being the "bonus" prediction after
    the whole draft.
    """
    if len(target_preds) != len(draft) + 1:
        raise ValueError("target_preds needs one more entry than draft")
    accepted = []
    for guess, pred in zip(draft, target_preds):
        if guess != pred:
            accepted.append(pred)  # the target's correction ends the round
            return accepted
        accepted.append(guess)
    accepted.append(target_preds[-1])  # every guess matched: free bonus token
    return accepted


def expected_tokens_per_pass(acceptance: float, k: int) -> float:
    """Expected tokens per target pass if each guess is accepted independently.

    With acceptance rate a and k guesses: (1 - a**(k+1)) / (1 - a), from
    Leviathan et al. (2023). Ranges from 1 (a = 0) to k + 1 (a = 1).
    """
    if not 0 <= acceptance <= 1:
        raise ValueError("acceptance must be in [0, 1]")
    if k < 0:
        raise ValueError("k must be non-negative")
    if acceptance == 1:
        return float(k + 1)
    return (1 - acceptance ** (k + 1)) / (1 - acceptance)


def speedup(acceptance: float, k: int, draft_cost: float) -> float:
    """Expected decode speedup over plain decoding.

    `draft_cost` is the time of one draft step relative to one target pass
    (e.g. 0.05 for a draft model ~20x cheaper). One round costs k draft steps
    plus one target pass and yields `expected_tokens_per_pass` tokens.
    Assumes the verification pass costs the same as a normal decode step,
    which holds only while decode is memory-bound (small batches).
    """
    if draft_cost < 0:
        raise ValueError("draft_cost must be non-negative")
    return expected_tokens_per_pass(acceptance, k) / (k * draft_cost + 1)


def best_k(acceptance: float, draft_cost: float, k_max: int = 16) -> int:
    """The number of guesses per round that maximizes `speedup`."""
    return max(range(k_max + 1), key=lambda k: speedup(acceptance, k, draft_cost))


def ngram_propose(tokens: Sequence, n: int = 3, k: int = 4) -> list:
    """Draft-free guesses: copy what followed the last n tokens earlier on.

    Finds the most recent earlier occurrence of the final n tokens and
    proposes the (up to) k tokens that came after it. Works well when output
    repeats input, as in code edits. Returns [] if there is no match.
    """
    if n <= 0 or k <= 0:
        raise ValueError("n and k must be positive")
    tokens = list(tokens)
    if len(tokens) <= n:
        return []
    tail = tokens[-n:]
    for start in range(len(tokens) - n - 1, -1, -1):
        if tokens[start:start + n] == tail:
            return tokens[start + n:start + n + k]
    return []
