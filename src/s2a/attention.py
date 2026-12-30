"""Scaled dot-product attention for one head, small enough to follow by hand.

``TOY`` is a seven-token example with 2-number queries and keys chosen so that "it" looks
for a noun. The attention page's picture and its interactive widget both use it. Real models
learn these vectors, and they have dozens of numbers each, not two.
"""

from __future__ import annotations

import numpy as np

from s2a.lm import softmax

TOY = {
    "tokens": ["The", "cat", "sat", "because", "it", "was", "tired"],
    # Read the two numbers as "how much a noun" and "how much an action or state".
    "Q": np.array([[0.2, 0.1], [0.3, 1.6], [2.0, 0.4], [0.4, 1.8], [2.6, 0.6], [1.8, 0.4], [2.4, 0.8]]),
    "K": np.array([[0.1, 0.0], [1.9, 0.2], [0.2, 1.7], [0.0, 0.5], [0.98, 0.1], [0.1, 0.9], [0.4, 1.6]]),
}


def attention_weights(Q, K, causal: bool = True, scale: bool = True) -> np.ndarray:
    """One row per query: how much of its attention goes to each key. Rows sum to 1."""
    Q, K = np.asarray(Q, float), np.asarray(K, float)
    scores = Q @ K.T
    if scale:
        scores = scores / np.sqrt(K.shape[-1])
    if causal:
        scores = np.where(np.triu(np.ones(scores.shape, dtype=bool), k=1), -np.inf, scores)
    return softmax(scores)


def attend(Q, K, V, causal: bool = True, scale: bool = True) -> np.ndarray:
    """Blend the values by the attention weights: (n, d_k), (n, d_k), (n, d_v) -> (n, d_v)."""
    return attention_weights(Q, K, causal, scale) @ np.asarray(V, float)
