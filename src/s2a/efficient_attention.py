"""How much work and memory different attention designs need as the context grows.

Teaching arithmetic for sliding-window, linear, compressed and multi-latent
attention, and for hybrids that mix them with a few full-attention layers.
"""

from __future__ import annotations

import math


def attention_pairs(n: int, window: int | None = None) -> int:
    """Query-key comparisons for causal attention over ``n`` tokens (each token sees itself too)."""
    if n < 0 or (window is not None and window <= 0):
        raise ValueError("bad inputs")
    if window is None or window >= n:
        return n * (n + 1) // 2
    return window * (window + 1) // 2 + (n - window) * window


def cached_entries(n: int, kind: str, window: int = 4096, block: int = 64) -> int:
    """KV-cache entries one layer keeps after ``n`` tokens.

    full: every token. window: only the last ``window``. linear: none (a fixed-size
    state instead). compressed: the recent window exactly, plus one entry per
    ``block`` older tokens.
    """
    if kind == "full":
        return n
    if kind == "window":
        return min(n, window)
    if kind == "linear":
        return 0
    if kind == "compressed":
        return min(n, window) + math.ceil(max(0, n - window) / block)
    raise ValueError(f"unknown kind {kind!r}")


def hybrid_kv_bytes(n: int, layers: int, full_every: int, local: str, bytes_per_entry: float,
                    window: int = 4096, block: int = 64, state_bytes: float = 0.0) -> float:
    """KV memory for one sequence when one layer in every ``full_every`` is full attention.

    ``full_every=1`` means all layers are full attention. The rest use ``local``
    (``window``, ``linear`` or ``compressed``); linear layers add a fixed ``state_bytes`` each.
    """
    if full_every < 1 or layers < 1:
        raise ValueError("bad inputs")
    n_full = layers // full_every if full_every > 1 else layers
    n_local = layers - n_full
    total = n_full * cached_entries(n, "full") * bytes_per_entry
    total += n_local * cached_entries(n, local, window, block) * bytes_per_entry
    if local == "linear":
        total += n_local * state_bytes
    return total


def mla_ratio(kv_heads: int, head_dim: int, latent_dim: int, rope_dim: int = 0) -> float:
    """How many times smaller an MLA cache entry is than storing full K and V for every head."""
    if min(kv_heads, head_dim, latent_dim) <= 0:
        raise ValueError("bad inputs")
    return (2 * kv_heads * head_dim) / (latent_dim + rope_dim)


def compressed_pairs(n: int, window: int = 4096, block: int = 64) -> int:
    """Comparisons for compressed attention: the window, plus one per summary of older blocks."""
    if n < 0 or window <= 0 or block <= 0:
        raise ValueError("bad inputs")
    m = max(0, n - window)
    q, r = divmod(m, block)
    return attention_pairs(n, window) + block * q * (q + 1) // 2 + r * (q + 1)
