"""Serving-engine mechanics: paged KV memory, chunked prefill, latency percentiles.

- PagedAttention (vLLM) allocates the KV cache in fixed-size blocks as a
  sequence grows, instead of reserving space for the longest possible output
  up front. Waste drops from "everything not yet used" to "the unused tail of
  the last block".
- Chunked prefill splits a long prompt into chunks processed alongside other
  sequences' decode steps, so one big prompt doesn't stall everyone.
- Load tests report percentiles (p50, p99), not just averages.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def reserved_tokens(seq_lens: Sequence[int], max_len: int) -> int:
    """KV slots used when every sequence reserves `max_len` tokens up front."""
    if any(n < 0 or n > max_len for n in seq_lens):
        raise ValueError("each sequence length must be in [0, max_len]")
    return len(seq_lens) * max_len


def paged_tokens(seq_lens: Sequence[int], block_size: int = 16) -> int:
    """KV slots used when each sequence gets just enough fixed-size blocks."""
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    return sum(math.ceil(n / block_size) * block_size for n in seq_lens)


def waste_fraction(used_slots: int, seq_lens: Sequence[int]) -> float:
    """Share of allocated KV slots holding no token."""
    if used_slots <= 0:
        return 0.0
    return 1 - sum(seq_lens) / used_slots


def chunked_prefill_steps(prompt_tokens: int, chunk: int) -> int:
    """Engine steps needed to prefill a prompt in chunks of `chunk` tokens."""
    if prompt_tokens < 0 or chunk <= 0:
        raise ValueError("need prompt_tokens >= 0 and chunk > 0")
    return math.ceil(prompt_tokens / chunk)


def latency_percentiles(latencies: Sequence[float], ps: Sequence[float] = (50, 90, 99)) -> dict:
    """Percentiles of a list of request latencies, e.g. {50: ..., 99: ...}."""
    if len(latencies) == 0:
        raise ValueError("need at least one latency")
    values = np.percentile(np.asarray(latencies, dtype=float), ps)
    return {p: float(v) for p, v in zip(ps, values)}
