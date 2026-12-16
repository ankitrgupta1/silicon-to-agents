"""Splitting one model across GPUs, simulated in NumPy.

"GPUs" here are just list entries; the point is to check the arithmetic of
each split against the unsplit computation.

- **Tensor parallelism** (Megatron-LM): cut every layer's matrices into
  slices, one per GPU. In the MLP, the first matrices are split by columns
  and the last by rows, so each GPU runs the whole MLP on its own slice
  without talking, and only the final partial results need summing: one
  all-reduce per MLP, and one per attention block.
- **Pipeline parallelism**: give each GPU a contiguous group of layers and
  pass activations along, like a relay. One hand-off per stage boundary.
- **Expert parallelism**: in a mixture-of-experts layer, place different
  experts on different GPUs and send each token to the GPUs holding its
  chosen experts (an all-to-all).
"""

from __future__ import annotations

import numpy as np

from s2a.transformer import silu


def all_reduce(partials: list[np.ndarray]) -> np.ndarray:
    """Sum partial results from every GPU (each GPU would end up with this sum)."""
    return np.sum(partials, axis=0)


def split_mlp(w_gate: np.ndarray, w_up: np.ndarray, w_down: np.ndarray, n: int) -> list[dict]:
    """Megatron split of a SwiGLU MLP across n GPUs.

    w_gate and w_up are split by columns (each GPU gets some hidden units);
    w_down is split by rows to match, so each GPU's slice lines up with the
    hidden units it computed.
    """
    d_ff = w_up.shape[1]
    if d_ff % n:
        raise ValueError(f"d_ff ({d_ff}) must divide by {n} GPUs")
    cols = np.split(np.arange(d_ff), n)
    return [{"w_gate": w_gate[:, c], "w_up": w_up[:, c], "w_down": w_down[c, :]} for c in cols]


def tensor_parallel_mlp(x: np.ndarray, shards: list[dict]) -> tuple[np.ndarray, int]:
    """Run a split MLP. Returns (output, number of all-reduces needed)."""
    partials = [(silu(x @ s["w_gate"]) * (x @ s["w_up"])) @ s["w_down"] for s in shards]
    return all_reduce(partials), 1


def pipeline_stages(n_layers: int, n_stages: int) -> list[range]:
    """Assign contiguous layers to stages as evenly as possible."""
    if not 1 <= n_stages <= n_layers:
        raise ValueError("need between 1 and n_layers stages")
    bounds = np.linspace(0, n_layers, n_stages + 1).round().astype(int)
    return [range(a, b) for a, b in zip(bounds[:-1], bounds[1:])]


def pipeline_bubble_fraction(n_stages: int, n_microbatches: int) -> float:
    """Idle fraction of a simple (GPipe-style) pipeline: (p - 1) / (m + p - 1).

    With one request in flight, all but one stage wait. Keeping many
    micro-batches (or requests) in flight hides the bubble.
    """
    if n_stages < 1 or n_microbatches < 1:
        raise ValueError("need at least one stage and one micro-batch")
    return (n_stages - 1) / (n_microbatches + n_stages - 1)


def tp_all_reduces_per_token(n_layers: int) -> int:
    """All-reduces per forward pass with tensor parallelism: attention + MLP per layer."""
    return 2 * n_layers


def place_experts(n_experts: int, n_gpus: int) -> list[list[int]]:
    """Expert parallelism: spread experts round-robin over GPUs."""
    if n_gpus < 1:
        raise ValueError("need at least one GPU")
    return [list(range(g, n_experts, n_gpus)) for g in range(n_gpus)]


def tokens_per_gpu(expert_idx: np.ndarray, placement: list[list[int]]) -> list[int]:
    """How many token-expert assignments each GPU receives in the all-to-all."""
    owner = {e: g for g, experts in enumerate(placement) for e in experts}
    counts = [0] * len(placement)
    for e in np.asarray(expert_idx).ravel():
        counts[owner[int(e)]] += 1
    return counts
