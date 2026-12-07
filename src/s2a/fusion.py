"""Why kernel fusion and CUDA graphs matter, in simple arithmetic.

A kernel reads its inputs from GPU memory and writes its outputs back. A
chain of k elementwise kernels over n values therefore moves about 2·k·n
values; fused into one kernel it moves 2·n (one read, one write), with the
same result. For memory-bound work, time follows bytes moved.

Each kernel launch from the CPU also costs a few microseconds. A decode step
can launch thousands of small kernels, so launch overhead can be a large
share of the step. A CUDA graph records the sequence once and replays it
with a single launch.
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np


def run_unfused(x: np.ndarray, ops: Sequence[Callable[[np.ndarray], np.ndarray]]) -> tuple[np.ndarray, int]:
    """Apply ops one 'kernel' at a time. Returns (result, values moved to/from memory)."""
    moved = 0
    for op in ops:
        moved += x.size        # read the input
        x = op(x)
        moved += x.size        # write the output
    return x, moved


def run_fused(x: np.ndarray, ops: Sequence[Callable[[np.ndarray], np.ndarray]]) -> tuple[np.ndarray, int]:
    """Apply all ops in one 'kernel': read once, keep intermediates on chip, write once."""
    moved = x.size
    for op in ops:
        x = op(x)
    return x, moved + x.size


def elementwise_chain_bytes(n: int, k: int, bytes_per_value: float = 2, fused: bool = False) -> float:
    """Memory traffic of k elementwise kernels over n values."""
    if n < 0 or k < 1:
        raise ValueError("need n >= 0 and k >= 1")
    return 2 * n * bytes_per_value * (1 if fused else k)


def launch_overhead_seconds(kernels: int, launch_us: float = 5.0, graphs: bool = False) -> float:
    """CPU launch overhead for one step: per kernel, or a single launch with a CUDA graph."""
    if kernels < 0 or launch_us < 0:
        raise ValueError("counts and times must be non-negative")
    return (1 if graphs and kernels else kernels) * launch_us * 1e-6
