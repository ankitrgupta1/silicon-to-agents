"""Sizing a model onto GPUs: how many does it need, and can it share one?

Weights take params × bytes per parameter. Add KV cache and leave headroom
(activations, CUDA context, fragmentation), and you get the number of GPUs
needed just to hold the model. Small models can instead share one GPU with
Multi-Instance GPU (MIG), which splits it into up to seven isolated slices.
"""

from __future__ import annotations

import math


def weights_bytes(params: float, bytes_per_param: float) -> float:
    if params <= 0 or bytes_per_param <= 0:
        raise ValueError("params and bytes_per_param must be positive")
    return params * bytes_per_param


def min_gpus(weight_bytes: float, kv_bytes: float, gpu_bytes: float, usable: float = 0.9) -> int:
    """Fewest GPUs whose usable memory holds the weights plus KV cache."""
    if gpu_bytes <= 0 or not 0 < usable <= 1 or weight_bytes < 0 or kv_bytes < 0:
        raise ValueError("bad sizes")
    return max(1, math.ceil((weight_bytes + kv_bytes) / (gpu_bytes * usable)))


def mig_copies(model_bytes: float, slice_bytes: float, slices: int = 7) -> int:
    """How many copies of a small model fit, one per MIG slice (0 if it doesn't fit a slice)."""
    if slice_bytes <= 0 or slices < 1 or model_bytes <= 0:
        raise ValueError("bad sizes")
    return slices if model_bytes <= slice_bytes else 0


def idle_fraction(model_bytes: float, gpu_bytes: float) -> float:
    """Share of a whole GPU's memory left unused by one small model."""
    if gpu_bytes <= 0 or model_bytes < 0:
        raise ValueError("bad sizes")
    return max(0.0, 1 - model_bytes / gpu_bytes)
