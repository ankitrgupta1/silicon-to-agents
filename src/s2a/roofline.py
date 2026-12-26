"""Roofline arithmetic: is a step limited by compute or by memory bandwidth?

A GPU can do `peak_flops` operations per second and move `bandwidth` bytes per
second. Their ratio, the ops:byte ratio, is how much math a kernel must do per
byte it reads just to keep the compute units busy. A kernel's own ratio of
work to traffic is its arithmetic intensity. Below the hardware ratio it is
memory-bound; above it, compute-bound.

The useful case for inference is a linear layer (a weight matrix) applied to
a batch of tokens. Its weights are read once per step whatever the batch
size, so intensity grows roughly with the number of tokens in the step:

- decode with one sequence: ~1 FLOP per byte, so heavily memory-bound;
- prefill of a long prompt, or decode with a big batch: hundreds or
  thousands of FLOPs per byte, so compute-bound.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Accelerator:
    """Peak dense throughput and memory bandwidth of one accelerator."""

    name: str
    peak_flops: float  # FLOP/s at the precision you care about
    bandwidth: float  # bytes/s of main memory (HBM)

    def __post_init__(self) -> None:
        if self.peak_flops <= 0 or self.bandwidth <= 0:
            raise ValueError("peak_flops and bandwidth must be positive")

    @property
    def ops_per_byte(self) -> float:
        """FLOPs the chip can do in the time it takes to move one byte."""
        return self.peak_flops / self.bandwidth


# NVIDIA H100 SXM from NVIDIA's H100 product page (checked 2026-12): BF16 tensor
# cores are listed at 1,979 TFLOP/s *with* 2:4 sparsity, so ~989 TFLOP/s dense,
# and HBM3 bandwidth is 3.35 TB/s.
H100_SXM_BF16 = Accelerator("h100-sxm-bf16", peak_flops=989e12, bandwidth=3.35e12)


def attainable_flops(intensity: float, acc: Accelerator) -> float:
    """The roofline: performance is capped by compute or by bandwidth × intensity."""
    if intensity <= 0:
        raise ValueError("intensity must be positive")
    return min(acc.peak_flops, intensity * acc.bandwidth)


def is_memory_bound(intensity: float, acc: Accelerator) -> bool:
    return intensity < acc.ops_per_byte


def linear_layer_intensity(tokens: int, d_in: int, d_out: int, bytes_per_element: float = 2) -> float:
    """Arithmetic intensity of `tokens` vectors times a d_in × d_out weight matrix.

    FLOPs: 2 · tokens · d_in · d_out (one multiply and one add per weight per token).
    Bytes: read the weights once, read the inputs, write the outputs.
    """
    if min(tokens, d_in, d_out) <= 0 or bytes_per_element <= 0:
        raise ValueError("sizes must be positive")
    flops = 2 * tokens * d_in * d_out
    traffic = bytes_per_element * (d_in * d_out + tokens * d_in + tokens * d_out)
    return flops / traffic


def decode_step_lower_bound(weight_bytes: float, kv_cache_bytes: float, acc: Accelerator) -> float:
    """Seconds per decode step if it were limited only by reading memory.

    Every step reads all the weights once (shared by the batch) plus every
    sequence's KV cache. Real steps are slower; this is the floor.
    """
    if weight_bytes < 0 or kv_cache_bytes < 0:
        raise ValueError("byte counts must be non-negative")
    return (weight_bytes + kv_cache_bytes) / acc.bandwidth


def max_tokens_per_second(weight_bytes: float, kv_cache_bytes: float, batch_size: int, acc: Accelerator) -> float:
    """Upper bound on total decode throughput (all users) from the memory floor."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    return batch_size / decode_step_lower_bound(weight_bytes, kv_cache_bytes, acc)


def prefill_lower_bound(params: float, tokens: int, acc: Accelerator, bytes_per_param: float = 2) -> float:
    """Fastest possible prefill: the slower of the maths and one read of the weights.

    About 2 FLOPs per parameter per token at the chip's peak rate; but the weights must be read at
    least once, so a short prompt is limited by memory (an 8B model in BF16 on an H100: ~4.8 ms
    whatever the length, until ~300 tokens). Attention's own FLOPs are left out: a lower bound.
    """
    if params < 0 or tokens < 0:
        raise ValueError("params and tokens must be non-negative")
    return max(2 * params * tokens / acc.peak_flops, params * bytes_per_param / acc.bandwidth)
