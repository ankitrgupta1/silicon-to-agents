"""Quantization: storing numbers in fewer bits, with scale factors.

Two ideas carry most of it:

1. **The grid.** A format with b bits has at most 2**b values. Integer
   formats space them evenly, like marks on a ruler. Floating-point formats
   (FP8, FP4) space them finely near zero and coarsely far away, so they
   handle the rare large values (outliers) without crushing the small ones.
2. **The scale.** Before rounding, divide a group of numbers by a scale so
   the group's largest magnitude lands on the format's largest value. Smaller
   groups (blocks) get scales that fit their own range. NVFP4 uses blocks of
   16, the OCP MX formats blocks of 32.

This module simulates quantization ("fake quant"): it rounds onto the grid
and multiplies back, so you can measure the error in ordinary floats.
Real formats store the scales in low precision too (FP8 E4M3 for NVFP4,
power-of-two E8M0 for MX); here scales stay in full precision.
"""

from __future__ import annotations

import numpy as np


def minifloat_values(exp_bits: int, man_bits: int, bias: int | None = None,
                     max_value: float | None = None) -> np.ndarray:
    """All non-negative finite values of a small float format, sorted.

    Includes subnormals. No codes are reserved for inf or NaN unless you cap
    the range with `max_value` (OCP FP8 E4M3 reserves its top code for NaN,
    giving a maximum of 448).
    """
    if exp_bits < 1 or man_bits < 0:
        raise ValueError("need at least one exponent bit")
    if bias is None:
        bias = 2 ** (exp_bits - 1) - 1
    values = set()
    for e in range(2**exp_bits):
        for m in range(2**man_bits):
            frac = m / 2**man_bits
            if e == 0:  # subnormal
                v = frac * 2.0 ** (1 - bias)
            else:
                v = (1 + frac) * 2.0 ** (e - bias)
            if max_value is None or v <= max_value:
                values.add(v)
    return np.array(sorted(values))


def symmetric_grid(values: np.ndarray) -> np.ndarray:
    """Mirror non-negative grid values to include the negatives."""
    pos = np.asarray(values, dtype=float)
    return np.unique(np.concatenate([-pos, pos]))


FP4_E2M1 = symmetric_grid(minifloat_values(2, 1))          # ±{0, .5, 1, 1.5, 2, 3, 4, 6}
FP8_E4M3 = symmetric_grid(minifloat_values(4, 3, max_value=448.0))
FP8_E5M2 = symmetric_grid(minifloat_values(5, 2, max_value=57344.0))


def int_grid(bits: int) -> np.ndarray:
    """Symmetric signed integer grid, e.g. -127..127 for 8 bits."""
    if bits < 2:
        raise ValueError("bits must be at least 2")
    qmax = 2 ** (bits - 1) - 1
    return np.arange(-qmax, qmax + 1, dtype=float)


def round_to_grid(x: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Round each value to the nearest grid point (values beyond the ends clip)."""
    x = np.asarray(x, dtype=float)
    grid = np.asarray(grid, dtype=float)
    idx = np.clip(np.searchsorted(grid, x), 1, len(grid) - 1)
    lo, hi = grid[idx - 1], grid[idx]
    return np.where(np.abs(x - lo) <= np.abs(hi - x), lo, hi)


def fake_quantize(x: np.ndarray, grid: np.ndarray, block_size: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Quantize then dequantize `x` along its last axis.

    Each block of `block_size` consecutive values (or the whole last axis if
    None) gets one scale: its largest magnitude divided by the grid's largest
    value. Returns (dequantized values, scales).
    """
    x = np.asarray(x, dtype=float)
    n = x.shape[-1]
    size = n if block_size is None else block_size
    if size <= 0 or n % size:
        raise ValueError(f"last axis ({n}) must divide into blocks of {size}")
    blocks = x.reshape(*x.shape[:-1], n // size, size)
    amax = np.abs(blocks).max(axis=-1, keepdims=True)
    scale = np.where(amax > 0, amax / np.max(np.abs(grid)), 1.0)
    deq = round_to_grid(blocks / scale, grid) * scale
    return deq.reshape(x.shape), scale.squeeze(-1)


def mse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean((np.asarray(a, dtype=float) - np.asarray(b, dtype=float)) ** 2))


def bits_per_value(value_bits: float, block_size: int | None = None, scale_bits: float = 8) -> float:
    """Average storage per value, counting one scale per block.

    NVFP4: 4 + 8/16 = 4.5 bits. MXFP4: 4 + 8/32 = 4.25 bits.
    """
    if block_size is None:
        return float(value_bits)
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    return value_bits + scale_bits / block_size


def weight_bytes(params: float, value_bits: float, block_size: int | None = None, scale_bits: float = 8) -> float:
    """Bytes to store `params` weights in a format."""
    return params * bits_per_value(value_bits, block_size, scale_bits) / 8
