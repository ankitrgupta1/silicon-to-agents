"""Memory bandwidth from first principles: wires × bits per second per wire.

Peak bandwidth = (number of data pins) × (gigabits per second per pin) / 8.
HBM gets its bandwidth from very many pins at a moderate rate; graphics
memory (GDDR) uses few pins at a high rate. Faster pins come from faster
switching and from signalling more than one bit per symbol (PAM3, PAM4).
"""

from __future__ import annotations

# Bits carried per symbol (per voltage change) for common signalling schemes.
BITS_PER_SYMBOL = {"nrz": 1.0, "pam3": 1.5, "pam4": 2.0}  # PAM3: 3 bits per 2 symbols


def bandwidth_bytes_per_s(pins: int, gbps_per_pin: float) -> float:
    """Peak bandwidth in bytes/s of `pins` data wires at `gbps_per_pin` Gb/s each."""
    if pins <= 0 or gbps_per_pin <= 0:
        raise ValueError("pins and rate must be positive")
    return pins * gbps_per_pin * 1e9 / 8


def hbm_bandwidth(stacks: int, bus_bits_per_stack: int, gbps_per_pin: float) -> float:
    """Peak bandwidth of a GPU with `stacks` HBM stacks."""
    if stacks <= 0:
        raise ValueError("stacks must be positive")
    return bandwidth_bytes_per_s(stacks * bus_bits_per_stack, gbps_per_pin)


def pins_needed(target_bytes_per_s: float, gbps_per_pin: float) -> int:
    """Data pins needed to reach a target bandwidth at a given per-pin rate."""
    if target_bytes_per_s <= 0 or gbps_per_pin <= 0:
        raise ValueError("target and rate must be positive")
    import math
    return math.ceil(target_bytes_per_s * 8 / (gbps_per_pin * 1e9))


def symbol_rate_gbaud(gbps_per_pin: float, signalling: str = "nrz") -> float:
    """How often the voltage must change (Gbaud) to carry `gbps_per_pin`."""
    if signalling not in BITS_PER_SYMBOL:
        raise ValueError(f"signalling must be one of {sorted(BITS_PER_SYMBOL)}")
    return gbps_per_pin / BITS_PER_SYMBOL[signalling]
