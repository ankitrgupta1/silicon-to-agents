"""Datacenter power arithmetic: racks, facilities and tokens per joule.

A rack's draw is roughly its GPUs' power plus overhead (CPUs, switches,
network cards, fans and pumps). A facility's power budget, divided by the
rack power and by PUE (total facility power ÷ IT power, which counts cooling
and power conversion), sets how many racks it can run. Efficiency for
inference is tokens per joule (tokens per second per watt).
"""

from __future__ import annotations

import math


def rack_kw(gpus: int, watts_per_gpu: float, overhead_frac: float = 0.4) -> float:
    """Approximate rack power in kW: GPU power × (1 + overhead fraction)."""
    if gpus < 0 or watts_per_gpu < 0 or overhead_frac < 0:
        raise ValueError("inputs must be non-negative")
    return gpus * watts_per_gpu * (1 + overhead_frac) / 1000


def racks_supported(facility_mw: float, rack_kw_each: float, pue: float = 1.2) -> int:
    """Racks a facility can power, after cooling and conversion overhead (PUE)."""
    if facility_mw <= 0 or rack_kw_each <= 0 or pue < 1:
        raise ValueError("need positive power and PUE >= 1")
    return math.floor(facility_mw * 1000 / pue / rack_kw_each)


def tokens_per_joule(tokens_per_second: float, watts: float) -> float:
    """Inference energy efficiency: tokens per second per watt."""
    if tokens_per_second < 0 or watts <= 0:
        raise ValueError("bad inputs")
    return tokens_per_second / watts


def kwh_per_million_tokens(tokens_per_second: float, watts: float) -> float:
    """Energy to generate one million tokens, in kWh."""
    return 1e6 / tokens_per_joule(tokens_per_second, watts) / 3.6e6
