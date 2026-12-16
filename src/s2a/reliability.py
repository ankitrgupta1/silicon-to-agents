"""Reliability at scale: how often big clusters are interrupted, and how to plan for it.

Rates scale with the number of parts: a per-GPU failure rate that is tiny
for one card means interruptions every few hours across tens of thousands.
Serving survives failures with spare replicas and headroom; training with
checkpoints, whose interval trades lost work against checkpoint overhead.
"""

from __future__ import annotations

import math


def interruptions_per_day(gpus: int, per_gpu_per_day: float) -> float:
    if gpus < 0 or per_gpu_per_day < 0:
        raise ValueError("bad inputs")
    return gpus * per_gpu_per_day


def hours_between(gpus: int, per_gpu_per_day: float) -> float:
    rate = interruptions_per_day(gpus, per_gpu_per_day)
    return math.inf if rate == 0 else 24 / rate


def max_safe_utilization(replicas: int, failures_tolerated: int = 1) -> float:
    """Highest load per replica so the survivors can absorb `failures_tolerated` losses."""
    if replicas < 1 or not 0 <= failures_tolerated < replicas:
        raise ValueError("need 0 <= failures_tolerated < replicas")
    return (replicas - failures_tolerated) / replicas


def lost_fraction(checkpoint_minutes: float, restart_minutes: float, mtbi_minutes: float) -> float:
    """Approximate share of time lost per interruption: half an interval of redone work plus restart."""
    if min(checkpoint_minutes, restart_minutes) < 0 or mtbi_minutes <= 0:
        raise ValueError("bad inputs")
    return min(1.0, (checkpoint_minutes / 2 + restart_minutes) / mtbi_minutes)


def young_interval_minutes(checkpoint_cost_minutes: float, mtbi_minutes: float) -> float:
    """Young's approximation for the best checkpoint interval: sqrt(2 · cost · MTBI)."""
    if checkpoint_cost_minutes <= 0 or mtbi_minutes <= 0:
        raise ValueError("bad inputs")
    return math.sqrt(2 * checkpoint_cost_minutes * mtbi_minutes)
