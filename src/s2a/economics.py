"""Inference economics: cost per token, utilization, API vs self-hosting, latency budgets.

Cost per million tokens = hourly price ÷ (millions of tokens actually served
per hour). A GPU you pay for but don't keep busy serves nothing, so divide
its capacity by utilization. Self-hosting has a fixed monthly cost, an API a
per-token one; the break-even is where they meet.
"""

from __future__ import annotations


def cost_per_million(hourly_usd: float, tokens_per_hour: float, utilization: float = 1.0) -> float:
    """Dollars per million tokens served."""
    if hourly_usd < 0 or tokens_per_hour <= 0 or not 0 < utilization <= 1:
        raise ValueError("bad inputs")
    return hourly_usd / (tokens_per_hour * utilization / 1e6)


def cheaper(options: dict[str, tuple[float, float, float]]) -> str:
    """Name of the cheapest option; values are (hourly_usd, tokens_per_hour, utilization)."""
    return min(options, key=lambda k: cost_per_million(*options[k]))


def api_monthly(tokens_per_month: float, usd_per_million: float) -> float:
    return tokens_per_month / 1e6 * usd_per_million


def self_host_monthly(gpus: int, hourly_usd: float, hours: float = 730) -> float:
    """Reserved GPUs cost money every hour, busy or not."""
    return gpus * hourly_usd * hours


def breakeven_tokens_per_month(gpus: int, hourly_usd: float, usd_per_million_api: float,
                               hours: float = 730) -> float:
    """Monthly volume above which self-hosting (if it has the capacity) beats the API."""
    if usd_per_million_api <= 0:
        raise ValueError("API price must be positive")
    return self_host_monthly(gpus, hourly_usd, hours) / usd_per_million_api * 1e6


def end_to_end_seconds(stages: dict[str, float]) -> float:
    """What the user feels: the sum of every stage (network, queue, model, tools …)."""
    if any(v < 0 for v in stages.values()):
        raise ValueError("stage times must be non-negative")
    return sum(stages.values())


def agent_latency(steps: int, ttft: float, output_tokens: int, tokens_per_s: float,
                  tool_seconds: float = 0.0) -> float:
    """Latency of an agent that makes `steps` model calls in a row, each followed by a tool."""
    if steps < 1 or tokens_per_s <= 0:
        raise ValueError("bad inputs")
    per_call = ttft + output_tokens / tokens_per_s
    return steps * per_call + (steps - 1) * tool_seconds


def error_budget(slo_target: float, requests: int) -> float:
    """Requests allowed to miss the SLO. A 99% target over 1M requests allows 10,000 misses."""
    if not 0 < slo_target <= 1 or requests < 0:
        raise ValueError("bad inputs")
    return (1 - slo_target) * requests


def slo_attainment(latencies: list[float], threshold: float) -> float:
    """Share of requests that met the latency threshold."""
    if not latencies:
        raise ValueError("no requests")
    return sum(1 for x in latencies if x <= threshold) / len(latencies)


def goodput(latencies: list[float], threshold: float, seconds: float) -> float:
    """Requests per second that met the SLO. Throughput counts every request; goodput only the good ones."""
    if seconds <= 0:
        raise ValueError("duration must be positive")
    return sum(1 for x in latencies if x <= threshold) / seconds
