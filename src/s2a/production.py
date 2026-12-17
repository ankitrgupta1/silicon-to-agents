"""Production arithmetic: autoscaling, cold starts and failure planning.

A toy autoscaler (`simulate_autoscaling`) shows why cold starts and scale-down
delay matter. widgets/autoscaling.html runs the same algorithm in the browser.
"""

from __future__ import annotations

import math


def desired_replicas(total_metric: float, target_per_replica: float,
                     min_replicas: int = 1, max_replicas: int = 1_000) -> int:
    """Replicas wanted for a summed metric (e.g. waiting requests), KEDA AverageValue-style."""
    if target_per_replica <= 0:
        raise ValueError("target must be positive")
    return max(min_replicas, min(max_replicas, math.ceil(total_metric / target_per_replica)))


def cold_start_seconds(weights_gb: float, weights_gbps: float, image_gb: float = 10.0,
                       image_gbps: float = 1.0, provision_s: float = 120.0, engine_s: float = 60.0) -> dict:
    """Cold-start budget by stage: get a node, pull the image, load the weights, start the engine."""
    if min(weights_gbps, image_gbps) <= 0:
        raise ValueError("bandwidth must be positive")
    stages = {
        "provision": provision_s,
        "image": image_gb / image_gbps,
        "weights": weights_gb / weights_gbps,
        "engine": engine_s,
    }
    stages["total"] = sum(stages.values())
    return stages


def expected_failures(gpus: int, hours: float, gpu_hours_per_failure: float = 50_000) -> float:
    """Expected hardware interruptions; ~1 per 50,000 GPU-hours from Llama 3's training run."""
    return gpus * hours / gpu_hours_per_failure


def network_ms(time_zones: float, ms_per_zone: float = 5.0) -> float:
    """One-way network time by the book's rule of thumb: ~5 ms per time zone crossed."""
    return time_zones * ms_per_zone


def traffic_profile(peak: float = 150.0, night: float = 20.0, bursty: bool = False) -> list[float]:
    """Requests per minute over one day (1,440 minutes): quiet night, 9 a.m. rush, lunch peak.

    With ``bursty``, a 10-minute spike (x1.6) starts every 40 minutes between 10:00 and 18:00.
    """
    pts = [(0, night), (6, night), (8.75, night * 1.5), (9, peak * 0.8), (12, peak), (14, peak * 0.75),
           (17, peak * 0.7), (20, peak * 0.35), (24, night)]
    out = []
    for m in range(1440):
        h = m / 60
        for (h0, v0), (h1, v1) in zip(pts, pts[1:]):
            if h0 <= h <= h1:
                v = v0 + (v1 - v0) * (h - h0) / (h1 - h0)
                if bursty and 600 <= m < 1080 and (m - 600) % 40 < 10:
                    v *= 1.6
                out.append(round(v, 6))
                break
    return out


def simulate_autoscaling(traffic: list[float], capacity_per_replica: float = 10.0,
                         target_utilization: float = 0.7, cold_start_min: int = 8,
                         scale_down_delay_min: int = 10, min_replicas: int = 2,
                         max_replicas: int = 40) -> list[dict]:
    """Minute-by-minute toy autoscaler.

    Each minute: requests arrive and join the queue; ready replicas serve up to
    ``capacity_per_replica`` each; the autoscaler wants enough replicas to run
    at ``target_utilization`` for current arrivals plus the backlog. New
    replicas take ``cold_start_min`` minutes before they serve (and cost money
    meanwhile). Scale-down uses the highest wish over the last
    ``scale_down_delay_min`` minutes, like Kubernetes' stabilization window.
    """
    if capacity_per_replica <= 0 or not 0 < target_utilization <= 1:
        raise ValueError("bad inputs")
    ready, starting, queue, wishes, out = min_replicas, [], 0.0, [], []
    for t, demand in enumerate(traffic):
        ready += sum(1 for s in starting if s == t)
        starting = [s for s in starting if s > t]
        queue += demand
        served = min(queue, ready * capacity_per_replica)
        queue -= served
        want = math.ceil((demand + queue) / (capacity_per_replica * target_utilization))
        want = max(min_replicas, min(max_replicas, want))
        wishes.append(want)
        total = ready + len(starting)
        if want > total:
            starting += [t + cold_start_min] * (want - total)
        else:
            keep = max(wishes[-(scale_down_delay_min + 1):])
            if keep < total:
                ready = max(min_replicas, ready - (total - keep))
        wait = queue / (ready * capacity_per_replica) if ready else float("inf")
        out.append({"minute": t, "demand": demand, "served": served, "queue": round(queue, 6),
                    "ready": ready, "starting": len(starting), "wanted": want, "wait_min": round(wait, 6)})
    return out


def summarize(run: list[dict]) -> dict:
    """Replica-hours paid (ready + starting), worst queue, worst wait, and total request-minutes spent queued."""
    return {
        "queued_request_minutes": sum(r["queue"] for r in run),
        "replica_hours": sum(r["ready"] + r["starting"] for r in run) / 60,
        "max_queue": max(r["queue"] for r in run),
        "max_wait_min": max(r["wait_min"] for r in run),
    }
