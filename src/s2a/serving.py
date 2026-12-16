"""Serving-engine mechanics: paged KV memory, chunked prefill, latency percentiles.

- PagedAttention (vLLM) allocates the KV cache in fixed-size blocks as a
  sequence grows, instead of reserving space for the longest possible output
  up front. Waste drops from "everything not yet used" to "the unused tail of
  the last block".
- Chunked prefill splits a long prompt into chunks processed alongside other
  sequences' decode steps, so one big prompt doesn't stall everyone.
- Load tests report percentiles (p50, p99), not just averages.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def reserved_tokens(seq_lens: Sequence[int], max_len: int) -> int:
    """KV slots used when every sequence reserves `max_len` tokens up front."""
    if any(n < 0 or n > max_len for n in seq_lens):
        raise ValueError("each sequence length must be in [0, max_len]")
    return len(seq_lens) * max_len


def paged_tokens(seq_lens: Sequence[int], block_size: int = 16) -> int:
    """KV slots used when each sequence gets just enough fixed-size blocks."""
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    return sum(math.ceil(n / block_size) * block_size for n in seq_lens)


def waste_fraction(used_slots: int, seq_lens: Sequence[int]) -> float:
    """Share of allocated KV slots holding no token."""
    if used_slots <= 0:
        return 0.0
    return 1 - sum(seq_lens) / used_slots


def chunked_prefill_steps(prompt_tokens: int, chunk: int) -> int:
    """Engine steps needed to prefill a prompt in chunks of `chunk` tokens."""
    if prompt_tokens < 0 or chunk <= 0:
        raise ValueError("need prompt_tokens >= 0 and chunk > 0")
    return math.ceil(prompt_tokens / chunk)


def latency_percentiles(latencies: Sequence[float], ps: Sequence[float] = (50, 90, 99)) -> dict:
    """Percentiles of a list of request latencies, e.g. {50: ..., 99: ...}."""
    if len(latencies) == 0:
        raise ValueError("need at least one latency")
    values = np.percentile(np.asarray(latencies, dtype=float), ps)
    return {p: float(v) for p, v in zip(ps, values)}


# --------------------------------------------------------------------------
# Continuous batching with chunked prefill: a toy version of an engine's
# scheduler loop (vLLM-style). Each step has two caps: at most `max_seqs`
# requests in the batch and at most `max_tokens` tokens processed. Running
# requests go first (one token each in decode, or their next prompt chunk);
# then waiting requests are admitted while both caps (and KV room) allow.
# A request whose prefill completes in a step emits its first token in that
# step. widgets/continuous-batching.html mirrors this function exactly.
# --------------------------------------------------------------------------


def simulate_batching(requests, max_seqs: int = 32, max_tokens: int = 8192,
                      kv_capacity: int | None = None, max_steps: int = 10_000) -> list[dict]:
    """Step-by-step continuous batching with chunked prefill.

    `requests` is a list of dicts with keys ``id``, ``arrival`` (step it joins
    the queue), ``prompt`` (prompt tokens) and ``output`` (tokens to generate).
    Returns one record per step: what each request did (``("prefill", n)`` or
    ``("decode", 1)``), who was admitted and who finished, queue length and
    tokens used.
    """
    if max_seqs <= 0 or max_tokens <= 0:
        raise ValueError("caps must be positive")
    reqs = [dict(r, done_prompt=0, generated=0) for r in sorted(requests, key=lambda r: r["arrival"])]
    waiting, running, steps = [], [], []
    pending = list(reqs)
    for step in range(max_steps):
        while pending and pending[0]["arrival"] <= step:
            waiting.append(pending.pop(0))
        if not (waiting or running or pending):
            break
        budget, work, admitted = max_tokens, [], []
        for r in running:
            if budget == 0:
                break
            left = r["prompt"] - r["done_prompt"]
            n = min(left, budget) if left > 0 else 1
            work.append((r, "prefill" if left > 0 else "decode", n))
            budget -= n
        kv_used = sum(r["done_prompt"] + r["generated"] for r in running)
        while waiting and len(running) < max_seqs and budget > 0:
            r = waiting[0]
            if kv_capacity is not None and kv_used + r["prompt"] + r["output"] > kv_capacity:
                break
            waiting.pop(0)
            running.append(r)
            admitted.append(r["id"])
            kv_used += r["prompt"] + r["output"]
            n = min(r["prompt"], budget)
            work.append((r, "prefill", n))
            budget -= n
        finished = []
        for r, kind, n in work:
            if kind == "prefill":
                r["done_prompt"] += n
                if r["done_prompt"] == r["prompt"]:
                    r["generated"] += 1          # prefill's last chunk yields the first token
            else:
                r["generated"] += 1
            if r["done_prompt"] == r["prompt"] and r["generated"] >= r["output"]:
                finished.append(r["id"])
        running = [r for r in running if r["id"] not in finished]
        steps.append({
            "step": step,
            "work": [(r["id"], kind, n) for r, kind, n in work],
            "admitted": admitted,
            "finished": finished,
            "queue": len(waiting),
            "running": len(running) + len(finished),
            "tokens": max_tokens - budget,
        })
    return steps


def first_token_step(steps: list[dict], req_id) -> int | None:
    """Step at which a request's prefill completed, i.e. its first token appeared."""
    last = None
    for s in steps:
        if any(rid == req_id and kind == "prefill" for rid, kind, _ in s["work"]):
            last = s["step"]
    return last


def session_scenario(your_prompt: int = 30_000, your_output: int = 40) -> list[dict]:
    """The worked example: 30 users already being answered, then your long prompt, then a few more."""
    reqs = [{"id": f"u{i + 1}", "arrival": 0, "prompt": 200, "output": 8 + (i * 7) % 50} for i in range(30)]
    reqs.append({"id": "you", "arrival": 1, "prompt": your_prompt, "output": your_output})
    reqs += [{"id": f"n{j + 1}", "arrival": 3 + 2 * j, "prompt": 300 + 100 * (j % 4), "output": 10 + (j * 5) % 30}
             for j in range(10)]
    return reqs
