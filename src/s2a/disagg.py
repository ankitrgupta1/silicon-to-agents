"""Disaggregated serving arithmetic: is shipping the KV cache worth it?

With disaggregation, a prefill engine processes the prompt, builds its KV
cache and first token, then copies the cache to a decode engine. That copy
is the new cost. Conditional disaggregation keeps a request on the decode
engine when its uncached prompt is short, because the transfer and queueing
outweigh the benefit.
"""

from __future__ import annotations

from s2a.kv_cache import ModelConfig, bytes_per_token


def kv_transfer_seconds(tokens: int, model: ModelConfig, link_bytes_per_s: float,
                        dtype: str = "bf16") -> float:
    """Time to copy `tokens` tokens of KV cache over a link."""
    if tokens < 0 or link_bytes_per_s <= 0:
        raise ValueError("tokens must be non-negative and bandwidth positive")
    return tokens * bytes_per_token(model, dtype) / link_bytes_per_s


def prefill_seconds(tokens: int, params: float, peak_flops: float, utilization: float = 0.5) -> float:
    """Rough compute-bound prefill time: about 2 FLOPs per parameter per token.

    `utilization` is the fraction of peak FLOPs actually achieved (MFU).
    Ignores attention's extra cost at long context.
    """
    if not 0 < utilization <= 1:
        raise ValueError("utilization must be in (0, 1]")
    if tokens < 0 or params <= 0 or peak_flops <= 0:
        raise ValueError("bad sizes")
    return 2 * params * tokens / (peak_flops * utilization)


def route(prompt_tokens: int, cached_tokens: int = 0, threshold: int = 1024) -> str:
    """Conditional disaggregation: 'local' prefill on the decode engine, or 'remote'.

    Only the uncached part of the prompt needs prefill. Short or mostly cached
    prompts stay local.
    """
    if prompt_tokens < 0 or not 0 <= cached_tokens <= prompt_tokens:
        raise ValueError("need 0 <= cached_tokens <= prompt_tokens")
    return "remote" if prompt_tokens - cached_tokens > threshold else "local"


def xpyd(prefill_engines: int, decode_engines: int) -> str:
    """Name a disaggregated layout, e.g. 5 prefill + 3 decode engines -> '5P3D'."""
    if prefill_engines < 1 or decode_engines < 1:
        raise ValueError("need at least one engine of each kind")
    return f"{prefill_engines}P{decode_engines}D"
