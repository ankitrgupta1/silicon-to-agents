"""KV-cache sizing.

During generation a transformer stores the key and value vectors of every
previous token, for every layer, so it doesn't recompute them. Per token:

    bytes = 2 (K and V) * layers * kv_heads * head_dim * bytes_per_element
"""

from __future__ import annotations

from dataclasses import dataclass

BYTES_PER_ELEMENT = {
    "fp32": 4,
    "bf16": 2,
    "fp16": 2,
    "fp8": 1,
    "int8": 1,
    "fp4": 0.5,
    "int4": 0.5,
}


@dataclass(frozen=True)
class ModelConfig:
    """The attention shape of a model, as far as the KV cache is concerned."""

    name: str
    layers: int
    kv_heads: int
    head_dim: int

    def __post_init__(self) -> None:
        for field in ("layers", "kv_heads", "head_dim"):
            if getattr(self, field) <= 0:
                raise ValueError(f"{field} must be positive")


# Llama 3 8B: 32 layers, 32 query heads, 8 KV heads (GQA), head_dim 128.
LLAMA3_8B = ModelConfig("llama-3-8b", layers=32, kv_heads=8, head_dim=128)


def bytes_per_token(model: ModelConfig, dtype: str = "bf16") -> float:
    """KV-cache bytes needed to store one token across all layers."""
    try:
        size = BYTES_PER_ELEMENT[dtype]
    except KeyError:
        raise ValueError(
            f"unknown dtype {dtype!r}; choose from {sorted(BYTES_PER_ELEMENT)}"
        ) from None
    return 2 * model.layers * model.kv_heads * model.head_dim * size


def kv_cache_bytes(
    model: ModelConfig,
    seq_len: int,
    batch_size: int = 1,
    dtype: str = "bf16",
) -> float:
    """Total KV-cache bytes for `batch_size` sequences of `seq_len` tokens."""
    if seq_len < 0 or batch_size < 0:
        raise ValueError("seq_len and batch_size must be non-negative")
    return bytes_per_token(model, dtype) * seq_len * batch_size


def max_tokens_in_memory(
    model: ModelConfig, memory_bytes: float, dtype: str = "bf16"
) -> int:
    """How many tokens (summed over all sequences) fit in `memory_bytes`."""
    return int(memory_bytes // bytes_per_token(model, dtype))


def human_bytes(n: float) -> str:
    """Format a byte count with binary units, e.g. 1.0 GiB."""
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(n) < 1024 or unit == "TiB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{n:.0f} B"
        n /= 1024
    raise AssertionError("unreachable")


def pick_replica(prompt_tokens: int, cached: dict[str, int], queued: dict[str, int],
                 max_queue: int = 3) -> tuple[str, int]:
    """Cache-aware routing: the replica holding the longest matching prefix, unless it is swamped.

    `cached[r]` is how many of the prompt's leading tokens replica r already holds; `queued[r]` is
    how many requests wait there. Replicas with `max_queue` or more waiting are skipped (recomputing
    elsewhere beats queueing); ties go to the shorter queue. Returns (replica, tokens left to prefill).
    A simple rule: it counts waiting requests, not their cost. A few short requests ahead can still
    beat a long recompute, so real routers often compare estimated waits instead.
    """
    if prompt_tokens < 0 or not cached:
        raise ValueError("need a prompt and at least one replica")
    ok = [r for r in cached if queued.get(r, 0) < max_queue] or list(cached)
    best = max(ok, key=lambda r: (min(cached[r], prompt_tokens), -queued.get(r, 0)))
    return best, prompt_tokens - min(cached[best], prompt_tokens)
