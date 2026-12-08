"""Mixture-of-Experts (MoE) layer in NumPy.

An MoE layer replaces a transformer block's single MLP with N smaller MLPs
("experts") of identical shape plus a router. For each token the router (one
linear layer) scores every expert, keeps the top k, and the layer's output is
the router-weighted sum of just those k experts' outputs. The other experts
do no work for that token. Attention is unchanged and shared by all tokens.

Total parameters grow with N; compute per token grows only with k.
"""

from __future__ import annotations

import numpy as np

from s2a.transformer import swiglu


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    z = x - x.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def top_k_route(router_logits: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Pick k experts per token and their mixing weights.

    router_logits: (tokens, n_experts). Returns (indices, weights), each
    (tokens, k); weights are a softmax over the chosen k logits.
    """
    n = router_logits.shape[-1]
    if not 1 <= k <= n:
        raise ValueError(f"k must be between 1 and {n}")
    idx = np.argsort(-router_logits, axis=-1)[:, :k]
    chosen = np.take_along_axis(router_logits, idx, axis=-1)
    return idx, softmax(chosen)


def init_moe(d_model: int, d_ff: int, n_experts: int, rng: np.random.Generator | None = None) -> dict:
    """Random weights: a router and n_experts SwiGLU experts of the same shape."""
    rng = rng or np.random.default_rng(0)
    s_in, s_ff = d_model**-0.5, d_ff**-0.5
    return {
        "router": rng.normal(0, s_in, (d_model, n_experts)),
        "experts": [
            {
                "w_gate": rng.normal(0, s_in, (d_model, d_ff)),
                "w_up": rng.normal(0, s_in, (d_model, d_ff)),
                "w_down": rng.normal(0, s_ff, (d_ff, d_model)),
            }
            for _ in range(n_experts)
        ],
    }


def moe_forward(x: np.ndarray, params: dict, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Apply the MoE layer to x of shape (tokens, d_model).

    Returns (output, expert indices chosen per token).
    """
    idx, weights = top_k_route(x @ params["router"], k)
    out = np.zeros_like(x)
    for e, expert in enumerate(params["experts"]):
        tokens, slot = np.nonzero(idx == e)  # which tokens picked this expert
        if len(tokens):
            y = swiglu(x[tokens], expert["w_gate"], expert["w_up"], expert["w_down"])
            out[tokens] += weights[tokens, slot][:, None] * y
    return out, idx


def load_balancing_loss(router_logits: np.ndarray, idx: np.ndarray) -> float:
    """Switch-Transformer auxiliary loss: N * sum_i f_i * P_i.

    f_i is the fraction of routing slots sent to expert i, P_i the mean router
    probability for expert i. It equals 1 when routing is perfectly even and
    grows as a few experts hog the tokens.
    """
    n = router_logits.shape[-1]
    f = np.bincount(idx.ravel(), minlength=n) / idx.size
    p = softmax(router_logits).mean(axis=0)
    return float(n * np.sum(f * p))


def moe_param_counts(d_model: int, d_ff: int, n_experts: int, k: int, n_shared: int = 0) -> dict:
    """Parameters in one MoE layer's experts: total vs active per token.

    Each SwiGLU expert has 3 * d_model * d_ff weights. Shared experts are
    used by every token. The router adds d_model * n_experts.
    """
    per_expert = 3 * d_model * d_ff
    router = d_model * n_experts
    return {
        "total": per_expert * (n_experts + n_shared) + router,
        "active": per_expert * (k + n_shared) + router,
    }
