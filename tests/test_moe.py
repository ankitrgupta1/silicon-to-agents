import numpy as np
import pytest

from s2a.moe import init_moe, load_balancing_loss, moe_forward, moe_param_counts, top_k_route
from s2a.transformer import swiglu


def test_top_k_picks_highest_and_weights_sum_to_one():
    logits = np.array([[0.1, 3.0, 2.0, -1.0]])
    idx, w = top_k_route(logits, 2)
    assert list(idx[0]) == [1, 2]
    assert w.sum() == pytest.approx(1.0)
    assert w[0, 0] > w[0, 1]


def test_moe_matches_manual_sum_of_chosen_experts():
    rng = np.random.default_rng(0)
    params = init_moe(d_model=16, d_ff=32, n_experts=8, rng=rng)
    x = rng.normal(size=(5, 16))
    out, idx = moe_forward(x, params, k=2)
    _, w = top_k_route(x @ params["router"], 2)
    t = 3
    manual = sum(
        w[t, j] * swiglu(x[t:t + 1], **params["experts"][idx[t, j]])[0] for j in range(2)
    )
    assert np.allclose(out[t], manual)


def test_k_equals_n_with_one_expert_is_a_dense_mlp():
    rng = np.random.default_rng(1)
    params = init_moe(8, 16, 1, rng)
    x = rng.normal(size=(3, 8))
    out, _ = moe_forward(x, params, k=1)
    assert np.allclose(out, swiglu(x, **params["experts"][0]))


def test_tokens_route_independently():
    rng = np.random.default_rng(2)
    params = init_moe(16, 32, 16, rng)
    _, idx = moe_forward(rng.normal(size=(32, 16)), params, k=2)
    assert len(np.unique(idx)) > 4  # different tokens use different experts


def test_load_balancing_loss_is_one_when_even_and_higher_when_skewed():
    n, tokens = 4, 400
    even_logits = np.zeros((tokens, n))
    even_idx = np.arange(tokens)[:, None] % n
    assert load_balancing_loss(even_logits, even_idx) == pytest.approx(1.0)
    skew_logits = np.tile([5.0, 0, 0, 0], (tokens, 1))
    skew_idx = np.zeros((tokens, 1), dtype=int)
    assert load_balancing_loss(skew_logits, skew_idx) > 3


def test_active_params_much_smaller_than_total():
    # A DeepSeek-V3-like layer shape: 256 routed experts, 8 active, 1 shared.
    c = moe_param_counts(d_model=7168, d_ff=2048, n_experts=256, k=8, n_shared=1)
    assert c["total"] / c["active"] > 25
