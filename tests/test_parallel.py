import numpy as np
import pytest

from s2a.parallel import (
    pipeline_bubble_fraction,
    pipeline_stages,
    place_experts,
    split_mlp,
    tensor_parallel_mlp,
    tokens_per_gpu,
    tp_all_reduces_per_token,
)
from s2a.transformer import swiglu


def test_tensor_parallel_mlp_matches_unsplit():
    rng = np.random.default_rng(0)
    d, f = 16, 64
    w_gate, w_up, w_down = rng.normal(size=(d, f)), rng.normal(size=(d, f)), rng.normal(size=(f, d))
    x = rng.normal(size=(5, d))
    for n in (1, 2, 4, 8):
        out, reduces = tensor_parallel_mlp(x, split_mlp(w_gate, w_up, w_down, n))
        assert np.allclose(out, swiglu(x, w_gate, w_up, w_down))
        assert reduces == 1


def test_each_gpu_holds_a_slice():
    rng = np.random.default_rng(1)
    shards = split_mlp(rng.normal(size=(8, 32)), rng.normal(size=(8, 32)), rng.normal(size=(32, 8)), 4)
    assert all(s["w_up"].shape == (8, 8) and s["w_down"].shape == (8, 8) for s in shards)


def test_two_all_reduces_per_layer():
    assert tp_all_reduces_per_token(80) == 160


def test_pipeline_stages_cover_all_layers():
    stages = pipeline_stages(80, 5)
    assert [len(s) for s in stages] == [16] * 5
    assert stages[0].start == 0 and stages[-1].stop == 80


def test_pipeline_bubble_shrinks_with_more_in_flight():
    assert pipeline_bubble_fraction(4, 1) == pytest.approx(0.75)
    assert pipeline_bubble_fraction(4, 32) < 0.1


def test_expert_parallel_dispatch():
    placement = place_experts(8, 4)
    assert placement[1] == [1, 5]
    idx = np.array([[0, 1], [1, 5], [2, 3]])
    assert tokens_per_gpu(idx, placement) == [1, 3, 1, 1]
