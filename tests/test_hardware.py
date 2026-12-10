import pytest

from s2a.hardware import idle_fraction, mig_copies, min_gpus, weights_bytes


def test_70b_fp8_needs_two_80gb_gpus():
    w = weights_bytes(70e9, 1)          # 70 GB in FP8
    assert min_gpus(w, 10e9, 80e9) == 2  # plus 10 GB of KV cache, 90% usable
    assert min_gpus(w, 0, 141e9) == 1    # fits on one H200


def test_small_model_on_mig():
    assert idle_fraction(5e9, 80e9) == pytest.approx(0.9375)  # ~94% of an H100 idle
    assert mig_copies(5e9, 10e9) == 7
    assert mig_copies(12e9, 10e9) == 0


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        min_gpus(1, 1, 0)
