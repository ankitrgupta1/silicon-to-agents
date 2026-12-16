import numpy as np
import pytest

from s2a.quant import (
    FP4_E2M1,
    FP8_E4M3,
    FP8_E5M2,
    bits_per_value,
    fake_quantize,
    int_grid,
    minifloat_values,
    mse,
    round_to_grid,
    weight_bytes,
)


def test_fp4_e2m1_values():
    assert list(minifloat_values(2, 1)) == [0, 0.5, 1, 1.5, 2, 3, 4, 6]
    assert len(FP4_E2M1) == 15  # +0 and -0 collapse to one value


def test_fp8_ranges():
    assert FP8_E4M3.max() == 448
    assert FP8_E5M2.max() == 57344
    assert minifloat_values(4, 3)[1] == 2.0**-9  # smallest subnormal


def test_int8_grid():
    g = int_grid(8)
    assert g.min() == -127 and g.max() == 127 and len(g) == 255


def test_round_to_grid_nearest_and_clips():
    grid = np.array([-1.0, 0.0, 1.0])
    assert list(round_to_grid([0.4, 0.6, 5.0, -9.0], grid)) == [0.0, 1.0, 1.0, -1.0]


def test_block_scales_rescue_small_values():
    # The example from our session: four tiny weights and four near 5.
    row = np.array([0.012, 0.015, 0.011, 0.013, 4.8, 5.2, 5.0, 4.9])
    per_row, _ = fake_quantize(row, FP4_E2M1)
    per_block, scales = fake_quantize(row, FP4_E2M1, block_size=4)
    assert np.all(per_row[:4] == 0)                     # one scale crushes the tiny ones
    assert len(np.unique(per_block[:4])) > 1            # their own scale keeps them distinct
    assert scales[0] == pytest.approx(0.015 / 6)
    assert mse(row, per_block) < mse(row, per_row)


def test_largest_value_in_block_is_exact():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(4, 64))
    deq, _ = fake_quantize(x, FP4_E2M1, block_size=16)
    blocks, dblocks = x.reshape(4, 4, 16), deq.reshape(4, 4, 16)
    i = np.abs(blocks).argmax(axis=-1)
    assert np.allclose(np.take_along_axis(blocks, i[..., None], -1),
                       np.take_along_axis(dblocks, i[..., None], -1))


def test_fp8_beats_int8_with_an_outlier():
    # Mostly tiny weights plus one outlier, one scale for the whole tensor.
    rng = np.random.default_rng(1)
    w = rng.normal(0, 0.02, size=4096)
    w[0] = 50.0
    int8, _ = fake_quantize(w, int_grid(8))
    fp8, _ = fake_quantize(w, FP8_E4M3)
    assert np.mean(int8[1:] == 0) > 0.9   # INT8 steps (~0.4) round almost everything to zero
    assert np.mean(fp8[1:] == 0) < 0.01
    assert mse(w, fp8) < mse(w, int8) / 10


def test_storage_overheads():
    assert bits_per_value(4, 16) == 4.5     # NVFP4
    assert bits_per_value(4, 32) == 4.25    # MXFP4
    assert weight_bytes(70e9, 16) == 140e9
    assert weight_bytes(70e9, 4, 16) == pytest.approx(39.375e9)


def test_block_size_must_divide():
    with pytest.raises(ValueError):
        fake_quantize(np.ones(10), FP4_E2M1, block_size=4)
