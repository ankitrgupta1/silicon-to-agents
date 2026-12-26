import pytest

from s2a.roofline import (
    H100_SXM_BF16,
    Accelerator,
    attainable_flops,
    decode_step_lower_bound,
    is_memory_bound,
    linear_layer_intensity,
    max_tokens_per_second,
)


def test_h100_ops_per_byte_is_about_295():
    assert H100_SXM_BF16.ops_per_byte == pytest.approx(295, rel=0.01)


def test_single_token_linear_layer_is_about_one_flop_per_byte():
    # A 4096 x 14336 MLP matrix in BF16: decode with batch 1.
    intensity = linear_layer_intensity(1, 4096, 14_336)
    assert intensity == pytest.approx(1.0, rel=0.01)
    assert is_memory_bound(intensity, H100_SXM_BF16)


def test_intensity_grows_with_tokens_per_step():
    small = linear_layer_intensity(8, 4096, 14_336)
    big = linear_layer_intensity(64, 4096, 14_336)
    assert big > small * 7


def test_long_prefill_is_compute_bound():
    assert not is_memory_bound(linear_layer_intensity(4096, 4096, 14_336), H100_SXM_BF16)


def test_roofline_caps_at_peak():
    assert attainable_flops(1, H100_SXM_BF16) == pytest.approx(3.35e12)
    assert attainable_flops(10_000, H100_SXM_BF16) == H100_SXM_BF16.peak_flops


def test_decode_floor_matches_kv_cache_page():
    # 16 GB of weights plus 1.1 GB of cache at 3.35 TB/s is about 5 ms.
    assert decode_step_lower_bound(16e9, 1.1e9, H100_SXM_BF16) == pytest.approx(5.1e-3, rel=0.02)


def test_batching_raises_total_throughput():
    one = max_tokens_per_second(16e9, 1.1e9, 1, H100_SXM_BF16)
    many = max_tokens_per_second(16e9, 34e9, 32, H100_SXM_BF16)
    assert many > 10 * one


def test_rejects_bad_inputs():
    with pytest.raises(ValueError):
        Accelerator("bad", 0, 1)
    with pytest.raises(ValueError):
        linear_layer_intensity(0, 1, 1)


def test_prefill_lower_bound_is_compute_for_long_prompts():
    from s2a.roofline import H100_SXM_BF16, prefill_lower_bound
    t = prefill_lower_bound(8e9, 20_200, H100_SXM_BF16)
    assert abs(t - 2 * 8e9 * 20_200 / 989e12) < 1e-12 and round(t, 2) == 0.33


def test_prefill_lower_bound_is_one_weight_read_for_short_prompts():
    from s2a.roofline import H100_SXM_BF16, prefill_lower_bound
    t = prefill_lower_bound(8e9, 200, H100_SXM_BF16)
    assert abs(t - 16e9 / 3.35e12) < 1e-12 and round(t * 1e3, 1) == 4.8
