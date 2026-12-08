import pytest

from s2a.disagg import kv_transfer_seconds, prefill_seconds, route, xpyd
from s2a.kv_cache import LLAMA3_8B


def test_transfer_time_scales_with_tokens_and_link():
    # 8,192 tokens x 128 KiB = 1 GiB of cache.
    nvlink = kv_transfer_seconds(8192, LLAMA3_8B, 900e9)
    network = kv_transfer_seconds(8192, LLAMA3_8B, 50e9)
    assert nvlink == pytest.approx(2**30 / 900e9)
    assert network / nvlink == pytest.approx(18)


def test_fp8_cache_halves_transfer():
    assert kv_transfer_seconds(1000, LLAMA3_8B, 50e9, "fp8") == pytest.approx(
        kv_transfer_seconds(1000, LLAMA3_8B, 50e9) / 2)


def test_prefill_estimate():
    # 8B params, 8k tokens, 989 TFLOP/s at 50% utilization: about 0.27 s.
    assert prefill_seconds(8192, 8e9, 989e12) == pytest.approx(0.265, rel=0.01)


def test_conditional_routing():
    assert route(500) == "local"
    assert route(20_000) == "remote"
    assert route(20_000, cached_tokens=19_500) == "local"  # mostly cached


def test_xpyd_name():
    assert xpyd(5, 3) == "5P3D"
    with pytest.raises(ValueError):
        xpyd(0, 1)
