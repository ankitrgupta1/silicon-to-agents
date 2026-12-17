import pytest

from s2a.efficient_attention import attention_pairs, cached_entries, hybrid_kv_bytes, mla_ratio


def test_pairs_quadratic_vs_window():
    assert attention_pairs(1000) == 500_500                  # about half a million
    assert attention_pairs(10_000) / attention_pairs(1000) == pytest.approx(100, rel=0.01)
    assert attention_pairs(1000, window=100) == 5050 + 900 * 100
    assert attention_pairs(50, window=100) == attention_pairs(50)


def test_cached_entries():
    assert cached_entries(100_000, "full") == 100_000
    assert cached_entries(100_000, "window", window=1024) == 1024
    assert cached_entries(100_000, "linear") == 0
    assert cached_entries(100_000, "compressed", window=4096, block=64) == 4096 + 1499


def test_gemma3_style_hybrid_saves_memory():
    # 5 local (1,024-token window) for every 1 global layer, at 128k context
    full = hybrid_kv_bytes(128_000, 60, 1, "window", 1.0)
    mixed = hybrid_kv_bytes(128_000, 60, 6, "window", 1.0, window=1024)
    assert mixed / full == pytest.approx((10 * 128_000 + 50 * 1024) / (60 * 128_000))
    assert mixed / full < 0.18


def test_linear_hybrid_and_mla():
    lin = hybrid_kv_bytes(1_000_000, 48, 4, "linear", 1.0, state_bytes=10.0)
    assert lin == 12 * 1_000_000 + 36 * 10.0                  # Qwen3-Next-style 3:1
    assert mla_ratio(128, 128, 512, 64) == pytest.approx(32768 / 576)
    with pytest.raises(ValueError):
        cached_entries(10, "nope")


def test_compressed_pairs_matches_brute_force():
    import math
    from s2a.efficient_attention import compressed_pairs
    for n, w, b in [(0, 4, 2), (10, 4, 3), (24, 6, 4), (1000, 100, 7)]:
        brute = sum(min(i + 1, w) + math.ceil(max(0, i + 1 - w) / b) for i in range(n))
        assert compressed_pairs(n, w, b) == brute
