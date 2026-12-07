import numpy as np
import pytest

from s2a.fusion import elementwise_chain_bytes, launch_overhead_seconds, run_fused, run_unfused


def test_book_example_times_two_then_three():
    x = np.array([1.0, 2.0, 3.0])
    ops = [lambda v: v * 2, lambda v: v * 3]
    a, moved_a = run_unfused(x, ops)
    b, moved_b = run_fused(x, ops)
    assert list(a) == list(b) == [6.0, 12.0, 18.0]
    assert moved_a == 12 and moved_b == 6  # half the memory traffic


def test_fusing_k_ops_cuts_traffic_k_times():
    assert elementwise_chain_bytes(1_000_000, 4) == 4 * elementwise_chain_bytes(1_000_000, 4, fused=True)


def test_cuda_graphs_remove_per_kernel_launches():
    # e.g. ~2,000 small kernels in one decode step.
    eager = launch_overhead_seconds(2000)
    graph = launch_overhead_seconds(2000, graphs=True)
    assert eager == pytest.approx(0.010)   # 10 ms: comparable to a whole decode step
    assert graph == pytest.approx(5e-6)
