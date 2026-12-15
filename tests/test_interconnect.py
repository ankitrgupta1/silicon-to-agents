import pytest

from s2a.interconnect import (LINKS, credit_flow, drop_tail, ring_allreduce_seconds,
                              tp_comm_seconds_per_step, transfer_seconds)


def test_nvlink_vs_nic_ratio():
    assert LINKS["nvlink_hopper"] / LINKS["nic_400g"] == pytest.approx(18)


def test_kv_cache_transfer():
    # 1 GiB KV cache: ~1.2 ms over Hopper NVLink, ~21 ms over a 400 Gb/s NIC.
    assert transfer_seconds(2**30, LINKS["nvlink_hopper"]) == pytest.approx(1.19e-3, rel=0.01)
    assert transfer_seconds(2**30, LINKS["nic_400g"]) == pytest.approx(21.5e-3, rel=0.01)


def test_ring_allreduce():
    assert ring_allreduce_seconds(1e9, 1, 1e9) == 0
    assert ring_allreduce_seconds(1e9, 8, 1e9) == pytest.approx(1.75)


def test_tp_over_network_is_much_slower():
    # 80 layers, hidden 8192, a 64-token decode batch, 8-way TP.
    nv = tp_comm_seconds_per_step(8192, 80, 64, 8, LINKS["nvlink_hopper"])
    net = tp_comm_seconds_per_step(8192, 80, 64, 8, LINKS["nic_400g"])
    assert net / nv == pytest.approx(18)
    assert net > 0.005  # milliseconds per step, before any latency: too slow for decode


def test_credits_never_drop():
    ticks, dropped = credit_flow(100, buffer=8, drain_per_tick=4)
    assert dropped == 0 and ticks == 25


def test_drop_tail_overflows():
    assert drop_tail(100, buffer=8, drain_per_tick=4, send_per_tick=10) > 0
    assert drop_tail(100, buffer=8, drain_per_tick=10, send_per_tick=4) == 0
