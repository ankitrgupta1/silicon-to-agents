import pytest

from s2a.production import (cold_start_seconds, desired_replicas, expected_failures, network_ms,
                            simulate_autoscaling, summarize, traffic_profile)


def test_desired_replicas():
    assert desired_replicas(45, 10) == 5
    assert desired_replicas(0, 10, min_replicas=2) == 2
    assert desired_replicas(1000, 10, max_replicas=40) == 40


def test_cold_start_weights_dominate():
    s = cold_start_seconds(weights_gb=700, weights_gbps=1.0)       # ~700 GB of weights over 1 GB/s
    assert s["weights"] == 700 and s["total"] == pytest.approx(890)
    fast = cold_start_seconds(weights_gb=700, weights_gbps=10.0)   # cached nearby
    assert fast["weights"] == 70


def test_failures_and_network():
    assert expected_failures(8, 24 * 365) == pytest.approx(1.4016)  # one 8-GPU node for a year
    assert network_ms(3) == 15                                        # New York to San Francisco


def test_traffic_profile_shape():
    tr = traffic_profile()
    assert len(tr) == 1440 and tr[0] == 20 and tr[12 * 60] == 150


def test_cold_start_causes_queue_and_delay_keeps_replicas():
    tr = traffic_profile()
    slow = summarize(simulate_autoscaling(tr, cold_start_min=15))
    fast = summarize(simulate_autoscaling(tr, cold_start_min=1))
    assert slow["max_wait_min"] > fast["max_wait_min"]
    # a longer scale-down delay keeps replicas around longer, so it costs more
    short = summarize(simulate_autoscaling(tr, scale_down_delay_min=0))
    long = summarize(simulate_autoscaling(tr, scale_down_delay_min=60))
    assert long["replica_hours"] >= short["replica_hours"]


def test_replicas_stay_in_bounds():
    run = simulate_autoscaling(traffic_profile(peak=1000), max_replicas=40, min_replicas=2)
    assert all(2 <= r["ready"] <= 40 for r in run)
    assert all(r["ready"] + r["starting"] <= 40 for r in run)


def test_bursty_traffic_punishes_no_delay():
    tr = traffic_profile(bursty=True)
    assert tr[600] == pytest.approx(tr[599] * 1.6, rel=0.05)
    no_delay = summarize(simulate_autoscaling(tr, scale_down_delay_min=0)[600:1080])
    delay = summarize(simulate_autoscaling(tr, scale_down_delay_min=35)[600:1080])
    # without a delay, replicas are removed between spikes and each spike waits for a cold start
    assert no_delay["queued_request_minutes"] > 5 * delay["queued_request_minutes"]
