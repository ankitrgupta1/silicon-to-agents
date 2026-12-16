import pytest

from s2a.reliability import (hours_between, interruptions_per_day, lost_fraction,
                             max_safe_utilization, young_interval_minutes)

# Llama 3: 419 unexpected interruptions in 54 days on 16,384 H100s.
PER_GPU_PER_DAY = 419 / 54 / 16_384


def test_llama3_rate_is_about_every_three_hours():
    assert hours_between(16_384, PER_GPU_PER_DAY) == pytest.approx(3.09, rel=0.01)


def test_bigger_cluster_fails_more_often():
    assert hours_between(100_000, PER_GPU_PER_DAY) < 0.6
    assert interruptions_per_day(8, PER_GPU_PER_DAY) < 0.01  # one server: rarely


def test_headroom():
    assert max_safe_utilization(10) == pytest.approx(0.9)
    assert max_safe_utilization(4, 1) == pytest.approx(0.75)
    with pytest.raises(ValueError):
        max_safe_utilization(2, 2)


def test_checkpointing():
    mtbi = 3 * 60
    assert lost_fraction(30, 10, mtbi) == pytest.approx(25 / 180)
    assert young_interval_minutes(1, mtbi) == pytest.approx(18.97, rel=0.01)
