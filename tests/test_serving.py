import numpy as np
import pytest

from s2a.serving import (
    chunked_prefill_steps,
    latency_percentiles,
    paged_tokens,
    reserved_tokens,
    waste_fraction,
)


def test_paging_wastes_far_less_than_reserving():
    lens = [300, 1200, 50, 4000, 700]
    reserved = reserved_tokens(lens, max_len=8192)
    paged = paged_tokens(lens, block_size=16)
    assert waste_fraction(reserved, lens) > 0.8
    assert waste_fraction(paged, lens) < 0.01
    assert reserved / paged > 6  # several times more sequences fit


def test_paged_waste_is_at_most_one_block_per_sequence():
    lens = [1, 17, 33]
    assert paged_tokens(lens, 16) - sum(lens) < 16 * len(lens)


def test_chunked_prefill_steps():
    assert chunked_prefill_steps(20_000, 2_000) == 10
    assert chunked_prefill_steps(1, 2_000) == 1


def test_average_hides_the_tail():
    lat = np.r_[np.full(980, 0.2), np.full(20, 5.0)]
    p = latency_percentiles(lat)
    assert p[50] == pytest.approx(0.2)
    assert p[99] > 4 * lat.mean()


def test_reserved_rejects_too_long():
    with pytest.raises(ValueError):
        reserved_tokens([10_000], max_len=8192)
