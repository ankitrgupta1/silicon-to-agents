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


def _scenario():
    reqs = [{"id": f"u{i}", "arrival": 0, "prompt": 1, "output": 200} for i in range(30)]
    reqs.append({"id": "you", "arrival": 1, "prompt": 30_000, "output": 5})
    return reqs


def test_chunked_prefill_matches_session_example():
    from s2a.serving import first_token_step, simulate_batching
    steps = simulate_batching(_scenario(), max_seqs=32, max_tokens=8000)
    s1 = steps[1]
    assert ("you", "prefill", 7970) in s1["work"]           # 30 decode tokens + 7,970 of your prompt
    assert s1["tokens"] == 8000
    # 30,000 tokens: 7,970 + 3 x 7,970 = 31,880 >= 30,000, so prefill ends in the 4th step you're in
    assert first_token_step(steps, "you") == 4
    # everyone else still gets a token every step while your prompt is chunked
    for s in steps[1:5]:
        assert sum(1 for rid, k, _ in s["work"] if k == "decode") == 30


def test_caps_and_queue():
    from s2a.serving import simulate_batching
    reqs = [{"id": i, "arrival": 0, "prompt": 10, "output": 3} for i in range(5)]
    steps = simulate_batching(reqs, max_seqs=2, max_tokens=100)
    assert steps[0]["admitted"] == [0, 1] and steps[0]["queue"] == 3
    assert all(s["running"] <= 2 for s in steps)
    done = [rid for s in steps for rid in s["finished"]]
    assert sorted(done) == [0, 1, 2, 3, 4]


def test_kv_capacity_blocks_admission():
    from s2a.serving import simulate_batching
    reqs = [{"id": i, "arrival": 0, "prompt": 100, "output": 10} for i in range(3)]
    steps = simulate_batching(reqs, max_seqs=8, max_tokens=1000, kv_capacity=250)
    assert steps[0]["admitted"] == [0, 1]                     # third won't fit in KV memory yet


def test_session_scenario():
    from s2a.serving import first_token_step, session_scenario, simulate_batching
    steps = simulate_batching(session_scenario(), max_seqs=32, max_tokens=8000)
    assert steps[0]["tokens"] == 6000                         # 30 short prompts prefilled together
    assert ("you", "prefill", 7970) in steps[1]["work"]
    assert first_token_step(steps, "you") == 4
