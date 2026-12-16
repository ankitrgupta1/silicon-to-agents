import pytest

from s2a.economics import (agent_latency, api_monthly, breakeven_tokens_per_month, cheaper,
                           cost_per_million, end_to_end_seconds, self_host_monthly)


def test_session_example():
    # $2/h serving 2M tokens/h vs $4/h serving 6M tokens/h.
    assert cost_per_million(2, 2e6) == pytest.approx(1.0)
    assert cost_per_million(4, 6e6) == pytest.approx(0.667, rel=1e-3)


def test_idle_flips_the_answer():
    busy_old = (2, 2e6, 0.9)
    idle_new = (4, 6e6, 0.25)
    assert cheaper({"old": busy_old, "new": idle_new}) == "old"
    assert cheaper({"old": busy_old, "new": (4, 6e6, 0.9)}) == "new"


def test_breakeven():
    # 8 GPUs at $2/h is $11,680 a month; at $1 per million API tokens that's 11.68B tokens.
    assert self_host_monthly(8, 2) == pytest.approx(11_680)
    be = breakeven_tokens_per_month(8, 2, 1.0)
    assert be == pytest.approx(11.68e9)
    assert api_monthly(be, 1.0) == pytest.approx(self_host_monthly(8, 2))


def test_end_to_end_and_agents():
    assert end_to_end_seconds({"network": 0.05, "queue": 0.2, "ttft": 0.3, "stream": 2.0}) == pytest.approx(2.55)
    # 5 calls, each 0.5 s to first token + 200 tokens at 100 tok/s, plus 1 s tools between.
    assert agent_latency(5, 0.5, 200, 100, tool_seconds=1.0) == pytest.approx(16.5)


def test_error_budget_and_goodput():
    from s2a.economics import error_budget, goodput, slo_attainment
    assert error_budget(0.99, 1_000_000) == pytest.approx(10_000)
    lat = [0.2, 0.3, 0.4, 0.6, 0.9, 0.25, 0.35, 0.45, 0.7, 0.1]
    assert slo_attainment(lat, 0.5) == 0.7
    assert goodput(lat, 0.5, seconds=2) == 3.5     # throughput would be 5 req/s
    with pytest.raises(ValueError):
        error_budget(1.5, 10)
