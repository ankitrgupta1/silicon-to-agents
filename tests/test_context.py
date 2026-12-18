import json

import pytest

from s2a.context import (
    STRATEGIES, WALKTHROUGH_TOOLS, assistant_tool_call, compare_strategies, shared_prefix,
    simulate_agent, stub_tool_results, tool_result, validate_history, walkthrough, wants_tool,
)


def test_walkthrough_only_grows_at_the_bottom():
    c1, c2, c3 = walkthrough()
    assert c2[: len(c1)] == c1 and c3[: len(c2)] == c2
    assert shared_prefix(c1, c2) == len(c1)
    assert shared_prefix(c2, c3) == len(c2)
    for msgs in (c1, c2, c3):
        assert validate_history(msgs) == []


def test_tool_call_and_result_shapes():
    _, c2, _ = walkthrough()
    call, result = c2[2], c2[3]
    assert wants_tool(call) and call["content"] is None
    tc = call["tool_calls"][0]
    assert tc["function"]["name"] == WALKTHROUGH_TOOLS[0]["function"]["name"]
    assert json.loads(tc["function"]["arguments"]) == {"patient_id": 42}
    assert set(result) == {"role", "tool_call_id", "content"}
    assert result["tool_call_id"] == tc["id"]
    assert json.loads(result["content"])["patient_id"] == 42
    assert not wants_tool({"role": "assistant", "content": "done"})


def test_validate_history_catches_missing_and_orphan_results():
    msgs = [{"role": "user", "content": "hi"}, assistant_tool_call("a", "t", {})]
    assert "no result" in validate_history(msgs)[0]
    assert "no matching call" in validate_history([tool_result("x", "r")])[0]
    two = assistant_tool_call("a", "t", {})
    two["tool_calls"].append({**two["tool_calls"][0], "id": "b"})
    assert validate_history([two, tool_result("b", 1), tool_result("a", 2)]) == []


def test_stubbing_keeps_ids_and_recent_results():
    msgs = [{"role": "user", "content": "q"}]
    for i in range(5):
        msgs += [assistant_tool_call(f"c{i}", "t", {}), tool_result(f"c{i}", "x" * 1000)]
    out = stub_tool_results(msgs, keep=2, summaries={"c0": "notes for patient 42"})
    assert validate_history(out) == []
    tools = [m for m in out if m["role"] == "tool"]
    assert [len(m["content"]) < 100 for m in tools] == [True, True, True, False, False]
    assert "patient 42" in tools[0]["content"]
    assert msgs[2]["content"] == "x" * 1000          # original untouched
    assert shared_prefix(msgs, out) == 2             # cache breaks at the first edited result


def test_no_strategy_caches_everything_but_the_new_lap():
    r = simulate_agent(steps=10, prefix=1000, question=100, call=50, result=500)
    assert r.steps[0].cached == 0 and r.steps[0].fresh == 1100
    for s in r.steps[1:]:
        assert s.fresh == 550
    assert r.peak_context == 1100 + 9 * 550
    assert r.total_fresh == r.peak_context           # each token is prefilled exactly once


def test_timestamp_at_top_kills_the_cache():
    r = simulate_agent(steps=10, volatile_top=True)
    assert r.total_cached == 0 and r.total_fresh == r.total_input


def test_clearing_in_batches_beats_clearing_every_turn():
    runs = compare_strategies(steps=50, prefix=6000, result=3000, trigger=50_000, keep=3)
    none, batch, every = runs["none"], runs["clear"], runs["clear_every_turn"]
    assert batch.peak_context <= 50_000 + 3060 < none.peak_context
    assert every.peak_context < batch.peak_context             # smallest context...
    assert every.total_fresh > 2 * batch.total_fresh           # ...but the cache breaks every lap
    assert every.cost(3, 0.3) > batch.cost(3, 0.3)
    assert sum(1 for s in batch.steps if s.event) == 4


def test_compaction_bounds_context():
    r = simulate_agent(steps=60, strategy="compact", trigger=40_000, keep=2, summary=1500)
    assert r.peak_context <= 40_000 + 3060
    assert any(s.event == "compacted" for s in r.steps)


def test_bad_arguments():
    with pytest.raises(ValueError):
        simulate_agent(strategy="magic")
    with pytest.raises(ValueError):
        simulate_agent(steps=0)
    assert set(STRATEGIES) == {"none", "clear", "clear_every_turn", "compact"}
