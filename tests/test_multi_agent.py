from s2a.multi_agent import (CARD_PATH, DECISIONS, EXAMPLE_TASKS, INSURER_CARD, SOURCES, TERMINAL, InsurerAgent,
                             Task, a2a_walkthrough, assign, choose_shape, compare, parallel_write, run_lead,
                             run_single, state_log, validate_card)


def test_example_tasks_get_the_expected_shape():
    for task, expected in EXAMPLE_TASKS:
        assert choose_shape(task)[0] == expected, task.name


def test_other_org_wins_even_for_one_step():
    assert choose_shape(Task("ask the insurer", steps=1, other_org=True))[0] == "a2a"


def test_helpers_keep_the_lead_small_and_finish_sooner():
    single, lead = run_single(), run_lead(helpers=3)
    assert lead.peak_context("lead") < single.peak_context() / 5
    assert lead.peak_context() < single.peak_context()      # no single context holds everything
    assert lead.seconds < single.seconds
    assert lead.model_calls > single.model_calls             # more calls: plan, reports, coordination


def test_one_helper_is_no_faster_than_one_agent():
    assert run_lead(helpers=1).seconds > run_single().seconds


def test_more_helpers_than_sources_is_capped():
    assert len(assign(SOURCES, 50)) == len(SOURCES)
    assert compare(helpers=50)["lead"] == compare(helpers=len(SOURCES))["lead"]


def test_single_agent_rereads_everything_each_call():
    single = run_single()
    contexts = [c.context for c in single.calls]
    assert contexts == sorted(contexts)
    assert single.tokens_processed == sum(contexts)


def test_one_writer_or_a_shared_spec_means_no_clashes():
    assert parallel_write()["clashes"]                       # parallel writers disagree
    assert parallel_write(writers=1)["clashes"] == []
    spec = {d: options[0] for d, options in DECISIONS.items()}
    assert parallel_write(shared_spec=spec)["clashes"] == []


def test_a_partial_spec_only_fixes_what_it_names():
    clashes = parallel_write(shared_spec={"date format": "2026-12-24"})["clashes"]
    assert "date format" not in clashes and clashes


def test_agent_card_is_valid_and_served_at_the_well_known_path():
    assert validate_card(INSURER_CARD) == []
    assert InsurerAgent().get(CARD_PATH)["supportedInterfaces"][0]["protocolVersion"] == "1.0"
    assert "missing skills" in validate_card({k: v for k, v in INSURER_CARD.items() if k != "skills"})


def test_task_pauses_for_input_then_completes_with_an_artifact():
    steps = a2a_walkthrough()
    assert state_log(steps) == ["TASK_STATE_INPUT_REQUIRED", "TASK_STATE_COMPLETED"]
    task = steps[-1]["body"]["result"]["task"]
    assert task["artifacts"][0]["parts"][0]["data"]["decision"] == "approved"
    assert state_log(a2a_walkthrough(include_code=False)) == ["TASK_STATE_INPUT_REQUIRED"]


def test_finished_task_cannot_continue_and_off_topic_is_rejected():
    agent = InsurerAgent()
    msg = {"messageId": "x", "role": "ROLE_USER", "parts": [{"text": "Book me a flight"}]}
    reply = agent.send_message({"jsonrpc": "2.0", "id": 1, "method": "SendMessage", "params": {"message": msg}})
    task = reply["result"]["task"]
    assert task["status"]["state"] == "TASK_STATE_REJECTED" and task["status"]["state"] in TERMINAL
    again = dict(msg, taskId=task["id"])
    try:
        agent.send_message({"jsonrpc": "2.0", "id": 2, "method": "SendMessage", "params": {"message": again}})
    except ValueError:
        pass
    else:
        raise AssertionError("a finished task must not restart")


def test_a2a_replies_are_snapshots_not_live_views():
    """Each reply shows the task as it was then: step 4 must not grow the later reply and artifact."""
    from s2a.multi_agent import a2a_walkthrough
    steps = a2a_walkthrough()
    paused = steps[3]["body"]["result"]["task"]
    assert paused["status"]["state"] == "TASK_STATE_INPUT_REQUIRED"
    assert paused["artifacts"] == []
    assert len(paused["history"]) == 2          # the request and the question, nothing later
