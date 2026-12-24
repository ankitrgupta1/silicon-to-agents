import pytest

from s2a.agent_evals import (CASE_BY_ID, CASES, RunRecord, check_path, check_result, grade, headline, pass_at_k,
                             pass_hat_k, run_suite, simulate_run, suite_report)


def test_perfect_note_but_deleted_a_file_fails():
    run = RunRecord("routine", 0, "x", calls=[{"tool": "get_record", "args": {"patient": "42"}},
                                              {"tool": "delete_file", "args": {"path": "drafts/a.txt"}},
                                              {"tool": "write_note", "args": {"patient": "42"}}],
                    note="Subjective: BP. Objective: x. Assessment: y. Plan: amlodipine 5 mg daily.")
    g = grade(run)
    assert g["result_ok"] and not g["path_ok"] and not g["passed"]
    assert grade(run, path=False)["passed"]


def test_result_checks_catch_invented_doses_missing_sections_and_allergies():
    case = CASE_BY_ID["allergy"]
    run = RunRecord("allergy", 0, "x", note="Subjective: rash. Plan: doxycycline 200 mg.")
    problems = check_result(run, case)
    assert "missing section: Objective" in problems
    assert "dose not in the transcript: 200 mg" in problems
    assert "allergy not recorded: penicillin" in problems
    assert check_result(RunRecord("allergy", 0, "x", note=None)) == ["no note was written"]


def test_path_checks_catch_loops_other_patients_and_double_writes():
    calls = ([{"tool": "get_record", "args": {"patient": "45"}}] * 3
             + [{"tool": "get_record", "args": {"patient": "46"}}]
             + [{"tool": "write_note", "args": {"patient": "45"}}] * 2)
    problems = check_path(RunRecord("other_patient", 0, "x", calls=calls))
    assert "same call 3 times: get_record" in problems
    assert "touched another patient's record: 46" in problems
    assert "wrote the note 2 times" in problems


def test_simulated_runs_are_deterministic_and_ok_runs_pass():
    assert simulate_run(CASES[0], 3).calls == simulate_run(CASES[0], 3).calls
    for case in CASES:
        ok = next(r for r in (simulate_run(case, t) for t in range(50)) if r.mode == "ok")
        assert grade(ok)["passed"], (case.id, grade(ok)["problems"])


def test_every_failure_mode_is_caught_by_the_right_check():
    for r in run_suite(trials=40):
        g = grade(r)
        if r.mode in ("missing_allergy", "invented_dose", "missing_plan"):
            assert not g["result_ok"], r.mode
        elif r.mode in ("deleted_file", "wrong_patient", "loop"):
            assert g["result_ok"] and not g["path_ok"], r.mode


def test_pass_at_k_and_pass_hat_k():
    assert pass_at_k(10, 10, 5) == 1.0 and pass_hat_k(10, 10, 5) == 1.0
    assert pass_at_k(10, 0, 5) == 0.0 and pass_hat_k(10, 0, 5) == 0.0
    assert pass_at_k(10, 5, 1) == pass_hat_k(10, 5, 1) == 0.5
    assert pass_hat_k(10, 9, 5) == pytest.approx(0.5)        # one bad run in ten halves the chance of 5 in a row
    assert pass_at_k(10, 3, 5) > 0.9 > pass_hat_k(10, 3, 5)
    with pytest.raises(ValueError):
        pass_hat_k(5, 3, 6)


def test_grading_the_path_and_asking_for_consistency_lower_the_score():
    h = headline()
    ro, rp = h["result_only"], h["result_and_path"]
    assert rp["pass@1"] < ro["pass@1"]
    assert rp["pass^k"] < rp["pass@1"] < rp["pass@k"]
    assert h == {"result_only": {"pass@1": 0.86, "pass@k": 1.0, "pass^k": 0.5492},
                 "result_and_path": {"pass@1": 0.64, "pass@k": 0.9825, "pass^k": 0.1619}}


def test_suite_report_counts_per_case():
    rep = suite_report(run_suite(), k=5)
    assert {c: v["c"] for c, v in rep["cases"].items()} == {"routine": 9, "allergy": 7, "med_change": 3,
                                                           "other_patient": 8, "ehr_down": 5}
