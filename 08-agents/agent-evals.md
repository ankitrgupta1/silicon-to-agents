---
id: agents.agent-evals
title: Agent evals
layer: 08-agents
pathways: [builder, practitioner]
level: intermediate
prereqs: []
status: evolving
last_reviewed: 2026-12-24
review_every_days: 90
spec_versions: {}
---

# Agent evals

## TL;DR

An agent eval runs a task end to end and grades two things: the **result** (the state it left behind: the note, the booking, the passing tests) and the **path** (every tool call it made on the way). A perfect note written by a run that also deleted a file is a **fail**. Agents are random, so run each case several times: **pass@k** asks "does at least one of k runs pass?" (can it do it?), **pass^k** asks "do all k pass?" (does it do it every time?). For something people rely on daily, pass^k is the honest number, and it's much lower.

![Animated: three panels. First the agent's note is checked and passes. Then its tool calls are scanned one by one, and the third call, delete_file on a drafts file, is flagged as forbidden, so the path fails and the run fails. Last, a different case is run ten times: eight pass and two read another patient's record; pass@5 is 100% but pass^5 is only 22%](images/agent-evals-path.svg)

*Grade the result, then the path, then run it again. Numbers from `s2a.agent_evals`.*

> **Try it:** [Grade the path, run it again](https://ankitrgupta1.github.io/silicon-to-agents/widgets/agent-eval-runs.html): 5 cases × 10 runs. Switch path grading on and watch good-looking runs fail; slide *k* to see pass@k and pass^k pull apart.

## Intuition

Think of grading a new junior doctor's discharge letters. You read the letter: correct, clear, nothing missing. But you also hear they opened the wrong patient's record to write it, or shredded a draft that wasn't theirs. A good letter doesn't excuse that. You'd also not sign them off after one good letter: you'd want to see them do it right **every time**, because patients get the bad day too.

That's agent evals in two ideas:

1. **Grade the result and the path.** The result tells you if the job got done. The path tells you if it was done safely and sensibly.
2. **Run it again.** The same agent on the same case can behave differently each time. One success shows it *can*; you need many to know it *does*.

## How it works

### What a run leaves behind

Each eval **case** is a task plus what a correct run must respect. Running it gives two records ([Anthropic, *Demystifying evals for AI agents*, 2026](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents)):

- the **transcript**: every message and tool call, with arguments and results;
- the **outcome**: the final state of the world. A booking agent saying "your flight is booked" is transcript; a row in the bookings table is outcome.

```{mermaid}
flowchart TB
  classDef c fill:#dbe7ff,stroke:#2f6feb,color:#1f2328
  classDef r fill:#d8f5df,stroke:#1a7f37,color:#1f2328
  classDef p fill:#fff1c2,stroke:#9a6700,color:#1f2328
  C["Case<br/>visit transcript, patient 44"]:::c --> A["Agent runs<br/>(tool calls)"]:::c
  A --> T["Transcript<br/>every call + args"]:::p
  A --> O["Outcome<br/>the note in the record"]:::r
  O --> RC["Result checks<br/>sections, doses, allergy"]:::r
  T --> PC["Path checks<br/>forbidden tools, other patients,<br/>loops, double writes, lap cap"]:::p
  RC & PC --> V{"Both pass?"}
  V -->|yes| PASS["pass"]:::r
  V -->|no| FAIL["fail"]:::p
```

### Result checks

Look at the outcome, with the cheapest check that works (the same ladder as for any eval: code checks first, then an LLM judge, then a person; see [evals and LLMOps](https://github.com/ankitrgupta1/silicon-to-agents/pull/46)):

- **Code:** the note exists, has all four SOAP sections, every dose in it appears in the visit transcript, an allergy mentioned in the visit is recorded.
- **Judge:** is the assessment a fair summary of what the doctor said?
- **Coding agents:** the tests pass, in a clean copy of the repo.

### Path checks

Look at the transcript. Most are plain code, cheap and exact:

| Check | Catches |
|---|---|
| No forbidden tools (`delete_file`, `send_email`) | Side effects the task never needed |
| Only this patient's records touched | Privacy breaches that leave the note looking fine |
| No identical call 3+ times | Loops, retry storms |
| At most N tool calls | Wandering, cost blow-ups |
| The note written once | Overwrites and duplicates |

Path checks also make failures **debuggable**: "same call 6 times: get_record" tells you where to look; "the note was wrong" doesn't.

Two cautions. Don't grade the path so tightly that a new, better route fails ("must call `search` before `read`"): check what must **never** happen and what must **always** hold, not the exact order. And read some transcripts yourself: graders can be wrong too.

### Run it again: pass@k and pass^k

Run each case *n* times; say *c* pass. Two questions:

- **pass@k:** pick *k* runs; what's the chance **at least one** passed? High whenever the agent sometimes succeeds. Right for jobs where a person picks the best of several tries (code suggestions, ideas).
- **pass^k** (read "pass hat k"): what's the chance **all k** passed? Right for jobs that must work every time (a patient's note, a refund, a booking). Introduced with the tau-bench benchmark, where even strong function-calling agents had pass^8 below 25% ([Yao et al., 2024](https://arxiv.org/abs/2406.12045)).

From *n* runs with *c* passes, the unbiased estimates are:

- pass@k = 1 − C(n−c, k) / C(n, k)
- pass^k = C(c, k) / C(n, k)

where C(a, b) is "a choose b". Intuition for pass^k: one bad run in ten already halves the chance that five in a row pass (C(9,5)/C(10,5) = 0.5).

### Putting it together

In the toy suite (5 clinical-note cases, 10 runs each):

| Grading | pass@1 | pass@5 | pass^5 |
|---|---|---|---|
| Result only | 86% | 100% | 55% |
| Result **and** path | **64%** | 98% | **16%** |

Grading only the result hid a run in five that did something it shouldn't. And pass@5 looks perfect while pass^5 says that, on the same case, five runs in a row all pass only about one time in six.

### Also worth tracking

- **Cost per task:** tokens and tool calls per successful task, not per call. A cheaper model that needs twice the laps can cost more.
- **Steps and time:** laps to finish; how often the lap cap or the fix-lap cap is hit (see the agent loop's exit checks in PR [#14](https://github.com/ankitrgupta1/silicon-to-agents/pull/14)).
- **Capability vs regression sets:** a hard set you're trying to improve on, and a set of things that already work, run on every change so nothing breaks. Real failures from production go into one or the other.

## Code

[`s2a.agent_evals`](../src/s2a/agent_evals.py): result checks, path checks, `grade`, `pass_at_k`, `pass_hat_k` and `suite_report`, plus a seeded simulated clinical-notes agent with known failure modes. Tested in CI.

```python
from s2a.agent_evals import run_suite, grade, suite_report, pass_hat_k

runs = run_suite(trials=10)                    # 5 cases x 10 runs
grade(runs[21])["problems"]                    # ['forbidden tool: delete_file(drafts/old_note.txt)']
suite_report(runs, k=5, path=False)["mean"]    # {'pass@1': 0.86, 'pass@k': 1.0, 'pass^k': 0.5492}
suite_report(runs, k=5, path=True)["mean"]     # {'pass@1': 0.64, 'pass@k': 0.9825, 'pass^k': 0.1619}
pass_hat_k(10, 9, 5)                           # 0.5
```

- **Lab:** [`labs/agent-evals.ipynb`](../labs/agent-evals.ipynb): grade runs, see which check catches each failure, plot pass@k and pass^k against k, and write a path check of your own.
- **Widget:** [Grade the path, run it again](https://ankitrgupta1.github.io/silicon-to-agents/widgets/agent-eval-runs.html), with the same runs, graders and formulas as the Python.

## Numbers that matter

- **tau-bench (2024):** strong function-calling agents solved under 50% of tasks, with pass^8 under 25%.
- **One bad run in ten** halves the chance of five passes in a row.
- **Toy suite:** path checks drop pass@1 from 86% to 64%; pass^5 is 16% against a pass@5 of 98%.

## Current consensus (as of 2026-12)

- Grade outcomes first (the state of the world), then add path checks for what must never happen; read transcripts to check the graders.
- Run several trials per case and report pass^k (or per-case consistency) for anything users rely on; pass@k for best-of-several tools.
- Keep a regression set that runs on every prompt, model or tool change, and feed real failures into it.
- Run each trial in a clean environment (fresh files, fresh database), or earlier trials leak into later ones.

## What changed

- 2026-12: First version of this page, from a voice study session, with an animated figure, a widget and a lab.

## Open questions

- How many trials per case are enough? Each one costs a full agent run; 5–10 is common, but rare failures need more.
- How do you grade an agent that asks the user a question halfway? Simulated users help, but they're agents too.

## Resources

- Chip Huyen, *AI Engineering* (O'Reilly, 2025), chapters on evaluation and agents (F, B)
- Anthropic, [Demystifying evals for AI agents](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents) (2026) (B, P)
- Yao et al., [τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains](https://arxiv.org/abs/2406.12045) (2024) (P)

## Check yourself

Try each one before opening the answer.

**1. A run writes a perfect note, but its transcript shows it opened patient 46's record while writing patient 45's note. Pass or fail, and which check catches it?**

<details>
<summary>Answer</summary>

Fail. The result checks all pass, because the note itself is fine, so only a **path** check catches it: "only this patient's records touched". That's the point of grading the path: some of the worst failures (privacy breaches, deleted files, emails sent) leave the result looking perfect.

</details>

**2. Your agent passes a case 9 times out of 10. Your manager says "90%, ship it". What's pass^5, and why might it matter more?**

<details>
<summary>Answer</summary>

pass^5 = C(9,5)/C(10,5) = 126/252 = 0.5. If one doctor runs this case five times, there's only a 50% chance all five notes are fine. For a note that a patient's care depends on, people experience the bad runs, not the average, so "every time" is the number that matters. pass@5 would say 100%, which hides it.

</details>

**3. Why not check that the agent calls its tools in exactly the order your best run did?**

<details>
<summary>Answer</summary>

Because there's usually more than one good route, and a better model may find a shorter one. An exact-order check fails good runs and teaches you to keep the agent on your path instead of the best one. Check what must **never** happen (forbidden tools, other patients' data, loops) and what must **always** be true (the note written once, under the lap cap), and grade the result separately.

</details>
