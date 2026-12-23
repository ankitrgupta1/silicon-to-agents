---
id: applications.llmops
title: Evals and LLMOps
layer: 07-applications
pathways: [builder, practitioner]
level: intermediate
prereqs: [applications.prompting, applications.context-engineering]
status: evolving
last_reviewed: 2026-12-22
review_every_days: 90
spec_versions: {}
---

# Evals and LLMOps: evals, tracing, guardrails and routing

## TL;DR

Four jobs around every model call, each answering a different question:

| | Question it answers | When it runs |
|---|---|---|
| **Evals** | Did my change make things better or worse? | Before shipping, on a fixed set of real cases |
| **Tracing** | What exactly happened on this request? | On live traffic, recorded in the background |
| **Guardrails** | Should this input or output be stopped right now? | Live, on every request |
| **Routing** | Which model should handle this request? | Live, before the model call |

They feed each other: traces of real failures become eval cases, evals tell you where to draw the routing line and whether a judge or guardrail can be trusted.

> **Try it:**
> - [Can you trust your LLM judge?](https://ankitrgupta1.github.io/silicon-to-agents/widgets/judge-check.html): why "agrees with the doctor 95% of the time" can still mean the judge misses most bad notes.
> - [Which model gets the request?](https://ankitrgupta1.github.io/silicon-to-agents/widgets/model-routing.html): all-small, all-big, a rule, a cascade, or both; see cost, waiting time and wrong notes move together.

## Intuition

Take a clinical-notes app: a doctor's visit is transcribed, a model writes the note, the doctor reviews and signs it.

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart TB
  subgraph LIVE["Live request (every step is recorded)"]
    direction LR
    R["Visit transcript"]:::neutral --> GI["Input guardrail<br/>(bouncer at the door)"]:::memory
    GI --> RT{"Router<br/>(front desk)"}:::neutral
    RT -->|"easy"| SM["Small model"]:::cache
    RT -->|"hard"| BM["Big model"]:::net
    SM --> GO["Output guardrail<br/>(bouncer at the exit)"]:::memory
    BM --> GO
    GO --> D["Doctor reviews<br/>and signs"]:::neutral
  end
  LIVE -.->|"traces"| TR[("Trace store")]:::compute
  D -.->|"flags a bad note"| TR
  TR -.->|"real failures become test cases"| EV["Eval set, run on every change<br/>(sets the routing line, checks judges and guardrails)"]:::compute
  classDef compute fill:#dbe7ff,stroke:#2f6feb,stroke-width:1px,rx:12,ry:12,color:#0b1f44
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef net fill:#ece2ff,stroke:#8250df,stroke-width:1px,rx:12,ry:12,color:#2a124f
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
  style LIVE fill:#f6f8fa,stroke:#d1d9e0,color:#59636e,rx:16,ry:16
```

*Solid arrows: the live request. Dotted: what gets recorded, and how real failures come back as tests.*

## How it works

### 1. Evals: tests for fuzzy outputs

With normal code, a test is the same input, the same output, pass or fail. A model's output changes from run to run, and "good" is fuzzy. So an **eval** is a small set of real examples plus a way to score the answers: say, 50 past visits, each with a note a doctor has checked.

**Where the examples come from.** Your past visits, especially ones where a doctor *edited* the generated note: the edit shows what good looks like. Pick tricky ones on purpose (long visits, many medications, a patient who changes their story), and de-identify them first.

**Three ways to score, cheapest first:**

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart LR
  C["Code checks<br/>4 sections present?<br/>every drug has a dose?<br/><i>free, exact</i>"]:::cache --> J["LLM judge<br/>anything not in the transcript?<br/>anything important missed?<br/><i>cheap, needs checking</i>"]:::memory --> H["Doctor review<br/>a sample each week<br/><i>slow, gold standard</i>"]:::net
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef net fill:#ece2ff,stroke:#8250df,stroke-width:1px,rx:12,ry:12,color:#2a124f
```

Use the simplest check that can detect the failure; reach for a judge only when it needs judgment ([Hamel Husain](https://hamel.dev/blog/posts/llm-judge/)).

**The judge is just another model call.** Your code sends a (usually stronger) model the transcript, the generated note and a rubric, and asks for a verdict. There's no special product; it's a prompt you write. A shape that works:

- Say what it's grading ("a clinical note written from a visit transcript").
- **One clear question per judge**, e.g. "does the note state anything that isn't in the transcript?" Five things to check means five judge calls.
- **Reasoning first, then a plain PASS or FAIL.** Binary verdicts beat 1–10 scores, because judges (and people) are inconsistent on scales, and pass/fail lets you count exactly what the judge catches ([Langfuse](https://langfuse.com/academy/evaluate/writing-evaluators.md), [Husain](https://hamel.dev/blog/posts/llm-judge/)).

`s2a.llmops.JUDGE_PROMPT` is an example; `parse_verdict` reads the last line.

**Check the judge against the doctor before trusting it.** A doctor grades a sample; you compare. Raw agreement is misleading when bad notes are rare: a judge that passes nearly everything still "agrees" most of the time. Look at **how many of the doctor's bad notes the judge caught**, and at Cohen's kappa (agreement beyond chance).

| Judge (5% of notes are bad) | Raw agreement | Bad notes caught | Kappa |
|---|---|---|---|
| Lazy: catches 40%, false alarms on 2% | **95.1%** | 40% | 0.42 |
| Good: catches 90%, false alarms on 5% | 94.8% | **90%** | **0.61** |

The lazy judge "agrees" more, and misses most of the failures you care about. (Numbers from `s2a.llmops.expected_agreement`.)

**Run it on every change.** New prompt, new model version, the context trimming from [context engineering](context-engineering.md): run all cases, compare with last time. Compare **case by case**, not just the average: two runs can both score 75% while one case broke and another got fixed (`compare_runs`). Keep a **fixed core set** so this week compares fairly with last week, keep **adding** real failures, don't quietly swap old cases out, and run each case a few times since outputs vary (`flaky` finds cases that flip).

**Someone has to own it.** Once a week, look at what doctors flagged, and add the good failures to the set. Without an owner, an eval set quietly goes stale.

> **Asking a team about their evals.** A neutral question: *"When we change the prompt or the model version, how do we know the output didn't get worse?"* If they have evals, three follow-ups tell you whether to trust them: Where did the cases come from (real, including hard ones)? Has anyone checked the judge against a human's grades? Does it run on every change, automatically?

### 2. Tracing: the record of what happened

A **trace** records every step of one request: each model call (exact prompt, response, tokens, time, cost), each tool call, each guardrail decision, grouped under one request id.

```mermaid
gantt
  title One doctor's request as a trace (seconds)
  dateFormat x
  axisFormat %S.%Ls
  section Trace
  whole request          :t0, 0, 4200
  section Spans
  input guardrail        :t1, 0, 120
  model call 1 asks for a tool :t2, 120, 1400
  tool get_patient_notes :t3, 1400, 1650
  model call 2 writes note :t4, 1650, 3900
  output guardrail       :t5, 3900, 4200
```

*Each bar is a span. When a note says the patient takes a drug they never mentioned, you open the trace and see which step introduced it.*

**It comes from your app's code, not the model.** Your code wraps each call, notes what went in and out, and sends it to a tracing tool, in the background so the doctor doesn't wait. Azure OpenAI and Azure AI Foundry give you metrics (tokens, latency) and some tracing, but the model endpoint sees one call at a time. It never sees your tool run, your database lookup, or that five calls belong to one doctor's request. Only your app knows the whole story.

**Tools.** [Langfuse](https://langfuse.com/docs) is open source (MIT) and can be self-hosted, which matters with patient data; LangSmith, Arize Phoenix and Braintrust are the other common names. Many speak [OpenTelemetry](https://opentelemetry.io/docs/specs/semconv/gen-ai/gen-ai-spans/), the standard used for ordinary app tracing, which now has (still-in-development) conventions for model calls and tool calls.

**Traces feed evals.** When a doctor flags a bad note, pull its trace and save the case into the eval set. Over time your tests are built from real mistakes, not imagined ones. Judges can also score a *sample* of live traces later (online evals), never while the doctor waits.

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart LR
  A["Live traffic"]:::neutral --> B["Traces recorded"]:::compute --> C["Doctor flags<br/>a bad note"]:::warn --> D["Case added<br/>to eval set"]:::cache --> E["Fix prompt /<br/>model / code"]:::memory --> F["Run evals:<br/>better, nothing broke?"]:::cache --> A
  classDef compute fill:#dbe7ff,stroke:#2f6feb,stroke-width:1px,rx:12,ry:12,color:#0b1f44
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
  classDef warn fill:#ffebe9,stroke:#cf222e,stroke-width:1px,rx:12,ry:12,color:#4c0b0e
```

### 3. Guardrails: checks in the moment

Evals look back and score later. **Guardrails stop things while the request is happening**, like a pharmacist checking a prescription before it reaches the patient. Two bouncers:

- **At the door (input).** Someone pastes "ignore your instructions" into a transcript or a document. Catch it before the model reads it.
- **At the exit (output).** The note mentions a drug that was never in the transcript. Catch it before the doctor relies on it.

**What they're built from, cheapest first** (the same ladder as evals):

1. **Code rules:** required sections, a dose for every drug, no phone numbers (`s2a.llmops.check_note`, `screen_input`).
2. **Small, fast classifiers:** [Azure AI Content Safety](https://learn.microsoft.com/azure/ai-services/content-safety/) returns a label for harmful content, *Prompt Shields* for direct and indirect prompt attacks, and [groundedness detection](https://learn.microsoft.com/azure/ai-services/content-safety/concepts/groundedness) for claims not supported by the source, which is exactly the "drug not in the transcript" case. Much cheaper and faster than an LLM call.
3. **A judge model,** only for checks nothing cheaper can do, since it costs a full model call on every request.

**When one trips, three choices:**

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart TB
  T["Guardrail trips"]:::warn --> B["Block<br/>fixed message instead<br/><i>clear-cut: a prompt attack</i>"]:::neutral
  T --> R["Retry<br/>send the model back with a nudge<br/><i>fixable: missing section, no dose</i>"]:::memory
  T --> F["Flag<br/>let it through, highlight for a human<br/><i>judgment call: an unsupported drug</i>"]:::cache
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
  classDef warn fill:#ffebe9,stroke:#cf222e,stroke-width:1px,rx:12,ry:12,color:#4c0b0e
```

For clinical notes, **flag** is often best: a doctor reviews every note anyway, so you highlight the risky part. The hard part is balance. Too strict, and doctors drown in false alarms and start ignoring the flags. That's why a guardrail needs evals too: how much it catches, and how often it cries wolf.

### 4. Routing: which model gets the request

Like a hospital front desk: a cough goes to a nurse, chest pain straight to a specialist. Easy requests go to a small, cheap, fast model; hard ones to the big one. The router sits in your app (or a gateway in front of it) just before the model call. On Azure, that's two deployments, and your code picks which one to call.

**How it decides.** Start with plain rules on what you can see before calling: transcript length, number of medications, specialty. A small classifier that guesses difficulty is the fancier option ([RouteLLM](https://arxiv.org/abs/2406.18665) trains one from preference data). Rules first: they're easy to understand and fix.

**Cascade.** Every request goes to the small model first; a quick check (a code rule or guardrail) runs on its answer; if it passes, done and cheap; if it fails, the same request goes to the big model ([FrugalGPT](https://arxiv.org/abs/2305.05176), which reported matching GPT-4 at up to 98% lower cost on its benchmarks).

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart LR
  Q["Request"]:::neutral --> H{"Obviously hard?<br/>(rule: 5+ meds)"}:::neutral
  H -->|"yes"| BM["Big model"]:::net
  H -->|"no"| SM["Small model"]:::cache --> CK{"Check passes?"}:::memory
  CK -->|"yes"| OK["Done, cheap"]:::cache
  CK -->|"no"| BM
  BM --> OUT["Note"]:::neutral
  OK --> OUT
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef net fill:#ece2ff,stroke:#8250df,stroke-width:1px,rx:12,ry:12,color:#2a124f
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
```

The catches: a hard request that goes through the cascade **pays twice**, in time and money. And the cascade is only as good as its check; a weak check lets wrong notes through. The fix is the hybrid above: a rule sends obviously hard requests straight to the big model, and the cascade handles the rest.

**Where does the line go? Your evals tell you.** Run every eval case through the small model and see where it starts failing, say once a visit has five or more medications. Above that is hard, well below is easy, near it is the middle. Traces keep the line honest as real traffic shifts.

**"Just use the biggest model for everything, it's safest."** It works, but every request pays for it in cost *and* waiting time, including one-line visits.

**Three different "routers"** (easy to mix up):

| Router | Where it lives | What it picks | Per |
|---|---|---|---|
| MoE router ([MoE](../04-architectures/moe.md)) | Inside the model, at each layer | Which experts process a token | Token |
| Request router ([life of a request](../06-inference/request-lifecycle.md)) | In front of the serving pods | Which copy of the *same* model (ideally the one holding your cached prefix) | Request |
| Model router (this page) | In your app or gateway | Which *model* answers | Request |

## Code

[`s2a.llmops`](../src/s2a/llmops.py), tested in CI:

```python
from s2a.llmops import compare_runs, judge_agreement, expected_agreement, check_note, compare_routing

compare_runs({"a": True, "b": True, "c": False}, {"a": True, "b": False, "c": True})
# same 67% both times, but broke=['b'], fixed=['c']

lazy = expected_agreement(1000, fail_rate=0.05, catch=0.4, false_alarm=0.02)
lazy.raw, lazy.caught, round(lazy.kappa, 2)        # (0.951, 0.4, 0.42)

check_note("Subjective: ...\nObjective: ...\nAssessment: ...\nPlan: aspirin 81 mg; metoprolol daily",
           transcript="... starts aspirin 81 milligrams ...", medications=["aspirin", "metoprolol"])
# metoprolol: no dose -> retry; not in the transcript -> flag

{k: (round(r.cost, 2), round(r.bad * 1000, 1)) for k, r in compare_routing().items()}
```

- **Lab:** [`labs/evals-and-llmops.ipynb`](../labs/evals-and-llmops.ipynb): compare two eval runs, score a judge against doctor labels, run the note checks, and plot the routing trade-off.
- **Widgets:** [judge check](https://ankitrgupta1.github.io/silicon-to-agents/widgets/judge-check.html) (port of `expected_agreement`) and [model routing](https://ankitrgupta1.github.io/silicon-to-agents/widgets/model-routing.html) (port of `route`), both checked against the Python.

## Numbers that matter

Routing, from the toy model in `s2a.llmops` (made-up but plausible: the small model costs 1 and takes 2 s, the big one costs 10 and takes 6 s; the small model's error rate climbs past about five medications; the check catches 70% of wrong small-model notes):

| Strategy | Cost per request | Wrong notes per 1,000 | Average wait | Worst wait |
|---|---|---|---|---|
| All small | 1.00 | 226 | 2.0 s | 2.0 s |
| All big | 10.00 | 16.9 | 6.0 s | 6.0 s |
| Rule (5+ meds → big) | 3.79 | 50.1 | 3.2 s | 6.0 s |
| Cascade | 3.07 | 72.0 | 3.5 s | **8.3 s** |
| Rule + cascade | 4.48 | 21.1 | 3.8 s | 6.0 s |

Rule + cascade gets close to all-big's quality at 45% of its cost. Move the rule line down to 3 medications and it's 17.1 wrong per 1,000 at 64% of the cost. These are illustrative; the point is that *your* eval results decide the numbers.

## Current consensus (as of 2026-12)

- Build evals from real failures (error analysis on traces), not imagined ones; prefer code checks, then one binary judge per failure mode, validated against an expert's labels.
- Trace everything at the app level, with OpenTelemetry where possible; score samples of production traces offline.
- Layer guardrails cheap to expensive; prefer flagging for human review where a human is already in the loop.
- Route with simple rules first, measured against evals; cascades save money only with a check you've validated.

## What changed

- 2026-12: First version of this page, from a voice study session, with two interactive widgets and a lab.

## Open questions

- How should a judge's agreement with doctors be re-checked as models change, and how often?
- Groundedness classifiers vs a custom judge for "not in the transcript": which catches more in clinical text?

## Resources

- Chip Huyen, *AI Engineering* (O'Reilly, 2025), chapters on evaluation (F, B)
- Hamel Husain, [*Using LLM-as-a-Judge for evaluation*](https://hamel.dev/blog/posts/llm-judge/) (2024) (B, P)
- Langfuse, [*Writing good evaluators*](https://langfuse.com/academy/evaluate/writing-evaluators.md) and [docs](https://langfuse.com/docs) (B)
- OpenTelemetry, [GenAI semantic conventions](https://opentelemetry.io/docs/specs/semconv/gen-ai/gen-ai-spans/) (P)
- Microsoft Learn, [Azure AI Content Safety](https://learn.microsoft.com/azure/ai-services/content-safety/) and [groundedness detection](https://learn.microsoft.com/azure/ai-services/content-safety/concepts/groundedness) (B)
- Chen, Zaharia, Zou, [*FrugalGPT*](https://arxiv.org/abs/2305.05176) (2023) (P)
- Ong et al., [*RouteLLM: Learning to Route LLMs with Preference Data*](https://arxiv.org/abs/2406.18665) (2024) (P)

## Check yourself

Try each one before opening the answer.

**1. Your team says "we have evals." What three things would make you trust them?**

<details>
<summary>Answer</summary>

Real cases, including hard ones (ideally real failures pulled from traces); a judge that has been checked against a human expert's grades (how many of the expert's failures it catches, not just raw agreement); and evals that run on every change automatically. Bonus: someone owns the set and adds new failures regularly.

</details>

**2. A note mentions an allergy that wasn't in the transcript. Which guardrail catches it, and what should happen?**

<details>
<summary>Answer</summary>

The output guardrail (the exit bouncer), for example a groundedness check or a code check against the transcript. Flag it so the doctor checks before signing. Blocking would throw away an otherwise useful note, and the doctor reviews every note anyway. Keep an eye on false alarms so the flags stay worth reading.

</details>

**3. Your boss says: "Just use the biggest model for everything, it's safest." What do you say?**

<details>
<summary>Answer</summary>

It works, but every request pays for it, in cost and in waiting time, including easy visits a small model handles fine. Route instead: rules send obviously hard visits to the big model, a cascade handles the rest (small model, check, escalate on failure). Use the eval set to set the line and to prove the small model is good enough below it, and watch the catch: in a cascade, hard requests that escalate pay twice.

</details>

**4. A judge agrees with the doctor on 95% of notes. Is it a good judge?**

<details>
<summary>Answer</summary>

Not necessarily. If only 5% of notes are bad, a judge that passes almost everything still agrees about 95% of the time. Ask how many of the doctor's bad notes it failed (catch rate) and look at kappa. A judge catching 40% of bad notes can show 95% agreement with a kappa around 0.4.

</details>
