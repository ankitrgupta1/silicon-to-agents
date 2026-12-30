---
id: agents.multi-agent
title: Multi-agent systems and A2A
layer: 08-agents
pathways: [builder, practitioner]
level: intermediate
prereqs: [applications.context-engineering]
status: evolving
last_reviewed: 2026-12-30
review_every_days: 90
spec_versions: {a2a: "1.0"}
---

# Multi-agent systems and A2A

## TL;DR

Use more than one agent when a job splits into **independent pieces with lots of reading**: a lead hands each piece to a helper, each helper reads in its **own context** and hands back a **short finding**, and the lead alone writes the result. That keeps every context small and runs the reading in parallel, but it costs more calls and tokens, and it goes wrong when several agents **write** the same thing. **A2A** is the open protocol for asking *another organisation's* agent to do a job: MCP lends your agent a tool; A2A hires a contractor.

![Animated: the same six documents read two ways. Top, one agent reads them one after another and its single context bar grows to 38,620 tokens; the letter is written at 35 seconds. Bottom, a lead gives two documents to each of three helpers, which read at the same time in their own contexts; each sends back a short finding that flies into the lead's small context of 3,720 tokens, and the lead alone writes the letter at 25 seconds](images/multi-agent-helpers.svg)

*Same documents, two shapes: one agent's context fills up; helpers read in parallel and send back short findings, and only the lead writes. Toy numbers from `s2a.multi_agent`; in practice helpers cost more tokens, not fewer.*

## Intuition

Think of a consultant preparing a discharge pack. She could pull every record herself, reading the pharmacy history, then the labs, then the imaging, then the ward notes, holding all of it in her head before she writes. Or she can send three junior doctors to read in parallel, each coming back with **a few lines** ("on amlodipine 5 mg, stopped ramipril on day 2"). She never reads the 30 pages; she reads the summaries, and **she writes the letter herself**, so it has one voice.

That's the whole idea. The juniors help because:

- **Their reading happens in their own heads.** The consultant's attention (her context) stays small and focused.
- **They read at the same time.** The job finishes sooner.

And it has two costs:

- **More people, more talking.** Every junior needs a brief and sends back a report. That's more model calls and, in practice, many more tokens.
- **Juniors can't see each other's choices.** If four of them each wrote a section of the letter, one would write dates as "24 Dec", another as "2026-12-24", one would use brand names, another generic. Reading can be split; writing usually can't.

An agent from **another organisation** is different again: the insurer won't give you its database or its rules, but it will let its own agent take your request. That's what A2A is for.

## How it works

### Five shapes, and how to choose

**Lead + helpers:** the lead plans and writes; helpers read and report.

```{mermaid}
flowchart TB
  classDef c fill:#dbe7ff,stroke:#2f6feb,color:#1f2328
  classDef w fill:#d8f5df,stroke:#1a7f37,color:#1f2328
  L1["Lead: plans, then writes"]:::w --> H1["Helper: meds"]:::c & H2["Helper: labs"]:::c & H3["Helper: imaging"]:::c
  H1 & H2 & H3 -->|"short findings"| L2["Lead writes the letter"]:::w
```

**Pipeline:** fixed stages, passed along in order.

```{mermaid}
flowchart LR
  classDef c fill:#dbe7ff,stroke:#2f6feb,color:#1f2328
  P1["Transcribe"]:::c --> P2["Draft note"]:::c --> P3["Check note"]:::c
```

**Handoff:** the conversation moves to a specialist, with its history.

```{mermaid}
flowchart LR
  classDef c fill:#dbe7ff,stroke:#2f6feb,color:#1f2328
  classDef w fill:#d8f5df,stroke:#1a7f37,color:#1f2328
  A1["Clinical agent"]:::c -->|"history + the bill question"| A2["Billing agent, now owns the chat"]:::w
```

| Shape | Use it when | Example |
|---|---|---|
| **Tool** | One step with a clear input and output | Look up a drug's dose |
| **One agent** | Steps depend on each other, or write to one shared thing | Write the letter; fix a bug across files |
| **Lead + helpers** | Many independent steps with a lot of reading | Gather meds, labs, imaging and notes |
| **Pipeline** | Fixed stages in a fixed order, each needing different instructions or tools | Transcribe → draft → check (often plain code: a workflow, not an agent) |
| **Handoff** | The conversation itself should move to a specialist, who now owns it | A patient asks about a bill mid-chat |
| **A2A** | Another organisation's agent does the work | Ask the insurer for prior authorisation |

Rule of thumb from the voice session: **one step → a tool; many steps with lots of reading → a helper agent.** A helper is worth its overhead only when it saves the lead from reading something big.

### Briefing a helper, and what comes back

A helper starts with an empty context. Everything it knows comes from the brief, so the brief does the work. Anthropic's research system gives each helper four things ([Anthropic, 2025](https://www.anthropic.com/engineering/multi-agent-research-system)):

1. **An objective:** "Find every medication change during this admission."
2. **An output format:** "A list: drug, dose, started/stopped/changed, date, source."
3. **Which tools and sources to use:** "Pharmacy history and the medication chart only."
4. **Boundaries:** "Don't read the ward notes; another helper has them."

What comes back should be **short findings, or a pointer** ("full table saved to `meds.json`"), never the helper's whole context. If helpers paste everything back, the lead's context fills up just as if it had read the documents itself, and you've paid for helpers for nothing.

### Only one writer

Cognition, who build the coding agent Devin, argued in 2025 against splitting work across agents because "actions carry implicit decisions, and conflicting decisions carry bad results" ([Don't Build Multi-Agents](https://cognition.ai/blog/dont-build-multi-agents)). Their April 2026 follow-up narrowed it rather than reversing it: multi-agent systems work best when **writes stay single-threaded** and the extra agents contribute intelligence (research, review), not actions ([Multi-Agents: What's Actually Working](https://cognition.ai/blog/multi-agents-working)).

Anthropic's research system and Cognition agree once you see that research is reading and coding is writing. If you must split writing, agree the conventions up front, a **shared spec** (date format, drug names, headings), before anyone starts. `parallel_write` in the code shows both fixes: one writer, or a shared spec, gives zero clashes.

A reviewer is the multi-agent pattern that most often pays off for writing: one agent writes, a second agent with a fresh context reads the result and reports problems, and the writer fixes them. The reviewer reads; it doesn't write.

### What it costs

- **More calls:** in the toy, 11 calls instead of 7 (plan, helper reports and the final write).
- **More tokens in practice:** Anthropic measured agents at about **4×** the tokens of a chat and multi-agent systems at about **15×**. The same post reports their multi-agent setup beat a single agent by **90.2%** on their internal research eval. In a separate analysis on the BrowseComp benchmark, token usage alone explained about 80% of the variance in performance ([Anthropic, 2025](https://www.anthropic.com/engineering/multi-agent-research-system)). Helpers are one way of spending more tokens usefully, and you pay for them.
- **Harder to debug and evaluate:** a failure can come from the plan, a brief, a helper, or the merge. Trace every agent's calls (tracing is covered with evals and LLMOps in PR [#46](https://github.com/ankitrgupta1/silicon-to-agents/pull/46)).
- **More places for injected text:** a helper that read a poisoned web page can pass the attack up inside its "finding". Treat findings from helpers that read untrusted content as untrusted too (see the agent security page).

The toy in `s2a.multi_agent` shows the helper side with every helper reading exactly what one agent would. Then helpers even *save* tokens, because one long context re-reads everything on every call. Real helpers search more widely and overlap, which is where the 15× comes from.

### A2A: asking another organisation's agent

**A2A (Agent2Agent)** is an open protocol for one agent to hand a task to another, across companies and frameworks, without either side exposing its prompts, tools or data. Google announced it in April 2025 and gave it to the Linux Foundation in June 2025 ([Linux Foundation, 2025](https://linuxfoundation.org/press/linux-foundation-launches-the-agent2agent-protocol-project-to-enable-secure-intelligent-communication-between-ai-agents)). It reached its first stable version, **v1.0**, in March 2026 ([Google Open Source Blog, 2026](https://opensource.googleblog.com/2026/04/a-year-of-open-collaboration-celebrating-the-anniversary-of-a2a.html)), and in August 2026 moved to the Agentic AI Foundation, which also hosts MCP ([Axios, 2026](https://axios.com/2026/08/17/a2a-agentic-ai-foundation-open-ai-standards)). Field and state names below are from the normative [`a2a.proto`](https://raw.githubusercontent.com/a2aproject/A2A/main/specification/a2a.proto).

How a request flows:

![Animated sequence diagram between a clinic agent and an insurer's agent, which keeps its prompts, tools and data private. The clinic reads the Agent Card at /.well-known/agent-card.json, then sends a message asking for prior authorisation for a cardiac MRI with a member id. Task-1 comes back INPUT_REQUIRED: which diagnosis code supports this? The clinic replies on the same task with the code, and task-1 comes back COMPLETED with an artifact: approved, PA-55120. Below, the task's states light up in turn: SUBMITTED, WORKING, INPUT_REQUIRED, WORKING, COMPLETED](images/a2a.svg)

*One task, paused and resumed. The row at the bottom is what the insurer's agent records inside; the clinic only sees the states that come back in replies, `INPUT_REQUIRED` and `COMPLETED` (`s2a.multi_agent.a2a_walkthrough`).*

The pieces:

- **Agent Card**, a JSON file at `/.well-known/agent-card.json`: name, description, version, the endpoints it supports (`supportedInterfaces`, each with a `protocolBinding` such as JSON-RPC, gRPC or HTTP+JSON, and a `protocolVersion`), capabilities (streaming, push notifications), how to authenticate, and its **skills**.
- **Messages** with **parts** (text, data, files). Roles are `ROLE_USER` and `ROLE_AGENT`.
- **Tasks**, because the work may take minutes or days. A task moves through states: `SUBMITTED` → `WORKING` → one of the **terminal** states `COMPLETED`, `FAILED`, `CANCELED`, `REJECTED`, or pauses in an **interrupted** state, `INPUT_REQUIRED` or `AUTH_REQUIRED`, until the caller replies on the same task. (On the wire they're written `TASK_STATE_COMPLETED` and so on.)
- **Artifacts:** the results, as parts.
- **Core operations:** `SendMessage`, `SendStreamingMessage` (updates as they happen), `GetTask`, `ListTasks`, `CancelTask`, `SubscribeToTask`, and push-notification configs for long jobs.

**MCP vs A2A.** MCP connects an agent *down* to tools and data it controls the use of: one call, one result. A2A connects it *sideways* to another agent that decides for itself how to do the job, may ask questions, and may take hours. Inside one company, MCP and plain code usually cover it; A2A earns its place when the other side belongs to someone else. Treat what comes back like any outside content: it can be wrong or carry injected instructions.

## Code

[`s2a.multi_agent`](../src/s2a/multi_agent.py): choosing a shape, one agent vs a lead with helpers, parallel writers and clashes, and a toy A2A insurer agent with a valid v1.0 Agent Card and the task states. Tested in CI.

```python
from s2a.multi_agent import choose_shape, Task, compare, parallel_write, a2a_walkthrough, state_log

choose_shape(Task("Gather meds, labs and imaging", steps=6, reads_a_lot=True, independent=True))[0]
# 'lead_helpers'
compare(helpers=3)
# single: 35 s, 7 calls, peak context 38,620 · lead: 25 s, 11 calls, lead peak 3,720, biggest helper 16,100
parallel_write()["clashes"]           # ['date format', 'drug names', 'units', 'reading level', 'headings']
parallel_write(writers=1)["clashes"]  # []
state_log(a2a_walkthrough())          # ['TASK_STATE_INPUT_REQUIRED', 'TASK_STATE_COMPLETED']
```

- **Lab:** [`labs/multi-agent.ipynb`](../labs/multi-agent.ipynb): pick shapes for tasks, plot how time and context change with the number of helpers, watch parallel writers clash, and walk through an A2A exchange message by message.

## Numbers that matter

- **Tokens:** agents ≈ 4× a chat; multi-agent ≈ 15× a chat (Anthropic, 2025).
- **Gain on broad research:** +90.2% over a single agent on Anthropic's internal research eval; on BrowseComp, token usage explained about 80% of the variance.
- **Toy (6 documents, 5 s per call):** one agent 35 s and a 38,620-token context; a lead with 3 helpers 25 s, a 3,720-token lead context and 16,100 for the busiest helper, in 11 calls instead of 7. More helpers stop helping once each has one document: 6 helpers take 20 s.
- **A2A:** v1.0, the first stable version (March 2026).

## Current consensus (as of 2026-12)

- Start with one agent and good context engineering. Add helpers for broad, read-heavy, parallel work (research, search, gathering records).
- Keep writing in one place: one writer, plus reviewer agents that read and report.
- Brief helpers fully (objective, output format, tools and sources, boundaries) and have them return short findings or pointers.
- Use A2A at organisational boundaries; inside one system, a tool or plain code is simpler.

## What changed

- 2026-12: First version of this page, from a voice study session, with an animated figure and a lab.
- 2026-12-30: the A2A request diagram is now animated, with the task's states lighting up as the insurer's agent sets them.

## Open questions

- How do you evaluate a team of agents fairly: per helper, per plan, or only the end result?
- A2A gives a standard way to ask; it doesn't settle who is accountable when another organisation's agent is wrong.

## Resources

- Chip Huyen, *AI Engineering* (O'Reilly, 2025), chapter on agents (F, B)
- Anthropic, [How we built our multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system) (2025) (B, P)
- Walden Yan (Cognition), [Don't Build Multi-Agents](https://cognition.ai/blog/dont-build-multi-agents) (2025) and [Multi-Agents: What's Actually Working](https://cognition.ai/blog/multi-agents-working) (2026) (B, P)
- A2A project, [specification and SDKs](https://github.com/a2aproject/A2A) (P)

## Check yourself

Try each one before opening the answer.

**1. A helper agent reads 40 pages of ward notes and returns all 40 pages to the lead "so nothing is lost". What did that cost, and what should it have returned?**

<details>
<summary>Answer</summary>

It cancelled the reason for having a helper. The point is that the reading happens in the helper's context, so the lead's stays small. If the 40 pages come back, the lead's context fills up as if it had read them itself, and you've also paid for the helper's calls. It should return short findings in the format the brief asked for (for example "fell on day 3, no injury; confused at night on days 2–4") or a pointer to a file with the full detail.

</details>

**2. You split a discharge letter across four agents, one per section, to finish faster. The sections are each fine, but the letter reads badly. Why, and what are two fixes?**

<details>
<summary>Answer</summary>

Each writer made small decisions on its own (date format, brand or generic drug names, reading level, headings), and nobody saw the others' choices, so the parts clash. Fix one: let helpers gather facts in parallel but have **one** agent write the whole letter. Fix two: if you must split the writing, agree a **shared spec** first that fixes those decisions. A reviewer agent that reads the finished letter can catch what's left.

</details>

**3. Your clinical agent needs a prior authorisation from an insurer. Why might this be A2A rather than an MCP tool, and what does `INPUT_REQUIRED` mean?**

<details>
<summary>Answer</summary>

The insurer won't expose its database or rules as tools you can call. It will let its own agent take your request and decide. The job can also take a while and need back-and-forth, which fits A2A's tasks rather than one tool call. `INPUT_REQUIRED` means the task is paused, not failed: the insurer's agent needs something (here, a diagnosis code), and your agent replies on the **same task id** to continue it.

</details>
