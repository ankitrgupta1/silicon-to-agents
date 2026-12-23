---
id: agents.agent-loop
title: The Agent Loop
layer: 08-agents
pathways: [builder]
level: intro
prereqs: [applications.prompting, applications.rag]
status: evolving
last_reviewed: 2026-12-22
review_every_days: 120
---

# The Agent Loop

## TL;DR

An agent is a model in a loop with tools. You describe the tools; the model replies either with an answer or with a **tool call** (a tool name plus arguments); your code runs the tool and sends the result back; repeat until the model answers. The model never executes anything itself, so the code around it decides what's safe: validating arguments, turning failures into messages the model can react to, asking a human before risky actions, and capping the number of steps. Each step re-sends the whole conversation, so long runs get expensive fast without prompt caching.

> **Try it:** [The agent loop, lap by lap](https://ankitrgupta1.github.io/silicon-to-agents/widgets/agent-loop.html): step through a clinical-note agent when everything works, when the model forgets a dose, when it keeps getting it wrong, when the database is down, when it never says done, and the same job as a workflow.

## Intuition

On its own, a model can only produce text from what it already knows. Give it tools and it can look things up, calculate exactly, and act: search documents, run code, call an API, edit a file.

Or picture a painter with a to-do list: do a step, step back, look at the canvas, decide the next step, until they say "done".

Picture a very capable colleague working through a ticket, where every action goes through you. They say "please search the docs for X". You do it and hand back the result. They read it and say "now run this calculation", and so on, until they write the final answer. That back-and-forth is the agent loop. "Agent" doesn't mean anything more mysterious than this; the interesting part is how well the model chooses its next step.

## How it works

```text
messages = [system, user question]
loop (at most N model calls):                       # lap cap, in your code
    response = model(messages, tool_descriptions)
    if response has tool calls:                      # finish_reason == "tool_calls"
        for each tool call:
            result = run the tool (or a specific error message)
            messages += [the call, the result]
        continue
    problems = exit_check(response.text)             # finish_reason == "stop": the model thinks it's done
    if no problems:          return response.text
    if fix laps used up:     return response.text, flagged for a human
    messages += [one message saying exactly what failed and what to do]
```

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart TB
  S["Request + tool menu"]:::neutral --> M["Call the model"]:::net
  M --> F{"finish_reason?"}:::neutral
  F -->|"tool_calls"| T["Your code runs the tools<br/>(retries blips, reports failures specifically)"]:::compute
  T --> M
  F -->|"stop"| C{"Exit check<br/>code rules, judge, tests"}:::memory
  C -->|"pass"| D["Return the answer"]:::cache
  C -->|"fail"| FB["Add one specific message:<br/>what failed, what to do"]:::memory
  FB --> M
  C -->|"fail, fix laps used up"| FL["Return it flagged<br/>for a human"]:::memory
  M -.->|"lap cap hit"| X["Stop"]:::warn
  classDef compute fill:#dbe7ff,stroke:#2f6feb,stroke-width:1px,rx:12,ry:12,color:#0b1f44
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef net fill:#ece2ff,stroke:#8250df,stroke-width:1px,rx:12,ry:12,color:#2a124f
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
  classDef warn fill:#ffebe9,stroke:#cf222e,stroke-width:1px,rx:12,ry:12,color:#4c0b0e
```

*Purple: the model decides. Everything else is your code: it runs the tools, checks the answer and enforces both caps.*

### Tool calling

1. **Describe each tool**: a name, a description of what it does and when to use it, and a JSON schema for its arguments. This is all the model sees.
2. **The model emits a structured call**, such as `{"name": "search_docs", "arguments": {"query": "KV cache size"}}`. Models are fine-tuned to produce these in a dedicated format, often with structured-output constraints underneath (see [Prompting](../07-applications/prompting.md)).
3. **Your code executes it**: look up the tool, validate the arguments, run it.
4. **The result goes back** as a tool message, linked to the call by an ID, and the model takes its next step.

Models can request several calls in one turn when they're independent, such as three searches at once, which saves round trips.

### Reason, then act

The ReAct pattern interleaves reasoning with actions: think about what's needed, call a tool, read the result, think again. Modern models do this natively, often writing a short plan before each call. It lets the model use one result to decide the next step, which a single retrieval pass (plain [RAG](../07-applications/rag.md)) can't.

### What the surrounding code must handle

- **Errors as messages.** An unknown tool, a bad argument or a crashing tool should come back to the model as an error result, not stop the program. Models are good at reading an error and retrying correctly.
- **Validation.** Check arguments against the schema before running anything.
- **Approval for consequential actions.** Sending email, spending money, deleting data: require a human's OK, or limit the tool's power.
- **A step limit.** Models sometimes loop. Always cap the steps (and time and cost).
- **Never `eval` model output.** Treat arguments like untrusted user input. The lab's calculator parses arithmetic itself rather than running Python.

### When is it done?

**The model tells you**: when it thinks it's finished, it replies with plain text and `finish_reason` is `"stop"`, with no tool calls. But don't fully trust it to stop. A confused model can keep calling tools forever, so your code caps the laps (say 20 model calls; the local `agent.py` calls it `MAX_TURNS`). Hit the cap and you stop anyway, log it, and don't show a half-finished answer as if it were done.

### "Done" isn't the same as right: exit checks

The loop alone can't tell whether the answer is any good; "done" only means the model *thinks* so. So add a check at the exit, the same idea as an [output guardrail](../07-applications/llmops.md): before handing the answer over, code rules or a judge look at it.

- **Code rules** for what a pattern can catch: every drug has a dose, all four sections are there.
- **A judge model** for what needs understanding: did it miss the allergy the patient mentioned?
- **For coding agents, run the tests.** It's the best check there is, because it's real rather than another model's opinion. Failing output goes back into the loop.

If something fails, your code **collects every failure into one message** and adds it to the list, as if it were the user, then calls the model again:

> Your answer failed 2 checks:
> 1. azithromycin has no dose. The medication list says 500 mg.
> 2. The penicillin allergy in the transcript is missing.
>
> Fix these using only the information you have. If something isn't there, say so; don't invent it.

Be specific, like a good tool error: what failed and what to do. A bare "try again" gets you the same note back. The last line matters: "if it isn't there, say so" stops the model inventing a dose to pass the check. And **cap the fix laps** too (say two). If it still fails, stop looping and return the answer flagged for a human, like a guardrail flag.

### When a tool fails

Say the patient database is down.

1. **Retry in code first.** Simple blips (a timeout, a dropped connection) are retried by your code, with a short wait, before the model ever hears about it.
2. **If it still fails, tell the model specifically**, in the tool message with the same call id: what went wrong and what to do next. `"Error: get_transcript failed (database unavailable) after 3 tries. Don't guess the visit; tell the doctor the transcript is unavailable."` A bare "failed" is a trap: the model may retry the same call in a loop, or worse, make the notes up.
3. **The standing rule lives in the system prompt**: "Never invent patient data. If a tool fails, say so." The error message carries the specifics of *this* failure.

### Workflows versus agents

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart LR
  subgraph W["Workflow: your code fixes the steps"]
    direction TB
    w1["Code fetches transcript"]:::compute --> w2["Code fetches meds"]:::compute --> w3["One model call<br/>(no tools)"]:::net --> w4["Exit check<br/>(+ one fix lap)"]:::memory
  end
  subgraph A["Agent: the model picks each step"]
    direction TB
    a1["Model call"]:::net --> a2{"Which tool next?"}:::net --> a3["Code runs it"]:::compute --> a1
    a2 -->|"done"| a4["Exit check"]:::memory
  end
  W ~~~ A
  classDef compute fill:#dbe7ff,stroke:#2f6feb,stroke-width:1px,rx:12,ry:12,color:#0b1f44
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef net fill:#ece2ff,stroke:#8250df,stroke-width:1px,rx:12,ry:12,color:#2a124f
  style W fill:#f6f8fa,stroke:#d1d9e0,color:#59636e,rx:16,ry:16
  style A fill:#f6f8fa,stroke:#d1d9e0,color:#59636e,rx:16,ry:16
```

Not every task needs an open-ended loop. A **workflow** runs model calls along a path you designed (retrieve, then summarize, then check); an **agent** lets the model decide the path. Workflows are cheaper, faster and more predictable; agents handle open-ended tasks where the steps can't be known in advance. **Clinical notes are a workflow.** You already know the steps: get the transcript, get the medications, write the note, check it. So your code fetches both itself, puts them in the prompt, and makes one call; then the exit check and maybe one fix lap. Fewer calls, fewer surprises, and much easier to test with [evals](../07-applications/llmops.md). Reach for a real agent only when you can't know the steps ahead of time. A common recommendation is to start with the simplest design that works and add autonomy only when it pays for itself.

### What it costs

Every step sends the full conversation again: system prompt, tool definitions, the question and every earlier call and result. Without caching, the tokens processed grow with the square of the number of steps. With [prefix caching](../07-applications/prompting.md), each step only processes what's new, because the earlier conversation is an unchanged prefix whose [KV cache](../06-inference/kv-cache.md) can be reused.

## Code

[`s2a.agent`](../src/s2a/agent.py) is a complete agent loop in about 150 lines, with tool schemas, argument validation, error handling, an approval gate, a step limit, a safe calculator tool and cost arithmetic; it's tested in CI. The [agent loop lab](../labs/agent-loop.ipynb) gives an agent three tools built from earlier labs (calculator, search over this repo, KV-cache sizing) and runs it with stand-in models, no API key needed.

```python
from s2a.agent import run_agent, RuleBasedModel, CALCULATOR

result = run_agent(RuleBasedModel(), [CALCULATOR], "What is 4096 * 14336?")
print(result.trace())
#   user   :  What is 4096 * 14336?
#   model  -> call calculator({"expression": "4096 * 14336"})
#   tool   -> 58720256
#   model  -> answer: Based on the tool result: 58720256
```

To use a real model, pass a function that calls your provider's API and converts its tool-call format into `ModelResponse`.

Exit checks, fix laps and tool failures, on the clinical example (`clinical_demo` replays scripted model replies through the real loop):

```python
from s2a.agent import run_agent, clinical_check, clinical_demo, Tool

r = clinical_demo("fix")            # the model forgets a dose; the check sends it back once
r.stopped_because, r.fixes          # ('answered', 1)
clinical_demo("flag").problems      # still wrong after 2 fix laps: returned flagged, with what's wrong

# run_agent(model, tools, request, exit_check=clinical_check, max_fixes=2, max_steps=20)
# Tool(..., retries=2, on_failure="Don't guess the visit; tell the doctor it's unavailable.")
```

## Numbers that matter

**Tokens processed over one agent run**, from the lab: a 10,000-token base (system prompt, tools, question), with each step's call and result adding about 1,000 tokens.

| Steps | Without caching | With prefix caching | Ratio |
|---|---|---|---|
| 1 | 10,000 | 10,000 | 1.0× |
| 10 | 145,000 | 19,000 | 7.6× |
| 20 | 390,000 | 29,000 | 13.4× |
| 50 | 1,725,000 | 59,000 | 29.2× |

The gap widens with every step. This is why prompt caching matters more for agents than for single questions, and why long-running agents also compact or summarize old steps (see context engineering in [07 Applications](../07-applications/applications.md)).

**Tool definitions take space too.** Every tool's name, description and schema is in the prompt on every step. Dozens of detailed tools can add thousands of tokens before the conversation even starts.

## Current consensus (as of 2026-12)

- Native tool calling is a standard feature of model APIs, and models are trained specifically to use tools well.
- Clear tool names and descriptions matter about as much as prompts do: they're how the model decides what to call.
- The Model Context Protocol (MCP) has become a common way to package tools so any agent can use them (see the protocols topic in [08 Agents](agents.md)).
- Start with simple workflows, add agentic loops where tasks are open-ended, and invest in evaluation and guardrails before autonomy.

## What changed

- 2026-11: First version of this page.
- 2026-12: Added when the loop stops, exit checks with specific feedback and a fix-lap cap, tool failures (retry in code, specific errors, standing rule in the system prompt), clinical notes as a workflow, two diagrams and an interactive widget, from a voice study session.

## Open questions

- How should agents handle very long tasks (hours, thousands of steps) without losing track, while keeping cost under control?

## Resources

- Yao et al., [*ReAct: Synergizing Reasoning and Acting in Language Models*](https://arxiv.org/abs/2210.03629) (2022) (B, P)
- Schick et al., [*Toolformer: Language Models Can Teach Themselves to Use Tools*](https://arxiv.org/abs/2302.04761) (2023) (P)
- Anthropic, [*Building effective agents*](https://www.anthropic.com/engineering/building-effective-agents) (2024) (B)
- Anthropic, [*Tool use*](https://docs.claude.com/en/docs/agents-and-tools/tool-use/overview) documentation (B)
- OpenAI, [*Function calling*](https://platform.openai.com/docs/guides/function-calling) guide (B)
- Hugging Face, [*Agents Course*](https://huggingface.co/learn/agents-course) (B)

## Check yourself

Try each one before opening the answer.

**1. A tool raises an exception. Why send the error back to the model instead of stopping the run?**

<details>
<summary>Answer</summary>

Many failures are recoverable, and the model is usually the best placed to recover: it can fix a malformed argument, try a different tool, or tell the user what went wrong. In the lab, a model that calls a tool by the wrong name, then passes the wrong type, then divides by zero still reaches the right answer, because each error comes back as a message it can read. Stopping the program throws all that away. (Errors in your own loop code are different; those are bugs to fix.)

</details>

**2. An agent run takes 30 steps and costs far more than expected, even though each step adds only a little text. Why?**

<details>
<summary>Answer</summary>

Each step re-sends the entire conversation so far. With a large base (system prompt and tool definitions) and growing history, step 30 processes the base plus 29 steps' worth of calls and results, and the total over the run grows with the square of the number of steps. Fixes: make sure prefix caching applies (keep the start of the prompt unchanged), trim or summarize old tool results, reduce the number and size of tool definitions, and cap the steps.

</details>

**3. You're building an agent that can read a user's inbox and send email. Name three safeguards.**

<details>
<summary>Answer</summary>

Any three of these:

- Require human approval before sending.
- Give it only the permissions it needs, such as drafting without sending, or sending only to the user.
- Treat email contents as untrusted data, since a message can contain injected instructions (see [Prompting](../07-applications/prompting.md)).
- Validate tool arguments.
- Cap steps and rate-limit actions.
- Log every tool call for review.

The common thread: the model proposes, the surrounding code decides what actually happens.

</details>

**4. The model says it's done, but the note is missing a dose. What does your app do?**

<details>
<summary>Answer</summary>

Run an exit check before showing the answer (a code rule here: every drug needs a dose). It fails, so add one message to the list saying exactly what failed and what to do: "azithromycin has no dose; the medication list says 500 mg. Fix it using only the information you have; if it isn't there, say so." Then call the model again. Cap these fix laps (say two); if it still fails, return the note flagged for the doctor.

</details>

**5. A tool fails because the database is down. What should the model hear, and where do the instructions live?**

<details>
<summary>Answer</summary>

First, your code retries transient failures itself. If it still fails, send a tool message with the same call id that says what went wrong and what to do: "get_transcript failed (database unavailable) after 3 tries; don't guess the visit, tell the doctor it's unavailable." The standing rule ("never invent patient data; if a tool fails, say so") belongs in the system prompt; the error message carries the specifics of this failure. A bare "failed" invites endless retries or made-up notes.

</details>
