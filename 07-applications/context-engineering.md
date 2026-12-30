---
id: applications.context-engineering
title: Context engineering
layer: 07-applications
pathways: [builder, practitioner]
level: intermediate
prereqs: [applications.prompting, inference.kv-cache]
status: evolving
last_reviewed: 2026-12-30
review_every_days: 90
spec_versions: {}
---

# Context engineering

## TL;DR

Context engineering is deciding **what the model sees on each call, and in what order**. Put stable things on top (system prompt, tool definitions, long documents) and changing things at the bottom, and only ever append, so the prefix cache keeps hitting. Tools work by the model *asking* and your app *running*: a tool call and its result are just two more messages on the list. Because every call re-sends the whole list, long agent runs need tidying (stub old tool results, offload to files, summarise), done **in batches**, because each edit breaks the cache once.

> **Try it:**
> - [A tool call, message by message](https://ankitrgupta1.github.io/silicon-to-agents/widgets/tool-call-flow.html): step through what the app sends, what the model returns, and which messages the cache reuses.
> - [Keeping an agent's context small](https://ankitrgupta1.github.io/silicon-to-agents/widgets/context-budget.html): run 5 to 100 laps of an agent under different strategies and watch size, cache hits and cost.

## Intuition

Picture a new colleague who **forgets everything between meetings**. Every time, you hand them one folder: the instructions, the patient's notes, the conversation so far, maybe some tool results. They only know what's in that folder.

So the job is packing the folder well. Too little and they guess. Too much and they get lost, and you pay for every page. Models really do get worse as the folder fills: facts buried in the middle of a long context get missed ([Liu et al., 2023](https://arxiv.org/abs/2307.03172)), and accuracy drops as input grows even on simple tasks ([Chroma, *Context Rot*](https://research.trychroma.com/context-rot)). Anthropic calls this the model's limited "attention budget" ([*Effective context engineering for AI agents*, 2025](https://anthropic.com/engineering/effective-context-engineering-for-ai-agents)).

## How it works

### 1. Order the folder for the cache

A prefix cache (see [KV cache](../06-inference/kv-cache.md)) reuses work **only up to the first token that differs** from an earlier request. So the order is: things that never change first, things that change last.

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart TB
  S["System prompt<br/>role, rules, format"]:::cache --> T["Tool definitions<br/>the model's menu"]:::cache
  T --> D["Long documents<br/>guidelines, a patient record"]:::cache
  D --> H["Conversation so far<br/>earlier turns, tool calls, tool results"]:::cache
  H --> N["Newest message<br/>the question just asked"]:::memory
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
```

*Green: identical to the last request, so cached. Amber: new this call. The list only grows downward.*

Common ways to break it by accident ([Manus, 2025](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus)):

- A **timestamp or request ID at the top** of the system prompt. It changes every call, so nothing after it is ever reused. Put it at the end, or make it coarser (the date).
- **Reordering or swapping tools** mid-task. Manus keeps the tool list fixed and masks tools it doesn't want used instead of removing them.
- **Unstable serialisation**, such as JSON with keys in a different order each time.
- **Editing earlier history** instead of appending.

Manus calls KV-cache hit rate the single most important metric for a production agent: its agents read about 100 tokens for every one they write, and cached input was 10× cheaper on the model they used.

### 2. Tool definitions: the model's menu

A tool definition tells the model what it *can* ask for: a **name**, a sentence on **what it's for**, and its **inputs** as a JSON schema. There's no code in it.

```json
{
  "type": "function",
  "function": {
    "name": "get_patient_notes",
    "description": "Fetch the notes from a patient's most recent visit.",
    "parameters": {
      "type": "object",
      "properties": {"patient_id": {"type": "integer", "description": "The patient's ID"}},
      "required": ["patient_id"]
    }
  }
}
```

**Your app runs the tool, not the model.** The model only writes a request ("call `get_patient_notes` with 42") and stops. Your code does the real work and pastes the answer back. The exception is *hosted* tools, such as a provider's built-in web search, which run on the provider's servers.

### 3. One tool call, end to end

A doctor asks: "Summarise patient 42's last visit."

![Animated sequence diagram with four lanes: doctor, your app, model API, database. The doctor asks the app to summarise patient 42's visit. Call 1 sends the system and user messages plus the tool menu. The model replies with tool_calls: get_patient_notes(42), id call_1, and finish_reason tool_calls. Your code runs it against the database and gets the visit back. Call 2 sends the list again with the tool call and its result, linked by the id call_1, plus the menu. The model answers with finish_reason stop, and the app returns the summary](images/tool-call.svg)

*One tool call is two model calls. The model only asks; your code runs the tool and sends the result back under the same id.*

How the app knows the model wants a tool: in the chat-completions format (OpenAI and [Azure OpenAI](https://learn.microsoft.com/azure/ai-services/openai/how-to/function-calling)), the reply's `finish_reason` is `"tool_calls"` instead of `"stop"`, and the assistant message has a `tool_calls` field with the tool's **name**, its **arguments as a JSON string**, and an **id**. Under the hood the model writes special tokens, and the server parses them into that field. Your code just checks it:

```python
msg = response.choices[0].message
messages.append(msg)                          # keep the request exactly as it came back
if msg.tool_calls:
    for call in msg.tool_calls:               # it can ask for several at once
        args = json.loads(call.function.arguments)
        result = TOOLS[call.function.name](**args)
        messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(result)})
    # ...and call the model again with the longer list
else:
    answer = msg.content                      # finish_reason == "stop": done
```

The tool message has three fields: `role` (`"tool"`), `tool_call_id` (which request it answers) and `content` (your result as text, usually JSON). The id matters because the model can ask for several tools in one reply; each result goes back as its own tool message with its own id, straight after the assistant message that asked.

### 4. How the list stacks up

Every call re-sends the **whole list**. New messages only go on the bottom:

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart LR
  subgraph C1["Call 1"]
    direction TB
    a1["system"]:::memory --> b1["user: summarise patient 42"]:::memory
  end
  subgraph C2["Call 2"]
    direction TB
    a2["system"]:::cache --> b2["user: summarise patient 42"]:::cache --> c2["assistant: tool call call_1"]:::memory --> d2["tool: notes for call_1"]:::memory
  end
  subgraph C3["Call 3 (follow-up)"]
    direction TB
    a3["system"]:::cache --> b3["user: summarise …"]:::cache --> c3["assistant: tool call"]:::cache --> d3["tool: notes"]:::cache --> e3["assistant: summary"]:::memory --> f3["user: stress test before?"]:::memory
  end
  C1 ==> C2 ==> C3
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  style C1 fill:#f6f8fa,stroke:#d1d9e0,color:#59636e,rx:16,ry:16
  style C2 fill:#f6f8fa,stroke:#d1d9e0,color:#59636e,rx:16,ry:16
  style C3 fill:#f6f8fa,stroke:#d1d9e0,color:#59636e,rx:16,ry:16
```

*The tool menu is sent with every call too. Green messages match the previous request, so they're cached; only the amber ones are processed fresh.*

An **agent** is this on repeat: ask, call a tool, read the result, call another, until the model's reply has no tool call. Your code also caps the laps so it can't loop forever (see the agent loop page, in review as [PR #14](https://github.com/ankitrgupta1/silicon-to-agents/pull/14)).

### 5. When the folder gets too big

Every lap adds a tool call and its result, and the whole list goes back each time. Three ways to keep it in check:

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart TB
  G["Context near the trigger<br/>(e.g. 50k tokens)"]:::neutral --> Q{"What's taking the space?"}:::neutral
  Q -->|"old tool results<br/>(already used)"| S["Stub them<br/>keep message + id,<br/>replace content with a pointer"]:::cache
  Q -->|"big data the model<br/>may need again"| O["Offload<br/>save to a file or database,<br/>keep a path or URL"]:::compute
  Q -->|"long history of<br/>reasoning and turns"| C["Summarise (compact)<br/>old turns → short note,<br/>keep recent turns word for word"]:::net
  S --> R["One cache miss,<br/>then cached again"]:::memory
  O --> R
  C --> R
  classDef compute fill:#dbe7ff,stroke:#2f6feb,stroke-width:1px,rx:12,ry:12,color:#0b1f44
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef net fill:#ece2ff,stroke:#8250df,stroke-width:1px,rx:12,ry:12,color:#2a124f
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
```

- **Stub old tool results.** Usually the cheapest win: those patient notes from ten steps ago have already been used. Keep the message and its `tool_call_id` (so the history stays valid), and replace the content with something short like "notes for patient 42, fetched earlier". Anthropic's API does this for you with **context editing** (`clear_tool_uses_20250919`): past a token trigger it clears the oldest tool results, keeps the last few (3 by default) and leaves a placeholder ([docs](https://platform.claude.com/docs/en/build-with-claude/context-editing)). Anthropic calls tool-result clearing one of the safest, lightest-touch forms of compaction.
- **Offload.** Save big things outside the context (a file, a database) and keep only a pointer. If the model needs it again, it calls a tool to read it back. Manus calls this "restorable compression": drop a web page but keep its URL, drop a document but keep its path. Nothing is actually lost.
- **Summarise (compact).** Replace older turns with a short note and keep recent ones word for word. Anthropic's API now offers server-side compaction (`compact_20260112`), and Claude Code compacts long sessions, keeping decisions and open bugs and dropping redundant tool output.

**The catch: every edit breaks the cache from that point down.**

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart LR
  A["system + tools"]:::cache --> B["question"]:::cache --> C["call 1"]:::cache --> D["result 1<br/>→ stub"]:::warn --> E["call 2"]:::warn --> F["result 2"]:::warn --> G["… everything after"]:::warn
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef warn fill:#ffebe9,stroke:#cf222e,stroke-width:1px,rx:12,ry:12,color:#4c0b0e
```

*Editing result 1 means everything after it no longer matches, so it's reprocessed. Do it rarely and in batches: one miss, then the cache warms up again.*

So don't trim a little every turn. Wait until the list is getting big, clear a whole batch at once, then carry on. Anthropic's `clear_at_least` setting exists for exactly this reason: so each clearing removes enough to be worth the cache miss.

## Code

[`s2a.context`](../src/s2a/context.py) builds the walkthrough's message lists, checks that every tool call has a matching result, stubs old results, measures the shared prefix between two requests, and simulates long agent runs under each strategy. It's tested in CI.

```python
from s2a.context import walkthrough, shared_prefix, stub_tool_results, compare_strategies

call1, call2, call3 = walkthrough()
shared_prefix(call2, call3)                       # 4 of 6 messages reused
shared_prefix(call3, stub_tool_results(call3, keep=0))   # 3: the stub breaks the cache there

runs = compare_strategies(steps=50, result=3000, trigger=50_000, keep=3)
runs["clear"].peak_context, runs["clear"].hit_rate        # (49040, 0.88)
```

- **Lab:** [`labs/context-engineering.ipynb`](../labs/context-engineering.ipynb) walks through the messages, the cache break and the strategy comparison, with charts.
- **Widgets:** [tool call stepper](https://ankitrgupta1.github.io/silicon-to-agents/widgets/tool-call-flow.html) (message lists generated from `s2a.context.walkthrough`) and [context budget simulator](https://ankitrgupta1.github.io/silicon-to-agents/widgets/context-budget.html) (a JavaScript port of `simulate_agent`, checked against the Python).

## Numbers that matter

From the simulator: 50 laps, a 6,000-token system prompt and tools, 3,000-token tool results, trigger at 50,000 tokens, keep the last 3 results, priced at $3 per million fresh input tokens and $0.30 cached (input only; the summarising call isn't counted).

| Strategy | Biggest list | Processed fresh | Cache hit rate | Input cost |
|---|---|---|---|---|
| Let it grow | 156,140 (over a 128k window at call 41) | 156,140 | 96% | $1.64 |
| Clear in batches | 49,040 | 184,430 | 88% | $0.96 |
| Clear every turn | 19,520 | 439,040 | 48% | $1.44 |
| Summarise | 49,040 | 188,620 | 88% | $0.97 |
| Timestamp at the top | 156,160 | 4,059,500 | 0% | $12.18 |

What it shows: letting it grow caches well but doesn't fit; clearing every turn has the smallest list but reprocesses 2.4× more than clearing in batches; and one changing line at the top costs 7× more than the same run without it.

## Current consensus (as of 2026-12)

- Treat the context as a budget, not a bin: include what this step needs, and load the rest on demand with tools (Anthropic calls this "just-in-time" retrieval).
- Keep the prefix stable and append-only; watch cache hit rate as a first-class metric.
- Clear old tool results first, offload big data with pointers, and summarise only when that isn't enough. Major APIs now offer built-in versions (Anthropic's context editing and compaction).
- For long tasks, keep notes outside the context (a to-do list, a NOTES.md) and re-read them, and hand focused sub-tasks to sub-agents that return short summaries.

## What changed

- 2026-12: First version of this page, from a voice study session, with two interactive widgets and a lab.
- 2026-12-30: the tool-call diagram is now animated, with `call_1` highlighted where the model asks and where the result goes back.

## Open questions

- How much does quality really drop when old tool results are stubbed, versus summarised? It depends on the task; this needs evals, not intuition.
- For clinical notes specifically: what must never be summarised away (allergies, medications)? Probably pinned near the top, but that changes the stable prefix when it changes.

## Resources

- Anthropic, [*Effective context engineering for AI agents*](https://anthropic.com/engineering/effective-context-engineering-for-ai-agents) (2025) (B)
- Yichao "Peak" Ji, [*Context Engineering for AI Agents: Lessons from Building Manus*](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus) (2025) (B, P)
- Anthropic, [Context editing docs](https://platform.claude.com/docs/en/build-with-claude/context-editing) (B, P)
- Microsoft Learn, [*Function calling with Azure OpenAI*](https://learn.microsoft.com/azure/ai-services/openai/how-to/function-calling) (B)
- Liu et al., [*Lost in the Middle: How Language Models Use Long Contexts*](https://arxiv.org/abs/2307.03172) (2023) (P)
- Chroma, [*Context Rot: How Increasing Input Tokens Impacts LLM Performance*](https://research.trychroma.com/context-rot) (2025) (P)
- Chip Huyen, *AI Engineering* (O'Reilly, 2025) (F, B)

## Check yourself

Try each one before opening the answer.

**1. What is a tool definition, and who actually runs the tool?**

<details>
<summary>Answer</summary>

It's the model's menu: a name, a sentence on what the tool is for, and its inputs as a JSON schema. No code. The model only writes a request (a tool call with a name, JSON arguments and an id) and stops. Your app reads that, runs its own function, and sends the result back as a `tool` message. The exception is hosted tools, like a provider's built-in web search, which run on the provider's servers.

</details>

**2. How does your app know the model wants a tool, and what does it send back?**

<details>
<summary>Answer</summary>

In the chat-completions format, `finish_reason` is `"tool_calls"` and the assistant message has a `tool_calls` field (name, arguments as a JSON string, id). The app appends that assistant message unchanged, then a message with three fields: `role: "tool"`, `tool_call_id` matching the request's id, and `content` with the result as text. Then it sends the whole list again as a new call. If the model asked for several tools, each gets its own tool message with its own id.

</details>

**3. The doctor asks a follow-up. Where does it go, and what does the cache reuse?**

<details>
<summary>Answer</summary>

At the bottom, after the model's last answer. Nothing above it changed, so everything up to the new question is an exact prefix match with the previous request and is reused from the cache; only the new messages are processed fresh.

</details>

**4. An agent's list is getting huge. A teammate suggests trimming the oldest tool result every turn so it stays small. Good idea?**

<details>
<summary>Answer</summary>

Not as stated. Editing a message in the middle breaks the cache from that point down, so trimming every turn means a big cache miss every turn. In the simulator that reprocessed 2.4× more tokens than clearing in batches. Better: wait until the list passes a trigger, clear a whole batch of old results at once (keeping the message and id, with a pointer to fetch the data again), take one cache miss, and carry on cached.

</details>
