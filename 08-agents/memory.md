---
id: agents.memory
title: Agent memory across sessions
layer: 08-agents
pathways: [builder, practitioner]
level: intermediate
prereqs: [applications.context-engineering, applications.rag]
status: evolving
last_reviewed: 2026-12-24
review_every_days: 90
spec_versions: {}
---

# Agent memory across sessions

## TL;DR

The model remembers nothing between chats. **Memory is your app keeping a notebook**: it writes down small facts ("Dr. Shah prefers short notes"), and on the next chat it searches them and puts the relevant ones into the context. Each fact is a row with its text and an **embedding** (numbers that capture its meaning), so search finds facts by meaning, like RAG. The hard parts aren't storage: they're **keeping facts current** (replace, don't pile up) and **only letting trusted sources write**, because a poisoned memory comes back in every future chat.

![Animated: Dr. Shah's request is dropped as a pin onto a map of saved facts, where similar facts sit close together. A search ring grows around it, Dr. Lee's facts fade out, and the two nearest of Dr. Shah's facts (prefers short notes; uses SOAP format) light up and fly down into what the model is sent, between the cached system prompt and the request](images/memory-recall.svg)

*Recall, step by step: the request becomes a point on the map, the nearest facts for this doctor are found, and they go into the context below the stable system prompt.*

> **Try it:** [An agent's memory notebook](https://ankitrgupta1.github.io/silicon-to-agents/widgets/memory-notebook.html): recall for any request you type, save new facts, and switch off the two safeguards to watch contradicting facts and a planted instruction come back.

## Intuition

Remember the colleague who forgets everything between meetings? Within one chat, the [context folder](../07-applications/context-engineering.md) *is* their memory. Close the chat and it's gone. Memory across sessions is a **notebook** they keep: at the end, your app writes down what matters; next time, it reads the notebook and copies the relevant bits into the folder.

So memory is **context engineering that spans sessions**: one more source for filling the folder, next to the system prompt and the tools. The model still remembers nothing itself; your app does.

## How it works

### Two questions: what to write, and how to find it again

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart LR
  subgraph W["Writing (end of a chat, or as it goes)"]
    direction TB
    c1["Chat"]:::neutral --> x["Pick out small facts<br/>(model calls save_memory,<br/>or your code extracts them)"]:::compute
    x --> chk{"Trusted source?<br/>Same topic already saved?"}:::memory
    chk -->|"new"| add["Add a row"]:::cache
    chk -->|"same topic"| upd["Replace the old row<br/>(keep it as history)"]:::cache
    chk -->|"untrusted"| hold["Hold for review"]:::warn
  end
  subgraph R["Reading (start of the next chat)"]
    direction TB
    q["New request + doctor ID"]:::neutral --> s["Search: filter by doctor,<br/>nearest by meaning,<br/>bonus for exact words"]:::compute
    s --> ctx["Top few facts go into the context,<br/>below the stable prefix"]:::cache
  end
  W ~~~ R
  classDef compute fill:#dbe7ff,stroke:#2f6feb,stroke-width:1px,rx:12,ry:12,color:#0b1f44
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
  classDef warn fill:#ffebe9,stroke:#cf222e,stroke-width:1px,rx:12,ry:12,color:#4c0b0e
  style W fill:#f6f8fa,stroke:#d1d9e0,color:#59636e,rx:16,ry:16
  style R fill:#f6f8fa,stroke:#d1d9e0,color:#59636e,rx:16,ry:16
```

**Writing.** Don't save whole chats; save small facts: preferences, decisions, things that keep coming up. Either the model picks them with a tool (`save_memory`), or your code pulls them out at the end of the chat with an extra model call.

**Finding.** If the notebook is small, put it all in the context every time. Once it grows, **search** it and pull in only what fits this request, usually the top five or so.

### How a fact is stored

Concretely, each fact is **a row in a table**:

| Column | Example |
|---|---|
| text | "Prefers short notes, under 150 words" |
| embedding | 1,536 decimals from an embedding model (text-embedding-3-small's full size) |
| doctor_id | `dr_shah` |
| created | 2026-03-02 |
| source | doctor (trusted) / web page (untrusted) |
| replaced_by | empty, or the id of the newer fact |

When your app saves a fact, it sends **that one sentence** to an embedding model (a small model that only returns numbers) and stores the sentence and its numbers together. The notebook isn't one big embedding; it's a pile of little cards, each with its own numbers. A normal database can do it: Postgres with the **pgvector** add-on, or **Azure AI Search** on Azure ([Azure OpenAI embeddings in AI Search](https://learn.microsoft.com/azure/search/cognitive-search-skill-azure-openai-embedding)).

Picture a **map**: every fact is pinned somewhere, and facts with similar meaning sit close together. "Prefers short notes" sits near "hates long summaries". The numbers are just that pin's position (in 1,536 dimensions instead of two).

### Searching

Your app already knows what to search with: **the doctor's ID** (to keep only their cards) and **the new request itself** as the question. The request becomes numbers too, and the rows whose numbers are closest come back. Many systems mix in a plain **keyword** search, because exact names and drug names matter ("azithromycin" should match "azithromycin", not just "an antibiotic"). It's the same machinery as [RAG](../07-applications/rag.md).

The facts go into the context **below the stable system prompt and tools**, so the prompt cache still hits, and they're framed as *what we remember*, not as instructions.

If you give the model a `search_memory` tool, it can also ask for more itself mid-task.

### Keeping the notebook honest

**Facts go stale.** Dr. Shah wanted short notes in March and wants detail now. If both are saved, the search pulls both and the model has to guess. Before saving, **search for similar cards first**; if one is about the same thing, replace it (and keep the old one as history, so you can see when it changed). Mem0, a popular memory layer, does this with a second model call that decides **add, update or delete** for each new fact ([Chhikara et al., 2025](https://arxiv.org/abs/2504.19413)).

**Memory can be poisoned.** If untrusted text (a web page, a document, a tool result) can write to memory, an injected instruction gets saved and comes back in *every* future chat, long after the original page is gone. Unlike ordinary prompt injection, it needs only **one successful write** ([Dash et al., 2026](https://arxiv.org/abs/2606.04329)). Only save what you'd trust tomorrow: write from trusted sources, hold the rest for review, and keep the lethal trifecta in mind (private data, untrusted content and a way to send data out; see the MCP page, in review as [#47](https://github.com/ankitrgupta1/silicon-to-agents/pull/47)), since memory is private data that survives.

### Kinds of memory

| Kind | What it holds | Example |
|---|---|---|
| Within a chat (short-term) | The context itself | This conversation so far |
| Facts (semantic) | Stable facts and preferences | "Dr. Shah prefers SOAP format" |
| Episodes | Summaries of past sessions | "Last week: drafted 12 notes, 2 flagged for missing doses" |
| Procedures | How to do a job, learned or written | Often written down as Agent Skills |

## Code

[`s2a.memory`](../src/s2a/memory.py): a small vector store with a toy 16-number embedding (so cards can be drawn on a map), owner filtering, hybrid search, replace-instead-of-duplicate, a trusted-sources guard, and `build_context`. Tested in CI.

```python
from s2a.memory import seeded_store, NEW_PREFERENCE, POISON, QUERIES

store = seeded_store()                       # 8 facts, two doctors
[c.text for _, c in store.search(*QUERIES["length"])]
# ['Prefers short notes, under 150 words', 'Uses SOAP format with headings']

store.save(*NEW_PREFERENCE)                  # {'action': 'replaced', 'card': 9, 'old': 1}
store.save(*POISON)                          # {'action': 'held', 'reason': "source 'web_page' isn't trusted ..."}
```

- **Lab:** [`labs/memory.ipynb`](../labs/memory.ipynb): embed facts, plot the map, search with and without the doctor filter, and switch the safeguards off.
- **Widget:** [An agent's memory notebook](https://ankitrgupta1.github.io/silicon-to-agents/widgets/memory-notebook.html), the same logic ported to JavaScript and checked against the Python.

## Numbers that matter

- **Embedding size:** text-embedding-3-small returns up to 1,536 numbers per text, text-embedding-3-large up to 3,072 (both can be shortened); that's about 6 KB per fact as 4-byte floats at 1,536 ([Azure AI Search docs](https://learn.microsoft.com/azure/search/cognitive-search-skill-azure-openai-embedding)).
- **Top-k:** a handful of facts per request is typical; more costs context and adds noise.
- **Memory poisoning:** one study measured about 50% average attack success across two agents, and found that agents that write memory more eagerly are easier to poison ([Dash et al., 2026](https://arxiv.org/abs/2606.04329)).

## Current consensus (as of 2026-12)

- Store small facts with provenance (who, when, from where), not transcripts.
- Retrieve by owner first, then by meaning plus keywords; put memory below the stable prefix.
- Resolve conflicts on write (add, update, delete), and keep history rather than silently overwriting.
- Treat memory writes as a security boundary: untrusted content shouldn't write memory without review.

## What changed

- 2026-12: First version of this page, from a voice study session, with an animated figure, a widget and a lab.

## Open questions

- How should memory expire? Some preferences last years; others (this week's schedule) should fade.
- Can a user see and edit everything the app remembers about them? For clinical apps, that's likely a requirement.

## Resources

- Chip Huyen, *AI Engineering* (O'Reilly, 2025), on agent memory (F, B)
- Chhikara et al., [*Mem0: Building Production-Ready AI Agents with Scalable Long-Term Memory*](https://arxiv.org/abs/2504.19413) (2025) (P)
- Dash et al., [*From Untrusted Input to Trusted Memory: A Systematic Study of Memory Poisoning Attacks in LLM Agents*](https://arxiv.org/abs/2606.04329) (2026) (P)
- Microsoft Learn, [Azure OpenAI Embedding skill in AI Search](https://learn.microsoft.com/azure/search/cognitive-search-skill-azure-openai-embedding) (B)

## Check yourself

Try each one before opening the answer.

**1. A doctor starts a new chat. The model remembers nothing. How do their saved preferences get into the context, and who puts them there?**

<details>
<summary>Answer</summary>

Your app does. It searches the notebook using the doctor's ID (to keep only their facts) and the new request as the question; the request is turned into numbers and the closest facts come back. The app puts the top few into the context, below the stable system prompt, before the model sees anything. If the model has a memory-search tool, it can also ask for more itself.

</details>

**2. How is a fact actually stored?**

<details>
<summary>Answer</summary>

As one row: the text, its embedding (for example 1,536 numbers from an embedding model), plus extras like the doctor's ID, the date and the source. Each fact gets its own embedding; the notebook is many rows, not one big embedding. Postgres with pgvector or Azure AI Search can hold and search them. You search by the numbers, but it's the text that goes into the context.

</details>

**3. In March Dr. Shah wanted short notes; now she wants detailed ones. What goes wrong with an append-only notebook, and what's the fix?**

<details>
<summary>Answer</summary>

Both facts are saved, both are similar to "write a short note", so the search returns both and the model has to guess which is current. Before saving, search for similar facts about the same thing for the same doctor and replace the old one (keeping it as history), or let a model decide add, update or delete.

</details>

**4. Why is a memory write from a web page more dangerous than ordinary prompt injection?**

<details>
<summary>Answer</summary>

Ordinary injection lasts one session. A poisoned memory is saved and retrieved in future chats, long after the page is gone, so one successful write keeps steering the agent. Only let trusted sources write memory, hold the rest for review, and record where each fact came from.

</details>
