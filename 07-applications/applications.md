# 07 · Applications

Getting useful, dependable work out of a model: prompts, retrieval, context, and checking the results.

## Why this layer matters

The model is usually the part you can't change. What you control is what it sees and how you check what comes back. These pages are in the order most apps need them: write a clear prompt, give it the right facts, manage what's in the context, then measure whether it works.

```mermaid
flowchart BT
  A["<b>08 · Agents</b><br/>apps that loop"]:::neutral
  H["<b>07 · Applications</b><br/>prompt, retrieve, check"]:::here
  B["<b>06 · Inference</b><br/>a served model"]:::neutral
  H -- "gives: one reliable model call" --> A
  B -- "gives: tokens, at a speed and price" --> H
  classDef here fill:#dbe7ff,stroke:#2f6feb,stroke-width:2px,rx:12,ry:12,color:#0b1f44
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
```

*Where Applications sits: what it takes from the layer below and gives to the layer above.*

## Read in this order

1. **[Prompting](prompting.md)**\
   How do you ask so the answer is usable? Try it: [lab](../labs/prompting.ipynb).
2. **[RAG basics](rag.md)**\
   How do you get a model to answer from your own documents? Try it: [lab](../labs/rag.ipynb).
3. **[Context engineering](context-engineering.md)**\
   What should the model see on each call, and in what order? Try it: [context budget](https://ankitrgupta1.github.io/silicon-to-agents/widgets/context-budget.html) · [tool call](https://ankitrgupta1.github.io/silicon-to-agents/widgets/tool-call-flow.html) · [lab](../labs/context-engineering.ipynb).
4. **[Evals and LLMOps](llmops.md)**\
   How do you know it works, and keeps working? Try it: [check a judge](https://ankitrgupta1.github.io/silicon-to-agents/widgets/judge-check.html) · [model routing](https://ankitrgupta1.github.io/silicon-to-agents/widgets/model-routing.html) · [lab](../labs/evals-and-llmops.ipynb).

## You've got it when you can

- say what retrieval fixes that a better prompt can't
- order a prompt so the prefix cache keeps hitting
- design a 20-question eval set for an app you know

## Not covered yet

| Topic | What it will cover | Status |
|---|---|---|
| Fine-tuning for apps | When to fine-tune, prompt or retrieve; serving LoRA adapters | planned |
| RAG in depth | Vector indexes, query rewriting and measuring answers (the basics are in [RAG basics](rag.md)) | planned |

## Go deeper

- *AI Engineering*, Chip Huyen (O'Reilly, 2025): the book this layer follows
- [*Building Effective Agents*](https://www.anthropic.com/engineering/building-effective-agents) and [*Effective context engineering*](https://anthropic.com/engineering/effective-context-engineering-for-ai-agents), Anthropic
