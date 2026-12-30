# 08 · Agents

Models that act: calling tools, remembering, working with other agents, and doing it safely.

## Why this layer matters

An agent is a model in a loop with tools. That one change, letting the model choose the next step, brings all the power and most of the risk. The first page explains the loop, the next five give it better tools, memory, helpers and tests, and the last one asks what happens when someone tries to misuse it.

```mermaid
flowchart BT
  H["<b>08 · Agents</b><br/>loop, tools, memory, safety"]:::here
  B["<b>07 · Applications</b><br/>one reliable call"]:::neutral
  B -- "gives: prompts, context, evals" --> H
  classDef here fill:#dbe7ff,stroke:#2f6feb,stroke-width:2px,rx:12,ry:12,color:#0b1f44
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
```

*Agents is the top of the stack: this is what it takes from the layer below.*

## Read in this order

1. **[The agent loop](agent-loop.md)**\
   What turns a model into an agent? Try it: [lap by lap](https://ankitrgupta1.github.io/silicon-to-agents/widgets/agent-loop.html) · [lab](../labs/agent-loop.ipynb).
2. **[MCP](mcp.md)**\
   How do you plug in tools someone else built? Try it: [message by message](https://ankitrgupta1.github.io/silicon-to-agents/widgets/mcp-flow.html) · [lab](../labs/mcp.ipynb).
3. **[Agent Skills](agent-skills.md)**\
   How do you give an agent know-how without filling its context? Try it: [skill shelf](https://ankitrgupta1.github.io/silicon-to-agents/widgets/skill-shelf.html) · [lab](../labs/agent-skills.ipynb).
4. **[Memory](memory.md)**\
   How does an agent remember you tomorrow? Try it: [memory notebook](https://ankitrgupta1.github.io/silicon-to-agents/widgets/memory-notebook.html) · [lab](../labs/memory.ipynb).
5. **[Multi-agent systems and A2A](multi-agent.md)**\
   When do several agents beat one? Try it: [lab](../labs/multi-agent.ipynb).
6. **[Agent evals](agent-evals.md)**\
   How do you grade something that takes a different path each time? Try it: [grade the path](https://ankitrgupta1.github.io/silicon-to-agents/widgets/agent-eval-runs.html) · [lab](../labs/agent-evals.ipynb).
7. **[Agent security](agent-security.md)**\
   What if the text an agent reads is trying to trick it? Try it: [stop an injection](https://ankitrgupta1.github.io/silicon-to-agents/widgets/injection-defences.html) · [lab](../labs/agent-security.ipynb).

## You've got it when you can

- draw the loop and mark where your code, not the model, is in charge
- name the three things that together make an agent dangerous, and how to remove one
- explain why passing once doesn't mean it will pass five times in a row

## Not covered yet

| Topic | What it will cover | Status |
|---|---|---|
| Agent types | Coding, deep research, computer use and voice | planned |
| Frameworks | Patterns first, then the Agents SDKs, LangGraph, smolagents and others | planned |
| AGENTS.md | Telling coding agents how a repository works | planned |

## Go deeper

- [*Building Effective Agents*](https://www.anthropic.com/engineering/building-effective-agents), Anthropic: patterns, and when not to use an agent
- [Agents Course](https://huggingface.co/learn/agents-course), Hugging Face: free and hands-on
- [Model Context Protocol specification](https://modelcontextprotocol.io/specification/2026-07-28): the source of truth for MCP
