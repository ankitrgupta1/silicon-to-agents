---
title: Silicon to Agents
site:
  hide_outline: true
  hide_title_block: true
---

:::::{div}
:class: s2a-hero

<span class="s2a-eyebrow">A living knowledge base · with runnable code</span>

# How modern AI works, from **silicon** to **agents**

The whole stack in one place: the chips that do the math, the kernels and clusters that feed them, how models are trained and served, and the apps and agents built on top. Every page is dated, cited, and comes with questions to check yourself.

::::{div}
:class: s2a-actions

[Start with a pathway](pathways/pathways.md) [Browse the stack](#the-stack) [Try a widget](#widgets)
::::
:::::

(the-stack)=
## The stack

Each layer builds on the one below. Start anywhere: pages link up and down the stack.

::::{grid} 1 2 3 3
:class: s2a-stack

:::{card} Prerequisites
:link: prereqs/prereqs.md
<span class="s2a-num">··</span> Linear algebra, probability, backprop, PyTorch.
:::

:::{card} Hardware
:link: 00-hardware/hardware.md
<span class="s2a-num">00</span> GPUs, HBM, interconnects, power and cooling.
:::

:::{card} Systems
:link: 01-systems/systems.md
<span class="s2a-num">01</span> CUDA, Triton, kernels, compilers, profiling.
:::

:::{card} Distributed
:link: 02-distributed/distributed.md
<span class="s2a-num">02</span> Collectives; tensor, pipeline and expert parallelism.
:::

:::{card} Foundations
:link: 03-foundations/foundations.md
<span class="s2a-num">03</span> Tokens, embeddings, positions, attention.
:::

:::{card} Architectures
:link: 04-architectures/architectures.md
<span class="s2a-num">04</span> Transformers, mixture of experts, efficient attention.
:::

:::{card} Training
:link: 05-training/training.md
<span class="s2a-num">05</span> Data, pretraining, post-training, a tiny GPT.
:::

:::{card} Inference
:link: 06-inference/inference.md
<span class="s2a-num">06</span> KV cache, quantization, speculative decoding, serving.
:::

:::{card} Applications
:link: 07-applications/applications.md
<span class="s2a-num">07</span> Prompting, RAG, context engineering, LLMOps.
:::

:::{card} Agents
:link: 08-agents/agents.md
<span class="s2a-num">08</span> Tool use, MCP, planning, memory, multi-agent.
:::

:::{card} Cross-cutting
:link: cross-cutting/cross-cutting.md
<span class="s2a-num">✦</span> Evals, safety and security, cost.
:::

:::{card} What's new
:link: CHANGELOG.md
<span class="s2a-num">↻</span> Every change, dated. The field moves fast.
:::
::::

## Choose your path

You don't have to learn bottom-up. Each pathway is an ordered route through the same pages.

::::{grid} 1 1 3 3
:class: s2a-paths

:::{card} Fundamentals
:link: pathways/fundamentals.md
**New to ML.** The math and intuition first.

Prerequisites → attention → a tiny GPT
:::

:::{card} Builder
:link: pathways/builder.md
**Building apps and agents.** Just enough internals.

Applications and agents → down to inference cost
:::

:::{card} Practitioner
:link: pathways/practitioner.md
**Wants the deep internals.**

GPT from scratch → kernels → distributed → serving at scale
:::
::::

(widgets)=
## Play with the ideas

Interactive widgets for the core concepts. They run in your browser, no install needed.

### Models and inference

::::{grid} 1 2 3 3
:class: s2a-widgets

:::{card} Roofline
:link: https://ankitrgupta1.github.io/silicon-to-agents/widgets/roofline.html
Why prefill is compute-bound and decode is memory-bound.
:::

:::{card} KV-cache calculator
:link: https://ankitrgupta1.github.io/silicon-to-agents/widgets/kv-cache.html
How much memory each user's context really costs.
:::

:::{card} Quantization
:link: https://ankitrgupta1.github.io/silicon-to-agents/widgets/quantization.html
Block scaling and what precision you lose.
:::

:::{card} Efficient attention
:link: https://ankitrgupta1.github.io/silicon-to-agents/widgets/efficient-attention.html
What each attention design keeps, and what it skips.
:::

:::{card} MoE routing
:link: https://ankitrgupta1.github.io/silicon-to-agents/widgets/moe-routing.html
Routers, top-k experts and hot experts.
:::

:::{card} Speculative decoding
:link: https://ankitrgupta1.github.io/silicon-to-agents/widgets/speculative-decoding.html
Draft, verify, accept, step by step.
:::

:::{card} Continuous batching
:link: https://ankitrgupta1.github.io/silicon-to-agents/widgets/continuous-batching.html
Step through a serving engine's scheduler.
:::

:::{card} PagedAttention
:link: https://ankitrgupta1.github.io/silicon-to-agents/widgets/paged-attention.html
Reserved vs paged KV memory.
:::

:::{card} Autoscaling
:link: https://ankitrgupta1.github.io/silicon-to-agents/widgets/autoscaling.html
Traffic, replicas and cold starts.
:::

:::{card} A self-hosted stack
:link: https://ankitrgupta1.github.io/silicon-to-agents/widgets/self-hosted-stack.html
Follow a request through your own LLM service.
:::

:::{card} Cost per token
:link: https://ankitrgupta1.github.io/silicon-to-agents/widgets/cost-per-token.html
Which GPU is really cheaper per million tokens.
:::
::::

### Apps and agents

::::{grid} 1 2 3 3
:class: s2a-widgets

:::{card} A tool call
:link: https://ankitrgupta1.github.io/silicon-to-agents/widgets/tool-call-flow.html
Message by message, from question to answer.
:::

:::{card} Context budget
:link: https://ankitrgupta1.github.io/silicon-to-agents/widgets/context-budget.html
Keep an agent's context small without killing the cache.
:::

:::{card} LLM judge check
:link: https://ankitrgupta1.github.io/silicon-to-agents/widgets/judge-check.html
Can you trust your judge? Test it against a doctor.
:::

:::{card} Model routing
:link: https://ankitrgupta1.github.io/silicon-to-agents/widgets/model-routing.html
Which model gets the request, and what it costs you.
:::

:::{card} The agent loop
:link: https://ankitrgupta1.github.io/silicon-to-agents/widgets/agent-loop.html
Lap by lap: tools, exit checks and caps.
:::

:::{card} MCP
:link: https://ankitrgupta1.github.io/silicon-to-agents/widgets/mcp-flow.html
What your app and the server say to each other.
:::

:::{card} Agent memory
:link: https://ankitrgupta1.github.io/silicon-to-agents/widgets/memory-notebook.html
Switch off the safeguards and see what goes wrong.
:::

:::{card} Agent Skills
:link: https://ankitrgupta1.github.io/silicon-to-agents/widgets/skill-shelf.html
What gets loaded, and when.
:::

:::{card} Agent evals
:link: https://ankitrgupta1.github.io/silicon-to-agents/widgets/agent-eval-runs.html
Grade the path, then run it again.
:::

:::{card} Prompt injection
:link: https://ankitrgupta1.github.io/silicon-to-agents/widgets/injection-defences.html
Stack the defences and see which attacks still leak.
:::
::::

## How each page works

::::{grid} 1 2 4 4
:class: s2a-features

:::{card}
**Dated.** A "current consensus (as of …)" box and a log of what changed.
:::

:::{card}
**Cited.** Papers, official docs and specs, linked.
:::

:::{card}
**Check yourself.** Questions with hidden answers that explain the reasoning.
:::

:::{card}
**Runnable.** Notebooks open in Colab; tested code lives in `src/s2a`.
:::
::::

:::{div}
:class: s2a-foot

Code under MIT, writing under CC BY 4.0. Source on [GitHub](https://github.com/ankitrgupta1/silicon-to-agents).
:::
