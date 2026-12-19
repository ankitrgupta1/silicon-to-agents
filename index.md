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

Each layer builds on the one below, from the silicon at the bottom to the agents on top. Start anywhere: pages link up and down the stack.

:::{anywidget} widgets/stack-explorer.mjs
{
 "layers": [
  {
   "id": "08",
   "name": "Agents",
   "blurb": "Tool use, MCP, planning, memory, multi-agent",
   "color": "#c026d3",
   "url": "agents",
   "topics": []
  },
  {
   "id": "07",
   "name": "Applications",
   "blurb": "Prompting, RAG, context engineering, LLMOps",
   "color": "#9333ea",
   "url": "applications",
   "topics": [
    {
     "title": "Prompting",
     "url": "prompting",
     "status": "evolving",
     "level": "intro",
     "reviewed": "2026-11-11",
     "widgets": []
    },
    {
     "title": "RAG Basics",
     "url": "rag",
     "status": "evolving",
     "level": "intro",
     "reviewed": "2026-11-12",
     "widgets": []
    }
   ]
  },
  {
   "id": "06",
   "name": "Inference",
   "blurb": "Serving models fast and cheaply",
   "color": "#7c3aed",
   "url": "inference",
   "topics": [
    {
     "title": "Inference Fundamentals",
     "url": "fundamentals-1",
     "status": "stable",
     "level": "intro",
     "reviewed": "2026-12-07",
     "widgets": [
      {
       "name": "Roofline",
       "url": "https://ankitrgupta1.github.io/silicon-to-agents/widgets/roofline.html"
      }
     ]
    },
    {
     "title": "KV Cache",
     "url": "kv-cache",
     "status": "evolving",
     "level": "intermediate",
     "reviewed": "2026-12-07",
     "widgets": [
      {
       "name": "KV-cache calculator",
       "url": "https://ankitrgupta1.github.io/silicon-to-agents/widgets/kv-cache.html"
      }
     ]
    },
    {
     "title": "Inference Cost and Product Decisions",
     "url": "inference-cost",
     "status": "evolving",
     "level": "intro",
     "reviewed": "2026-12-15",
     "widgets": [
      {
       "name": "Cost per token",
       "url": "https://ankitrgupta1.github.io/silicon-to-agents/widgets/cost-per-token.html"
      }
     ]
    },
    {
     "title": "Life of a Request: From App to GPU and Back",
     "url": "request-lifecycle",
     "status": "evolving",
     "level": "intermediate",
     "reviewed": "2026-12-15",
     "widgets": [
      {
       "name": "Continuous batching",
       "url": "https://ankitrgupta1.github.io/silicon-to-agents/widgets/continuous-batching.html"
      }
     ]
    },
    {
     "title": "Other Modalities: Vision, Speech, Images and Video",
     "url": "other-modalities",
     "status": "evolving",
     "level": "intermediate",
     "reviewed": "2026-12-15",
     "widgets": []
    },
    {
     "title": "Serving Engines, Orchestration and Benchmarking",
     "url": "serving-engines",
     "status": "evolving",
     "level": "intermediate",
     "reviewed": "2026-12-07",
     "widgets": [
      {
       "name": "PagedAttention",
       "url": "https://ankitrgupta1.github.io/silicon-to-agents/widgets/paged-attention.html"
      }
     ]
    },
    {
     "title": "Disaggregated Serving",
     "url": "disaggregation",
     "status": "evolving",
     "level": "advanced",
     "reviewed": "2026-12-07",
     "widgets": []
    },
    {
     "title": "Speculative Decoding",
     "url": "speculative-decoding",
     "status": "evolving",
     "level": "intermediate",
     "reviewed": "2026-12-07",
     "widgets": [
      {
       "name": "Speculative decoding",
       "url": "https://ankitrgupta1.github.io/silicon-to-agents/widgets/speculative-decoding.html"
      }
     ]
    },
    {
     "title": "Quantization",
     "url": "quantization",
     "status": "evolving",
     "level": "intermediate",
     "reviewed": "2026-12-07",
     "widgets": [
      {
       "name": "Quantization explorer",
       "url": "https://ankitrgupta1.github.io/silicon-to-agents/widgets/quantization.html"
      }
     ]
    }
   ]
  },
  {
   "id": "05",
   "name": "Training",
   "blurb": "Data, pretraining, post-training",
   "color": "#6d28d9",
   "url": "training",
   "topics": [
    {
     "title": "Train a Tiny GPT",
     "url": "tiny-gpt",
     "status": "stable",
     "level": "intermediate",
     "reviewed": "2026-11-09",
     "widgets": []
    }
   ]
  },
  {
   "id": "04",
   "name": "Architectures",
   "blurb": "Transformers, MoE, efficient attention",
   "color": "#4f46e5",
   "url": "architectures",
   "topics": [
    {
     "title": "The Transformer Block",
     "url": "transformer",
     "status": "stable",
     "level": "intermediate",
     "reviewed": "2026-11-09",
     "widgets": []
    },
    {
     "title": "Mixture of Experts",
     "url": "moe",
     "status": "evolving",
     "level": "intermediate",
     "reviewed": "2026-12-07",
     "widgets": [
      {
       "name": "MoE routing",
       "url": "https://ankitrgupta1.github.io/silicon-to-agents/widgets/moe-routing.html"
      }
     ]
    }
   ]
  },
  {
   "id": "03",
   "name": "Foundations",
   "blurb": "Tokens, embeddings, attention",
   "color": "#2563eb",
   "url": "foundations",
   "topics": [
    {
     "title": "Tokenization",
     "url": "tokenization",
     "status": "stable",
     "level": "intro",
     "reviewed": "2026-11-06",
     "widgets": []
    },
    {
     "title": "Embeddings & Positions",
     "url": "embeddings-positions",
     "status": "stable",
     "level": "intro",
     "reviewed": "2026-11-07",
     "widgets": []
    },
    {
     "title": "Attention",
     "url": "attention",
     "status": "stable",
     "level": "intro",
     "reviewed": "2026-11-06",
     "widgets": []
    },
    {
     "title": "The Language-Modeling Objective",
     "url": "lm-objective",
     "status": "stable",
     "level": "intro",
     "reviewed": "2026-11-07",
     "widgets": []
    }
   ]
  },
  {
   "id": "02",
   "name": "Distributed",
   "blurb": "Splitting models across GPUs",
   "color": "#0d9488",
   "url": "distributed",
   "topics": [
    {
     "title": "Model Parallelism for Inference",
     "url": "parallelism",
     "status": "evolving",
     "level": "intermediate",
     "reviewed": "2026-12-07",
     "widgets": [
      {
       "name": "MoE routing",
       "url": "https://ankitrgupta1.github.io/silicon-to-agents/widgets/moe-routing.html"
      }
     ]
    }
   ]
  },
  {
   "id": "01",
   "name": "Systems",
   "blurb": "Kernels, compilers, CUDA",
   "color": "#0891b2",
   "url": "systems",
   "topics": [
    {
     "title": "Kernels, Fusion and Compilers",
     "url": "kernels-and-compilers",
     "status": "evolving",
     "level": "intro",
     "reviewed": "2026-12-07",
     "widgets": []
    }
   ]
  },
  {
   "id": "00",
   "name": "Hardware",
   "blurb": "GPUs, memory, networks, power",
   "color": "#0284c7",
   "url": "hardware",
   "topics": [
    {
     "title": "Interconnects: NVLink, InfiniBand and Ethernet",
     "url": "interconnects",
     "status": "evolving",
     "level": "intermediate",
     "reviewed": "2026-12-14",
     "widgets": []
    },
    {
     "title": "Datacenter Physics: Power, Cooling and Reliability",
     "url": "datacenter-physics",
     "status": "evolving",
     "level": "intro",
     "reviewed": "2026-12-14",
     "widgets": []
    },
    {
     "title": "High Bandwidth Memory (HBM)",
     "url": "hbm",
     "status": "evolving",
     "level": "intermediate",
     "reviewed": "2026-12-09",
     "widgets": []
    },
    {
     "title": "GPU Architecture and Generations",
     "url": "gpu-architecture",
     "status": "evolving",
     "level": "intro",
     "reviewed": "2026-12-09",
     "widgets": []
    }
   ]
  }
 ],
 "side": [
  {
   "id": "pre",
   "name": "Prerequisites",
   "blurb": "Math and PyTorch you need first",
   "color": "#64748b",
   "url": "prereqs",
   "topics": [
    {
     "title": "Linear Algebra",
     "url": "linear-algebra",
     "status": "stable",
     "level": "intro",
     "reviewed": "2026-11-10",
     "widgets": []
    },
    {
     "title": "Probability & Information",
     "url": "probability",
     "status": "stable",
     "level": "intro",
     "reviewed": "2026-11-10",
     "widgets": []
    },
    {
     "title": "Calculus & Backprop",
     "url": "backprop",
     "status": "stable",
     "level": "intro",
     "reviewed": "2026-11-10",
     "widgets": []
    },
    {
     "title": "Python & PyTorch",
     "url": "pytorch",
     "status": "stable",
     "level": "intro",
     "reviewed": "2026-11-10",
     "widgets": []
    }
   ]
  },
  {
   "id": "x",
   "name": "Cross-cutting",
   "blurb": "Evals, safety and security, cost",
   "color": "#475569",
   "url": "cross-cutting",
   "topics": []
  }
 ]
}
:::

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

::::{grid} 1 2 4 4
:class: s2a-widgets

:::{card} Roofline
:link: https://ankitrgupta1.github.io/silicon-to-agents/widgets/roofline.html
Why prefill is compute-bound and decode is memory-bound.
:::

:::{card} KV-cache calculator
:link: https://ankitrgupta1.github.io/silicon-to-agents/widgets/kv-cache.html
How much memory each user's context really costs.
:::

:::{card} Continuous batching
:link: https://ankitrgupta1.github.io/silicon-to-agents/widgets/continuous-batching.html
Step through a serving engine's scheduler.
:::

:::{card} PagedAttention
:link: https://ankitrgupta1.github.io/silicon-to-agents/widgets/paged-attention.html
Reserved vs paged KV memory.
:::

:::{card} Quantization
:link: https://ankitrgupta1.github.io/silicon-to-agents/widgets/quantization.html
Block scaling and what precision you lose.
:::

:::{card} Speculative decoding
:link: https://ankitrgupta1.github.io/silicon-to-agents/widgets/speculative-decoding.html
Draft, verify, accept, step by step.
:::

:::{card} MoE routing
:link: https://ankitrgupta1.github.io/silicon-to-agents/widgets/moe-routing.html
Routers, top-k experts and hot experts.
:::

:::{card} Cost per token
:link: https://ankitrgupta1.github.io/silicon-to-agents/widgets/cost-per-token.html
Which GPU is really cheaper per million tokens.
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
