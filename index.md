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

[Find your path](#the-stack) [Try a widget](#widgets) [What's new](CHANGELOG.md)
::::
:::::

(the-stack)=
## The stack

Each layer builds on the one below, from the silicon at the bottom to the agents on top. Explore it layer by layer, or pick a guided path to see your route through it.

:::{anywidget} widgets/stack-explorer.mjs
{
 "layers": [
  {
   "id": "08",
   "name": "Agents",
   "blurb": "Models that act: tools, planning, memory, other agents",
   "color": "#c026d3",
   "restsOn": "An agent is an app that loops: prompt the model, call a tool, read the result, repeat.",
   "url": "agents",
   "topics": [
    {
     "title": "The Agent Loop",
     "url": "agent-loop",
     "status": "evolving",
     "level": "intro",
     "reviewed": "2026-12-30",
     "widgets": [
      {
       "name": "Agent loop, lap by lap",
       "url": "https://ankitrgupta1.github.io/silicon-to-agents/widgets/agent-loop.html"
      }
     ]
    },
    {
     "title": "MCP: the Model Context Protocol",
     "url": "mcp",
     "status": "evolving",
     "level": "intermediate",
     "reviewed": "2026-12-30",
     "widgets": [
      {
       "name": "MCP message by message",
       "url": "https://ankitrgupta1.github.io/silicon-to-agents/widgets/mcp-flow.html"
      }
     ]
    },
    {
     "title": "Agent Skills",
     "url": "agent-skills",
     "status": "evolving",
     "level": "intermediate",
     "reviewed": "2026-12-24",
     "widgets": [
      {
       "name": "Skill shelf",
       "url": "https://ankitrgupta1.github.io/silicon-to-agents/widgets/skill-shelf.html"
      }
     ]
    },
    {
     "title": "Agent memory across sessions",
     "url": "memory",
     "status": "evolving",
     "level": "intermediate",
     "reviewed": "2026-12-24",
     "widgets": [
      {
       "name": "Memory notebook",
       "url": "https://ankitrgupta1.github.io/silicon-to-agents/widgets/memory-notebook.html"
      }
     ]
    },
    {
     "title": "Multi-agent systems and A2A",
     "url": "multi-agent",
     "status": "evolving",
     "level": "intermediate",
     "reviewed": "2026-12-30",
     "widgets": []
    },
    {
     "title": "Agent evals",
     "url": "agent-evals",
     "status": "evolving",
     "level": "intermediate",
     "reviewed": "2026-12-24",
     "widgets": [
      {
       "name": "Grade the path",
       "url": "https://ankitrgupta1.github.io/silicon-to-agents/widgets/agent-eval-runs.html"
      }
     ]
    },
    {
     "title": "Agent security",
     "url": "agent-security",
     "status": "evolving",
     "level": "intermediate",
     "reviewed": "2026-12-24",
     "widgets": [
      {
       "name": "Stop a prompt injection",
       "url": "https://ankitrgupta1.github.io/silicon-to-agents/widgets/injection-defences.html"
      }
     ]
    }
   ],
   "coming": [
    {
     "title": "Agent types",
     "covers": "Coding, deep research, computer use and voice"
    },
    {
     "title": "Frameworks",
     "covers": "Patterns first, then the Agents SDKs, LangGraph, smolagents and others"
    },
    {
     "title": "AGENTS.md",
     "covers": "Telling coding agents how a repository works"
    }
   ]
  },
  {
   "id": "07",
   "name": "Applications",
   "blurb": "Prompting, retrieval and context: getting useful work from a model",
   "color": "#9333ea",
   "restsOn": "Every prompt is a request to a served model, so its speed and cost come from inference.",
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
    },
    {
     "title": "Context engineering",
     "url": "context-engineering",
     "status": "evolving",
     "level": "intermediate",
     "reviewed": "2026-12-30",
     "widgets": [
      {
       "name": "Tool call flow",
       "url": "https://ankitrgupta1.github.io/silicon-to-agents/widgets/tool-call-flow.html"
      },
      {
       "name": "Context budget",
       "url": "https://ankitrgupta1.github.io/silicon-to-agents/widgets/context-budget.html"
      }
     ]
    },
    {
     "title": "Evals and LLMOps",
     "url": "llmops",
     "status": "evolving",
     "level": "intermediate",
     "reviewed": "2026-12-30",
     "widgets": [
      {
       "name": "LLM judge check",
       "url": "https://ankitrgupta1.github.io/silicon-to-agents/widgets/judge-check.html"
      },
      {
       "name": "Model routing",
       "url": "https://ankitrgupta1.github.io/silicon-to-agents/widgets/model-routing.html"
      }
     ]
    }
   ],
   "coming": [
    {
     "title": "Fine-tuning for apps",
     "covers": "When to fine-tune, prompt or retrieve; serving LoRA adapters"
    },
    {
     "title": "RAG in depth",
     "covers": "Vector indexes, query rewriting and measuring answers (the basics are in RAG basics)"
    }
   ]
  },
  {
   "id": "06",
   "name": "Inference",
   "blurb": "Running a trained model fast and cheaply, for many users at once",
   "color": "#7c3aed",
   "restsOn": "Serving runs the weights that training produced, forward only, with many users sharing the GPU.",
   "url": "inference",
   "topics": [
    {
     "title": "Inference Fundamentals",
     "url": "fundamentals-1",
     "status": "stable",
     "level": "intro",
     "reviewed": "2026-12-26",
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
     "reviewed": "2026-12-26",
     "widgets": [
      {
       "name": "KV-cache calculator",
       "url": "https://ankitrgupta1.github.io/silicon-to-agents/widgets/kv-cache.html"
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
    },
    {
     "title": "Speculative Decoding",
     "url": "speculative-decoding",
     "status": "evolving",
     "level": "intermediate",
     "reviewed": "2026-12-26",
     "widgets": [
      {
       "name": "Speculative decoding",
       "url": "https://ankitrgupta1.github.io/silicon-to-agents/widgets/speculative-decoding.html"
      }
     ]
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
     "title": "Life of a Request: From App to GPU and Back",
     "url": "request-lifecycle",
     "status": "evolving",
     "level": "intermediate",
     "reviewed": "2026-12-24",
     "widgets": [
      {
       "name": "Continuous batching",
       "url": "https://ankitrgupta1.github.io/silicon-to-agents/widgets/continuous-batching.html"
      }
     ]
    },
    {
     "title": "Disaggregated Serving",
     "url": "disaggregation",
     "status": "evolving",
     "level": "advanced",
     "reviewed": "2026-12-25",
     "widgets": []
    },
    {
     "title": "Running Inference in Production: Autoscaling, Cold Starts and Observability",
     "url": "production",
     "status": "evolving",
     "level": "intermediate",
     "reviewed": "2026-12-16",
     "widgets": [
      {
       "name": "Autoscaling",
       "url": "https://ankitrgupta1.github.io/silicon-to-agents/widgets/autoscaling.html"
      },
      {
       "name": "Self-hosted stack",
       "url": "https://ankitrgupta1.github.io/silicon-to-agents/widgets/self-hosted-stack.html"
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
     "title": "Other Modalities: Vision, Speech, Images and Video",
     "url": "other-modalities",
     "status": "evolving",
     "level": "intermediate",
     "reviewed": "2026-12-15",
     "widgets": []
    }
   ],
   "coming": [
    {
     "title": "Local engines",
     "covers": "llama.cpp, Ollama and MLX in depth (running a model on your own machine is introduced in GPU architecture)"
    }
   ]
  },
  {
   "id": "05",
   "name": "Training",
   "blurb": "Fitting the weights: data, pretraining, post-training",
   "color": "#6d28d9",
   "restsOn": "Training fits an architecture's weights to data, one gradient step at a time.",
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
   ],
   "coming": [
    {
     "title": "Data",
     "covers": "Web crawls, deduplication, quality filtering, synthetic data"
    },
    {
     "title": "Pretraining and scaling laws",
     "covers": "Chinchilla, over-training, learning-rate schedules, stability"
    },
    {
     "title": "Post-training",
     "covers": "SFT, chat templates, LoRA and QLoRA, preference optimization (LoRA's maths is in Linear algebra)"
    },
    {
     "title": "RL for reasoning",
     "covers": "Verifiable rewards, GRPO, reward hacking"
    },
    {
     "title": "Test-time compute",
     "covers": "Chain of thought, best-of-N, thinking budgets"
    },
    {
     "title": "Distillation and merging",
     "covers": "Teaching small models from large ones; combining models"
    },
    {
     "title": "Alignment and interpretability",
     "covers": "Constitutional approaches, refusals, probing, sparse autoencoders"
    }
   ]
  },
  {
   "id": "04",
   "name": "Architectures",
   "blurb": "How the pieces are arranged: transformer blocks, experts, efficient attention",
   "color": "#4f46e5",
   "restsOn": "Architectures arrange the foundations, attention and embeddings, into repeated blocks.",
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
     "reviewed": "2026-12-25",
     "widgets": [
      {
       "name": "MoE routing",
       "url": "https://ankitrgupta1.github.io/silicon-to-agents/widgets/moe-routing.html"
      }
     ]
    },
    {
     "title": "Efficient Attention: Sliding Window, Linear, Gated, Compressed and MLA",
     "url": "efficient-attention",
     "status": "evolving",
     "level": "intermediate",
     "reviewed": "2026-12-16",
     "widgets": [
      {
       "name": "Efficient attention",
       "url": "https://ankitrgupta1.github.io/silicon-to-agents/widgets/efficient-attention.html"
      }
     ]
    }
   ],
   "coming": [
    {
     "title": "State-space models",
     "covers": "Mamba, RWKV and other recurrent designs in depth (linear attention and hybrids are in Efficient attention)"
    },
    {
     "title": "Other directions",
     "covers": "Diffusion language models, recurrent depth, byte-level models"
    },
    {
     "title": "Multimodal models",
     "covers": "Native multimodal designs (how vision and speech are served is in Other modalities)"
    }
   ]
  },
  {
   "id": "03",
   "name": "Foundations",
   "blurb": "The core ideas: tokens, embeddings, attention, next-token prediction",
   "color": "#2563eb",
   "restsOn": "Under the ideas it's all matrix multiplies, and big models need more GPUs than one.",
   "url": "foundations",
   "topics": [
    {
     "title": "Tokenization",
     "url": "tokenization",
     "status": "stable",
     "level": "intro",
     "reviewed": "2026-12-30",
     "widgets": []
    },
    {
     "title": "Embeddings & Positions",
     "url": "embeddings-positions",
     "status": "stable",
     "level": "intro",
     "reviewed": "2026-12-30",
     "widgets": []
    },
    {
     "title": "Attention",
     "url": "attention",
     "status": "stable",
     "level": "intro",
     "reviewed": "2026-12-30",
     "widgets": [
      {
       "name": "Attention",
       "url": "https://ankitrgupta1.github.io/silicon-to-agents/widgets/attention.html"
      }
     ]
    },
    {
     "title": "The Language-Modeling Objective",
     "url": "lm-objective",
     "status": "stable",
     "level": "intro",
     "reviewed": "2026-12-30",
     "widgets": []
    }
   ],
   "coming": []
  },
  {
   "id": "02",
   "name": "Distributed",
   "blurb": "Splitting a model and its work across many GPUs",
   "color": "#0d9488",
   "restsOn": "Each GPU's share of the work still runs as kernels on that GPU.",
   "url": "distributed",
   "topics": [
    {
     "title": "Model Parallelism for Inference",
     "url": "parallelism",
     "status": "evolving",
     "level": "intermediate",
     "reviewed": "2026-12-25",
     "widgets": [
      {
       "name": "MoE routing",
       "url": "https://ankitrgupta1.github.io/silicon-to-agents/widgets/moe-routing.html"
      }
     ]
    }
   ],
   "coming": [
    {
     "title": "Collectives",
     "covers": "All-reduce, all-gather and all-to-all; NCCL; ring against tree"
    },
    {
     "title": "Data and context parallelism",
     "covers": "Copies of the model on different data; one long sequence split across GPUs"
    },
    {
     "title": "ZeRO and FSDP",
     "covers": "Sharding optimizer state, gradients and weights"
    },
    {
     "title": "Training memory",
     "covers": "Activation checkpointing, gradient accumulation, mixed precision"
    },
    {
     "title": "Reliability at scale",
     "covers": "Checkpointing and recovery (failure rates are in Datacenter physics)"
    },
    {
     "title": "RL infrastructure",
     "covers": "Separating rollouts from learning, with inference engines in the loop"
    }
   ]
  },
  {
   "id": "01",
   "name": "Systems",
   "blurb": "Kernels and compilers: turning math into fast GPU code",
   "color": "#0891b2",
   "restsOn": "Kernels are written to fit the GPU's cores and memory hierarchy.",
   "url": "systems",
   "topics": [
    {
     "title": "Kernels, Fusion and Compilers",
     "url": "kernels-and-compilers",
     "status": "evolving",
     "level": "intro",
     "reviewed": "2026-12-26",
     "widgets": []
    }
   ],
   "coming": [
    {
     "title": "CUDA programming in depth",
     "covers": "Grids, blocks, threads, memory coalescing, occupancy (the basics are in Kernels, fusion and compilers)"
    },
    {
     "title": "Writing a kernel",
     "covers": "Matrix multiply and attention from scratch in Triton or CUDA"
    },
    {
     "title": "Compiler internals",
     "covers": "XLA, MLIR and what the graph looks like at each stage"
    },
    {
     "title": "Profiling lab",
     "covers": "Reading a real Nsight or PyTorch profiler trace"
    },
    {
     "title": "AI-written kernels",
     "covers": "Models that search for faster kernels, and how to benchmark them fairly"
    }
   ]
  },
  {
   "id": "00",
   "name": "Hardware",
   "blurb": "Where the math physically happens: chips, memory, networks, power",
   "color": "#0284c7",
   "restsOn": "The bottom of the stack: electrons, wires and watts.",
   "url": "hardware",
   "topics": [
    {
     "title": "GPU Architecture and Generations",
     "url": "gpu-architecture",
     "status": "evolving",
     "level": "intro",
     "reviewed": "2026-12-09",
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
     "title": "Interconnects: NVLink, InfiniBand and Ethernet",
     "url": "interconnects",
     "status": "evolving",
     "level": "intermediate",
     "reviewed": "2026-12-26",
     "widgets": []
    },
    {
     "title": "Datacenter Physics: Power, Cooling and Reliability",
     "url": "datacenter-physics",
     "status": "evolving",
     "level": "intro",
     "reviewed": "2026-12-14",
     "widgets": []
    }
   ],
   "coming": [
    {
     "title": "Number formats",
     "covers": "FP32, BF16, FP8 and FP4 side by side (what they mean for inference is in Quantization)"
    },
    {
     "title": "Current accelerators",
     "covers": "AMD Instinct, Google TPUs, Trainium and wafer-scale chips in depth (a short tour is in GPU architecture)"
    },
    {
     "title": "Other links",
     "covers": "PCIe, UALink and the TPU interconnect"
    },
    {
     "title": "Hardware cards",
     "covers": "Versioned, sourced spec sheets that the calculators can read"
    }
   ]
  }
 ],
 "side": [
  {
   "id": "pre",
   "name": "Prerequisites",
   "blurb": "The math and PyTorch you need before the stack",
   "color": "#b45309",
   "restsOn": "",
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
   ],
   "coming": [
    {
     "title": "Optimization",
     "covers": "SGD, momentum, Adam and AdamW, learning-rate schedules (AdamW in brief is in Train a tiny GPT)"
    },
    {
     "title": "ML basics",
     "covers": "MLPs, overfitting, regularization, train, validation and test splits"
    }
   ]
  },
  {
   "id": "x",
   "name": "Cross-cutting",
   "blurb": "Concerns that span every layer: evals, safety, cost",
   "color": "#475569",
   "restsOn": "",
   "url": "cross-cutting",
   "topics": [],
   "coming": [
    {
     "title": "Benchmarks",
     "covers": "How public benchmarks are built, contamination, reading a leaderboard"
    },
    {
     "title": "Model safety",
     "covers": "Alignment, red-teaming, jailbreaks, supply chain"
    }
   ]
  }
 ],
 "pathways": [
  {
   "id": "fundamentals",
   "name": "Fundamentals",
   "intro": "For people new to machine learning. Math and intuition first, then building a tiny GPT by hand, then using real models.",
   "goal": "explain how a transformer produces text, code one from scratch, and build a simple retrieval-augmented app.",
   "url": "fundamentals",
   "steps": [
    {
     "n": 1,
     "title": "Linear algebra and probability",
     "layer": "pre",
     "url": "linear-algebra",
     "state": "ready"
    },
    {
     "n": 2,
     "title": "Backprop by hand",
     "layer": "pre",
     "url": "backprop",
     "state": "ready"
    },
    {
     "n": 3,
     "title": "Python & PyTorch basics",
     "layer": "pre",
     "url": "pytorch",
     "state": "ready"
    },
    {
     "n": 4,
     "title": "Tokenization",
     "layer": "03",
     "url": "tokenization",
     "state": "ready"
    },
    {
     "n": 5,
     "title": "Embeddings & positions",
     "layer": "03",
     "url": "embeddings-positions",
     "state": "ready"
    },
    {
     "n": 6,
     "title": "Attention",
     "layer": "03",
     "url": "attention",
     "state": "ready"
    },
    {
     "n": 7,
     "title": "Next-token prediction, loss & perplexity",
     "layer": "03",
     "url": "lm-objective",
     "state": "ready"
    },
    {
     "n": 8,
     "title": "The transformer block",
     "layer": "04",
     "url": "transformer",
     "state": "ready"
    },
    {
     "n": 9,
     "title": "Train a tiny GPT",
     "layer": "05",
     "url": "tiny-gpt",
     "state": "ready"
    },
    {
     "n": 10,
     "title": "Prompting",
     "layer": "07",
     "url": "prompting",
     "state": "ready"
    },
    {
     "n": 11,
     "title": "RAG basics",
     "layer": "07",
     "url": "rag",
     "state": "ready"
    }
   ]
  },
  {
   "id": "builder",
   "name": "Builder",
   "intro": "For people building apps and agents. Starts at the top of the stack and goes down only as far as it changes your decisions: latency, cost and reliability.",
   "goal": "build an agent with tools and memory, evaluate it, secure it, and estimate what it costs to run and why.",
   "url": "builder",
   "steps": [
    {
     "n": 1,
     "title": "Prompting & structured outputs",
     "layer": "07",
     "url": "prompting",
     "state": "ready"
    },
    {
     "n": 2,
     "title": "RAG & context engineering",
     "layer": "07",
     "url": "rag",
     "state": "ready"
    },
    {
     "n": 3,
     "title": "The agent loop & tool calling",
     "layer": "08",
     "url": "agent-loop",
     "state": "ready"
    },
    {
     "n": 4,
     "title": "Protocols: MCP & A2A",
     "layer": "08",
     "url": "mcp",
     "state": "ready"
    },
    {
     "n": 5,
     "title": "Memory, skills & multi-agent patterns",
     "layer": "08",
     "url": "memory",
     "state": "ready"
    },
    {
     "n": 6,
     "title": "Evals for apps and agents",
     "layer": "07",
     "url": "llmops",
     "state": "ready"
    },
    {
     "n": 7,
     "title": "Agent security",
     "layer": "08",
     "url": "agent-security",
     "state": "ready"
    },
    {
     "n": 8,
     "title": "Attention, just enough",
     "layer": "03",
     "url": "attention",
     "state": "ready"
    },
    {
     "n": 9,
     "title": "KV cache & why context costs money",
     "layer": "06",
     "url": "kv-cache",
     "state": "ready"
    },
    {
     "n": 10,
     "title": "Quantization & serving engines",
     "layer": "06",
     "url": "quantization",
     "state": "ready"
    },
    {
     "n": 11,
     "title": "Cost per token & per agent task",
     "layer": "06",
     "url": "inference-cost",
     "state": "ready"
    }
   ]
  },
  {
   "id": "practitioner",
   "name": "Practitioner",
   "intro": "For people who want the deep internals. Builds a model from scratch, then follows it down to kernels and hardware and back up to serving at scale.",
   "goal": "train a small chat model end to end, write and profile a GPU kernel, reason about parallelism plans, and serve a model efficiently.",
   "url": "practitioner",
   "steps": [
    {
     "n": 1,
     "title": "Attention & the transformer",
     "layer": "03",
     "url": "attention",
     "state": "ready"
    },
    {
     "n": 2,
     "title": "GPT from scratch",
     "layer": "03",
     "url": "lm-objective",
     "state": "ready"
    },
    {
     "n": 3,
     "title": "MoE, state-space & hybrid models",
     "layer": "04",
     "url": "moe",
     "state": "ready"
    },
    {
     "n": 4,
     "title": "Data & scaling laws",
     "layer": "05",
     "url": "training",
     "state": "planned"
    },
    {
     "n": 5,
     "title": "Post-training & RL for reasoning",
     "layer": "05",
     "url": "training",
     "state": "planned"
    },
    {
     "n": 6,
     "title": "GPU architecture & rooflines",
     "layer": "00",
     "url": "gpu-architecture",
     "state": "ready"
    },
    {
     "n": 7,
     "title": "CUDA & Triton kernels",
     "layer": "01",
     "url": "kernels-and-compilers",
     "state": "ready"
    },
    {
     "n": 8,
     "title": "FlashAttention",
     "layer": "01",
     "url": "kernels-and-compilers",
     "state": "ready"
    },
    {
     "n": 9,
     "title": "Collectives & parallelism",
     "layer": "02",
     "url": "parallelism",
     "state": "ready"
    },
    {
     "n": 10,
     "title": "KV cache, quantization, speculative decoding",
     "layer": "06",
     "url": "kv-cache",
     "state": "ready"
    },
    {
     "n": 11,
     "title": "Serving at scale",
     "layer": "06",
     "url": "serving-engines",
     "state": "ready"
    },
    {
     "n": 12,
     "title": "Wrap your model in an agent",
     "layer": "08",
     "url": "agent-loop",
     "state": "ready"
    }
   ]
  }
 ]
}
:::

(widgets)=
## Play with the ideas

Interactive widgets for the core concepts. They run in your browser, no install needed.

### Models and inference

::::{grid} 1 2 3 3
:class: s2a-widgets

:::{card} Attention
:link: https://ankitrgupta1.github.io/silicon-to-agents/widgets/attention.html
Pick a word and see which other words it looks at, and why.
:::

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
