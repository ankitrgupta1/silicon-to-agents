# Cross-cutting

Questions that don't belong to one layer. Each has its main home somewhere in the stack; this page shows where to look.

## Follow one question through the stack

| Question | Where it's answered |
|---|---|
| **Is it any good?** | Scoring a model's guesses: [the language-modeling objective](../03-foundations/lm-objective.md) → checking quality after [quantization](../06-inference/quantization.md) → testing an app: [Evals and LLMOps](../07-applications/llmops.md) → testing something that acts: [Agent evals](../08-agents/agent-evals.md) |
| **What does it cost?** | Watts and racks: [Datacenter physics](../00-hardware/datacenter-physics.md) → dollars per token: [Inference cost](../06-inference/inference-cost.md) → sending easy requests to small models: [Evals and LLMOps](../07-applications/llmops.md) → what a loop costs: [The agent loop](../08-agents/agent-loop.md) |
| **Is it safe?** | Shared caches that leak: [Serving engines](../06-inference/serving-engines.md) → checks around a model call: [Evals and LLMOps](../07-applications/llmops.md) → tools and hidden orders: [Agent security](../08-agents/agent-security.md) |
| **Why is it slow?** | The two limits: [Inference fundamentals](../06-inference/fundamentals.md) → where the time goes: [Life of a request](../06-inference/request-lifecycle.md) → waiting for new GPUs: [Running inference in production](../06-inference/production.md) |
| **What about images and speech?** | [Other modalities](../06-inference/other-modalities.md) |
| **Can I run it myself?** | On your own machine: [GPU architecture](../00-hardware/gpu-architecture.md) → fitting it in memory: [Quantization](../06-inference/quantization.md) and the [KV cache](../06-inference/kv-cache.md) → API or self-host: [Inference cost](../06-inference/inference-cost.md) |

## Not covered yet

| Topic | What it will cover | Status |
|---|---|---|
| Benchmarks | How public benchmarks are built, contamination, reading a leaderboard | planned |
| Model safety | Alignment, red-teaming, jailbreaks, supply chain | planned |

## Go deeper

- [*Machine Learning Systems*](https://mlsysbook.ai/), Harvard: a free textbook that crosses the whole stack from the systems side
