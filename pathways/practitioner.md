# Practitioner path

For people who want the deep internals. Builds a model from scratch, then follows it down to kernels and hardware and back up to serving at scale.

**You'll be able to:** train a small chat model end to end, write and profile a GPU kernel, reason about parallelism plans, and serve a model efficiently.

| # | Step | Where | Status |
|---|---|---|---|
| 1 | Attention & the transformer | [Attention](../03-foundations/attention.md) · [The transformer block](../04-architectures/transformer.md) · [lab](../labs/transformer-block.ipynb) | draft |
| 2 | GPT from scratch | [LM objective](../03-foundations/lm-objective.md) · [Train a tiny GPT](../05-training/tiny-gpt.md) · [lab](../labs/tiny-gpt.ipynb) | draft |
| 3 | MoE, state-space & hybrid models | [Mixture of experts](../04-architectures/moe.md) · [Efficient attention and hybrids](../04-architectures/efficient-attention.md) · state-space models (planned) | draft |
| 4 | Data & scaling laws | [05 Training](../05-training/training.md) | planned |
| 5 | Post-training & RL for reasoning | [05 Training](../05-training/training.md) | planned |
| 6 | GPU architecture & rooflines | [GPU architecture](../00-hardware/gpu-architecture.md) · [HBM](../00-hardware/hbm.md) · [Rooflines](../06-inference/fundamentals.md) | draft |
| 7 | CUDA & Triton kernels | [Kernels and compilers](../01-systems/kernels-and-compilers.md) | draft |
| 8 | FlashAttention | [Kernels and compilers](../01-systems/kernels-and-compilers.md) | draft |
| 9 | Collectives & parallelism | [Parallelism](../02-distributed/parallelism.md) · [Interconnects](../00-hardware/interconnects.md) | draft |
| 10 | KV cache, quantization, speculative decoding | [KV cache](../06-inference/kv-cache.md) · [calculator](../calculators/kv-cache.ipynb) · [Quantization](../06-inference/quantization.md) · [Speculative decoding](../06-inference/speculative-decoding.md) | draft |
| 11 | Serving at scale | [Serving engines](../06-inference/serving-engines.md) · [Disaggregation](../06-inference/disaggregation.md) · [Production](../06-inference/production.md) | draft |
| 12 | Wrap your model in an agent | [The agent loop](../08-agents/agent-loop.md) · [lab](../labs/agent-loop.ipynb) | draft |

**Capstone:** train a tiny chat model, quantize it, serve it, expose it over MCP, wrap it in an agent and evaluate it, comparing measured speed against roofline predictions.
