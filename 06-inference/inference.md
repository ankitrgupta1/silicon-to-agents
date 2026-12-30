# 06 · Inference

Running a trained model fast and cheaply: from one forward pass to serving a crowd from a cluster.

## Why this layer matters

A model is trained once and then run every time anyone uses it, so this is where the day-to-day cost and the waiting come from. One fact explains most of the layer: reading a prompt is limited by compute, and writing a reply is limited by memory bandwidth. Almost every technique here helps one of the two.

```mermaid
flowchart BT
  A["<b>07 · Applications</b><br/>prompts, retrieval"]:::neutral
  H["<b>06 · Inference</b><br/>cache, batch, serve"]:::here
  B["<b>05 · Training</b><br/>the weights"]:::neutral
  H -- "gives: tokens per second, at a price" --> A
  B -- "gives: weights to run" --> H
  classDef here fill:#dbe7ff,stroke:#2f6feb,stroke-width:2px,rx:12,ry:12,color:#0b1f44
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
```

*Where Inference sits: what it takes from the layer below and gives to the layer above.*

## Read in this order

1. **[Inference fundamentals](fundamentals.md)**\
   Why are the first token and the rest limited by different things? Try it: [roofline](https://ankitrgupta1.github.io/silicon-to-agents/widgets/roofline.html).
2. **[KV cache](kv-cache.md)**\
   What fills up GPU memory while a model writes? Try it: [calculator](https://ankitrgupta1.github.io/silicon-to-agents/widgets/kv-cache.html) · [notebook](../calculators/kv-cache.ipynb).
3. **[Quantization](quantization.md)**\
   How few bits can a weight have before quality suffers? Try it: [block quantization](https://ankitrgupta1.github.io/silicon-to-agents/widgets/quantization.html).
4. **[Speculative decoding](speculative-decoding.md)**\
   How can guessing make a model faster without changing its answers? Try it: [step by step](https://ankitrgupta1.github.io/silicon-to-agents/widgets/speculative-decoding.html).
5. **[Serving engines](serving-engines.md)**\
   What does vLLM do for you? Try it: [PagedAttention](https://ankitrgupta1.github.io/silicon-to-agents/widgets/paged-attention.html).
6. **[Life of a request](request-lifecycle.md)**\
   Where does the time go between *send* and the first word? Try it: [continuous batching](https://ankitrgupta1.github.io/silicon-to-agents/widgets/continuous-batching.html).
7. **[Disaggregated serving](disaggregation.md)**\
   When should reading and writing run on different GPUs?
8. **[Running inference in production](production.md)**\
   How do you keep it fast when traffic jumps? Try it: [autoscaling](https://ankitrgupta1.github.io/silicon-to-agents/widgets/autoscaling.html) · [self-hosted stack](https://ankitrgupta1.github.io/silicon-to-agents/widgets/self-hosted-stack.html).
9. **[Inference cost and product decisions](inference-cost.md)**\
   Should you call an API or run your own? Try it: [cost per token](https://ankitrgupta1.github.io/silicon-to-agents/widgets/cost-per-token.html).
10. **[Other modalities](other-modalities.md)**\
   What changes for images, speech and video?

In a hurry? The first three pages explain most of what you'll meet at work.

## You've got it when you can

- estimate how many users fit on one GPU for a given model and context length
- look at a slow response and say whether prefill, decode or the queue is to blame
- explain why an idle GPU can make a cheap model expensive

## Not covered yet

| Topic | What it will cover | Status |
|---|---|---|
| Local engines | llama.cpp, Ollama and MLX in depth (running a model on your own machine is introduced in [GPU architecture](../00-hardware/gpu-architecture.md)) | planned |

## Go deeper

- *Inference Engineering*, Philip Kiely (Baseten Books, 2026): the book this layer follows
- [*Efficient Memory Management for LLM Serving with PagedAttention*](https://arxiv.org/abs/2309.06180) (2023): the vLLM paper
- [*How to Scale Your Model*, inference chapter](https://jax-ml.github.io/scaling-book/inference/): the arithmetic, worked through
