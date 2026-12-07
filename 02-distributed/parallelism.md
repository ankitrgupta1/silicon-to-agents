---
id: distributed.parallelism
title: Model Parallelism for Inference
layer: 02-distributed
pathways: [practitioner]
level: intermediate
prereqs: [architectures.transformer, inference.fundamentals]
status: evolving
last_reviewed: 2026-12-06
review_every_days: 120
---

# Model Parallelism for Inference

## TL;DR

Big models don't fit on one GPU: a trillion parameters in 8-bit is about a terabyte of weights. **Tensor parallelism** splits every layer across GPUs so each token is processed faster, but needs two all-reduces per layer over very fast links, so it stays inside one server. **Pipeline parallelism** gives each GPU a group of layers and suits slower links between servers. **Expert parallelism** spreads a mixture-of-experts model's experts across GPUs. Large deployments combine them.

## Intuition

Think of a model as an assembly line of 60–100 stations (layers). Each station has an attention part and a feed-forward (MLP) part, each with its own weights.

- **Tensor parallelism:** every station is staffed by four workers, each handling a quarter of that station's job, who pool their results before passing the item on. The item moves through the line faster, but the workers must talk constantly.
- **Pipeline parallelism:** worker 1 runs stations 1–20, worker 2 stations 21–40, and so on, like a relay. Little talking, but for a single item only one worker is busy at a time, so you keep many items moving down the line at once.
- **Expert parallelism:** in an MoE model, the specialists are split across rooms, and each token is sent to the rooms holding its chosen specialists.

## How it works

### Tensor parallelism (TP)

Each GPU holds **a slice of every layer's attention and MLP weights** (and its share of the KV cache, since attention heads are split too). For each token, all GPUs work on the same layer at the same time, each on its slice.

The [Megatron-LM](https://arxiv.org/abs/1909.08053) trick keeps communication down. In the MLP, the first matrices are split by **columns**, so each GPU computes its own subset of hidden units; the last matrix is split by **rows** to line up with exactly those units. Each GPU can run the whole MLP on its slice without talking, ending with a *partial sum* of the output. One **all-reduce** (every GPU adds up the partials and gets the same total) finishes the MLP. Attention is split the same way, by heads. So:

> In tensor parallelism, each transformer layer needs **two all-reduces per forward pass**: one after attention and one after the MLP.

The weights never move; only the partial results are combined. Because that happens twice per layer for every token, the links must be very fast, which in practice means NVLink within one server ("node"). TP is the choice for **lower latency**.

### Pipeline parallelism (PP)

Split the layers into contiguous **stages**, one per GPU or group of GPUs, and pass activations from stage to stage. There is one hand-off per stage boundary, so it tolerates slower links between servers. A single request doesn't get faster, since stages run in order and the others wait (the "bubble"). With m micro-batches or requests in flight across p stages, a simple ([GPipe](https://arxiv.org/abs/1811.06965)-style) schedule leaves a fraction `(p − 1) / (m + p − 1)` idle, so it needs lots of concurrent work. PP is mainly for **fitting** a model across servers.

### Expert parallelism (EP)

In a mixture-of-experts (see [04 · Architectures](../04-architectures/architectures.md)) model, place different experts on different GPUs. After the router picks experts for each token, an **all-to-all** sends each token to the GPUs that hold its experts and brings the results back. Attention can be replicated or tensor-parallel. EP spreads the huge expert weights and lets many tokens share each expert, which raises **throughput** (the book's framing). Its costs are the all-to-all traffic and load imbalance when popular experts get more tokens than others.

### Combining them

A common layout is **TP inside each server and PP (or EP) across servers**. With five servers of four GPUs each, you might run five pipeline stages, each a four-way tensor-parallel group. Separately, whole copies of the model ("replicas", i.e. data parallelism) are added to serve more traffic, and a router spreads requests across them.

### Multi-node inference

When even one 8-GPU server can't hold the model, it spans several nodes, and the slower inter-node network (InfiniBand or Ethernet) becomes the constraint. That is why the chattiest form of parallelism (TP) stays on NVLink and the less chatty ones (PP, EP's all-to-all) cross nodes. Rack-scale systems with NVLink across many GPUs blur this line.

> **Gap in the book.** *Inference Engineering* (Kiely, 2026) covers tensor and expert parallelism and multi-node inference but says little about pipeline parallelism, which is standard for spanning servers.

## Code

[`s2a.parallel`](../src/s2a/parallel.py) simulates the splits in NumPy: a Megatron-style tensor-parallel SwiGLU MLP (tested to match the unsplit MLP for 1, 2, 4 and 8 "GPUs" with one all-reduce), pipeline stage assignment and bubble fraction, and expert placement with all-to-all token counts.

```python
from s2a.parallel import split_mlp, tensor_parallel_mlp, pipeline_bubble_fraction

shards = split_mlp(w_gate, w_up, w_down, n=4)
out, all_reduces = tensor_parallel_mlp(x, shards)   # == swiglu(x, ...), 1 all-reduce
pipeline_bubble_fraction(n_stages=4, n_microbatches=32)   # ~0.09
```

Lab notebook: planned.

## Numbers that matter

| Quantity | Value |
|---|---|
| Weights of a 1T-parameter model in 8-bit | ~1 TB, before any KV cache |
| All-reduces per token with TP, 80-layer model | 160 |
| Pipeline idle fraction, 4 stages, 1 request in flight | 75% |
| Pipeline idle fraction, 4 stages, 32 in flight | ~9% |

## Current consensus (as of 2026-12)

- TP within a node over NVLink for latency; PP or EP across nodes; replicas for traffic.
- Large MoE models are served with wide expert parallelism, often combined with [disaggregated](../06-inference/inference.md) prefill and decode.
- Serving engines (vLLM, SGLang, TensorRT-LLM) expose TP, PP and EP as configuration options.

## What changed

- 2026-12: First version, written from study sessions on *Inference Engineering* (Kiely, 2026), with pipeline parallelism added.

## Open questions

- How do rack-scale NVLink domains change the TP-versus-PP trade-off for inference?

## Resources

- Shoeybi et al., [*Megatron-LM*](https://arxiv.org/abs/1909.08053) (2019) (P)
- Narayanan et al., [*Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM*](https://arxiv.org/abs/2104.04473) (2021) (P)
- Huang et al., [*GPipe*](https://arxiv.org/abs/1811.06965) (2018) (P)
- Lepikhin et al., [*GShard*](https://arxiv.org/abs/2006.16668) (2020; expert parallelism) (P)
- Hugging Face, [*The Ultra-Scale Playbook*](https://huggingface.co/spaces/nanotron/ultrascale-playbook) (P)
- Philip Kiely, *Inference Engineering* (Baseten Books, 2026), section 5.4 (B, P)

## Check yourself

Try each one before opening the answer.

**1. In four-way tensor parallelism, what does each GPU hold, and what gets communicated?**

<details>
<summary>Answer</summary>

Each GPU holds a slice of every layer's attention and MLP weights (a quarter of each), plus its share of the KV cache. No GPU has a full copy of any layer. The weights stay put; after attention and again after the MLP, the GPUs all-reduce their partial results over NVLink. That's two all-reduces per layer, per forward pass.

</details>

**2. Why does tensor parallelism need much faster links than pipeline parallelism?**

<details>
<summary>Answer</summary>

TP combines partial results twice per layer for every token, so with 80 layers that's 160 synchronisations per forward pass; slow links would eat the time saved by splitting. PP only hands activations from one stage to the next, once per stage boundary.

</details>

**3. You have four GPUs per server across five servers, with slow links between servers. How would you split a huge model?**

<details>
<summary>Answer</summary>

Tensor parallelism inside each server over NVLink, and pipeline parallelism across servers: five pipeline stages, each a four-way TP group. Keep many requests in flight so the pipeline bubble stays small. For an MoE model, expert parallelism across servers is another option.

</details>
