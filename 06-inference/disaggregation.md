---
id: inference.disaggregated-serving
title: Disaggregated Serving
layer: 06-inference
pathways: [practitioner]
level: advanced
prereqs: [inference.fundamentals, inference.kv-cache, distributed.parallelism]
status: evolving
last_reviewed: 2026-12-07
review_every_days: 120
---

# Disaggregated Serving

## TL;DR

Disaggregation runs prefill and decode on separate groups of GPUs. Prefill is compute-bound and decode is memory-bound, and on shared GPUs a big prompt's prefill stalls everyone else's decode. Separating them removes that interference and lets each side be tuned on its own, at the cost of copying the KV cache from prefill to decode GPUs. It pays off at high traffic, with big models and long prompts.

## Intuition

Picture a kitchen where the same chefs do big prep (chopping everything for a new table's order) and plating (one dish at a time for tables already eating). Whenever a huge order arrives, they drop everything to chop, and every table already eating waits for its next dish.

Prefill is the big prep: reading a whole new prompt. Decode is the plating: one token at a time for users already being answered. On shared GPUs, a long new prompt makes everyone else's reply stutter. Disaggregation hires two teams: one group of GPUs only does prefill, the other only decode. When prefill finishes, it hands its notes (the KV cache) to the decode team, so new arrivals never interrupt anyone's answer.

## How it works

### The three steps

1. **Prefill.** A scheduler sends the request to a prefill engine, which processes the prompt, builds the [KV cache](kv-cache.md) and produces the first token.
2. **Transfer.** The KV cache is copied to a decode engine over NVLink or the network, ideally GPU to GPU without going through the CPU. NVIDIA's NIXL library is built for this ([NVIDIA](https://developer.nvidia.com/blog/introducing-nvidia-dynamo-a-low-latency-distributed-inference-framework-for-scaling-reasoning-ai-models)).
3. **Decode.** The decode engine takes the cache and first token and generates the rest, batched with many other users.

What crosses the link is the KV cache plus the first token. Without the cache, the decode engine would have to redo the whole prefill.

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart LR
  R["New request"]:::neutral --> RT{"Router<br/>long uncached prompt?"}:::net
  RT -- "yes" --> P["<b>Prefill pool</b><br/>compute-bound<br/>builds KV cache + first token"]:::compute
  RT -- "no: short or mostly cached" --> D
  P == "KV cache + first token<br/>GPU-to-GPU via NIXL" ==> D["<b>Decode pool</b><br/>memory-bound<br/>large batches"]:::memory
  D --> O["Streamed reply"]:::neutral
  PL["Planner<br/>adjusts the mix, e.g. 5P3D → 4P4D"]:::cache -.-> P
  PL -.-> D
  classDef compute fill:#dbe7ff,stroke:#2f6feb,stroke-width:1px,rx:12,ry:12,color:#0b1f44
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef net fill:#ece2ff,stroke:#8250df,stroke-width:1px,rx:12,ry:12,color:#2a124f
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
  classDef idle fill:#f6f8fa,stroke:#c1c8cf,stroke-width:1px,rx:12,ry:12,color:#8c959f,stroke-dasharray:4 3
```

*Disaggregated serving with conditional routing. New prompts never interrupt the decode pool; the price is moving the KV cache.*

### Tuning each side separately

Because the phases no longer share hardware, each can use its own settings: for example a lower tensor-parallel degree for compute-bound prefill than for memory-bound decode (*Inference Engineering*, section 5.5). The two pools don't have to be the same size. A layout with five prefill engines and three decode engines is written **5P3D**, and the mix can be changed at runtime as prompts get longer or shorter.

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart TB
  FE["Frontend · OpenAI-compatible API"]:::neutral --> RT{"KV-aware router"}:::net
  subgraph PF["Prefill workers · e.g. 5"]
    direction LR
    P1["engine"]:::compute
    P2["engine"]:::compute
    P3["…"]:::compute
  end
  subgraph DC["Decode workers · e.g. 3"]
    direction LR
    D1["engine"]:::memory
    D2["engine"]:::memory
    D3["…"]:::memory
  end
  RT --> PF
  RT --> DC
  PF == "KV transfer fabric<br/>NIXL over NVLink / RDMA" ==> DC
  KVM[("KV tiers<br/>CPU memory · SSD")]:::cache <-.-> DC
  KVM <-.-> PF
  MET["Metrics: queue depth, TTFT, ITL"]:::neutral --> PL["Planner<br/>resizes pools"]:::cache
  PL -.-> PF
  PL -.-> DC
  classDef compute fill:#dbe7ff,stroke:#2f6feb,stroke-width:1px,rx:12,ry:12,color:#0b1f44
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef net fill:#ece2ff,stroke:#8250df,stroke-width:1px,rx:12,ry:12,color:#2a124f
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
  classDef idle fill:#f6f8fa,stroke:#c1c8cf,stroke-width:1px,rx:12,ry:12,color:#8c959f,stroke-dasharray:4 3
  style PF fill:#f6f8fa,stroke:#d1d9e0,color:#59636e,rx:16,ry:16
  style DC fill:#f6f8fa,stroke:#d1d9e0,color:#59636e,rx:16,ry:16
```

*The architecture of a disaggregated cluster, as in NVIDIA Dynamo: separate prefill and decode pools, a transfer fabric between them, shared KV storage tiers, and a planner that resizes the pools from live metrics.*

### Conditional disaggregation

Shipping the cache isn't free. If a prompt is short, or mostly already cached on the decode engine, the decode engine just does the prefill itself. Only long uncached prompts go to a prefill engine. The book calls this better for real-world traffic.

### New bottlenecks

- **Prefill queue.** If prefill engines are saturated, requests queue and time to first token grows. Set a sensible threshold for local prefill and shift engines toward prefill when needed.
- **Decode memory.** Decode engines hold every active sequence's cache; under high load they can run out. Quantize the cache and offload cold blocks.
- **Transfer bandwidth.** Long prompts mean big caches; a slow link can eat the gain. FP8 caches halve the bytes.

### When it's worth it

The book's rule of thumb: use disaggregation only when all of these hold:

1. High traffic, on the order of 100 million to 1 billion tokens a day depending on model size.
2. A large model, at least about 100 billion parameters.
3. Prefill-heavy traffic with long inputs.

Otherwise you are usually better off adding ordinary replicas. Its textbook case is a coding assistant: many developers sending large, varied chunks of code to a very large model.

### The lighter alternative: chunked prefill

Within a single engine, **chunked prefill** splits a long prompt into chunks (say 2,000 tokens) and runs one chunk per step alongside other users' decode tokens ([SARATHI-Serve](https://arxiv.org/abs/2403.02310)). Nobody else stutters; the long prompt's own first token arrives a little later. It is on by default in modern engines and is often enough below the scale where disaggregation pays.

## Code

[`s2a.disagg`](../src/s2a/disagg.py): KV-cache transfer time over a link (reusing [`s2a.kv_cache`](../src/s2a/kv_cache.py)), a rough prefill-time estimate, the conditional routing rule and xPyD naming.

```python
from s2a.disagg import kv_transfer_seconds, prefill_seconds, route
from s2a.kv_cache import LLAMA3_8B

kv_transfer_seconds(8192, LLAMA3_8B, 900e9)   # ~1.2 ms over NVLink-class links
kv_transfer_seconds(8192, LLAMA3_8B, 50e9)    # ~21 ms over a 400 Gb/s NIC
prefill_seconds(8192, 8e9, 989e12)            # ~0.27 s at 50% utilization
route(20_000, cached_tokens=19_500)           # 'local'
```

## Numbers that matter

For a Llama-3-8B-shaped model in BF16, an 8k-token prompt makes 1 GiB of cache. Copying it takes about 1 ms at NVLink-class speeds and about 20 ms over a 400 Gb/s network card, against roughly a quarter of a second of prefill on an H100 at 50% utilization. Transfer is small next to prefill for long prompts, but not negligible on slow links or for short ones.

## Current consensus (as of 2026-12)

- Large providers serving big models disaggregate prefill and decode, usually conditionally, with KV-aware routing (see [Mooncake](https://arxiv.org/abs/2407.00079), [DistServe](https://arxiv.org/abs/2401.09670), [Splitwise](https://arxiv.org/abs/2311.18677)).
- Orchestrators such as NVIDIA Dynamo provide prefill queues, conditional routing and runtime-adjustable xPyD ratios on top of vLLM, SGLang or TensorRT-LLM ([ai-dynamo/dynamo](https://github.com/ai-dynamo/dynamo)).
- Smaller deployments rely on chunked prefill inside one engine instead.

## What changed

- 2026-12: First version, written from study sessions on *Inference Engineering* (Kiely, 2026), with chunked prefill added as the lighter alternative.
- 2026-12: Added diagrams.
- 2026-12: Added an architecture diagram and restyled the diagrams.

## Open questions

- How should the prefill/decode ratio be planned automatically against latency targets as traffic shifts?

## Resources

- Philip Kiely, *Inference Engineering* (Baseten Books, 2026), section 5.5 (B, P)
- Zhong et al., [*DistServe: Disaggregating Prefill and Decoding for Goodput-optimized LLM Serving*](https://arxiv.org/abs/2401.09670) (2024) (P)
- Patel et al., [*Splitwise: Efficient Generative LLM Inference Using Phase Splitting*](https://arxiv.org/abs/2311.18677) (2023) (P)
- Qin et al., [*Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving*](https://arxiv.org/abs/2407.00079) (2024) (P)
- Agrawal et al., [*Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve*](https://arxiv.org/abs/2403.02310) (2024) (P)
- NVIDIA, [*Introducing NVIDIA Dynamo*](https://developer.nvidia.com/blog/introducing-nvidia-dynamo-a-low-latency-distributed-inference-framework-for-scaling-reasoning-ai-models) (2025) (B, P)

## Check yourself

Try each one before opening the answer.

**1. When prefill and decode share GPUs, what goes wrong for users already getting a reply?**

<details>
<summary>Answer</summary>

A long new prompt's prefill hogs the GPU's compute, so the decode steps of everyone already being answered are delayed and their replies stutter. Disaggregation (or, more lightly, chunked prefill) stops new arrivals interrupting ongoing replies.

</details>

**2. After prefill, what must be sent to the decode GPU, and why?**

<details>
<summary>Answer</summary>

The KV cache for the prompt, plus the first token. The cache is the model's saved work on every prompt token; without it the decode engine would have to redo the whole prefill, which defeats the purpose.

</details>

**3. Give a situation where disaggregation isn't worth it.**

<details>
<summary>Answer</summary>

When the prompt is short or mostly already cached, so there is little prefill to offload (conditional disaggregation keeps those on the decode engine). Also at low traffic or with smaller models, where the extra GPUs and engineering cost more than they save; adding replicas or using chunked prefill is simpler.

</details>
