---
id: inference.serving-engines
title: Serving Engines, Orchestration and Benchmarking
layer: 06-inference
pathways: [builder, practitioner]
level: intermediate
prereqs: [inference.kv-cache]
status: evolving
last_reviewed: 2026-12-07
review_every_days: 90
---

# Serving Engines, Orchestration and Benchmarking

## TL;DR

An inference engine is the server that takes requests and runs a model efficiently, handling batching, KV-cache memory, quantization, speculation and parallelism for you. **vLLM** is the popular all-rounder (PagedAttention), **SGLang** excels at cache reuse (RadixAttention), and **TensorRT-LLM** squeezes the most from NVIDIA GPUs with more setup. **NVIDIA Dynamo** coordinates many engines across a cluster. Measure all of it under realistic load, and watch p99 latency, not the average.

## Intuition

vLLM and its peers are programs you install on a GPU server. You give one a model; it loads the weights; people send prompts and get replies, like a small ChatGPT backend. Its job is to serve as many users as possible, as fast as possible, on the hardware you have.

## How it works

### vLLM and PagedAttention

Before vLLM, engines reserved one contiguous chunk of memory per request for its KV cache, sized for the longest reply it might write. Most replies are shorter, so much of that memory sat empty and fewer users fit. **[PagedAttention](https://arxiv.org/abs/2309.06180)** stores the cache in small fixed-size blocks, like pages of virtual memory or a car park with small spaces instead of a reserved row per car, and hands a sequence a new block only when it needs one. Waste drops to the unused tail of each sequence's last block, so many more users fit, and identical blocks can be shared for prefix caching. vLLM adds continuous batching and supports most open models, which is why it is many teams' default.

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart LR
  subgraph L["Request A's KV cache (logical order)"]
    direction LR
    l0["block 0<br/>tokens 0–15"]:::cache --> l1["block 1<br/>tokens 16–31"]:::cache --> l2["block 2<br/>tokens 32–37<br/>(partly full)"]:::cache
  end
  subgraph P["GPU memory (physical blocks)"]
    direction TB
    p7["#7"]:::cache
    p2["#2"]:::cache
    p9["#9"]:::cache
    pf["free blocks"]:::idle
  end
  l0 -. "block table" .-> p7
  l1 -.-> p2
  l2 -.-> p9
  classDef compute fill:#dbe7ff,stroke:#2f6feb,stroke-width:1px,rx:12,ry:12,color:#0b1f44
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef net fill:#ece2ff,stroke:#8250df,stroke-width:1px,rx:12,ry:12,color:#2a124f
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
  classDef idle fill:#f6f8fa,stroke:#c1c8cf,stroke-width:1px,rx:12,ry:12,color:#59636e,stroke-dasharray:4 3
  style L fill:#f6f8fa,stroke:#d1d9e0,color:#59636e,rx:16,ry:16
  style P fill:#f6f8fa,stroke:#d1d9e0,color:#59636e,rx:16,ry:16
```

*PagedAttention: a block table maps each sequence's logical blocks to any free physical blocks, so memory is handed out 16 tokens at a time and waste is at most part of one block.*

> **Try it:** [PagedAttention: reserved vs paged](https://ankitrgupta1.github.io/silicon-to-agents/widgets/paged-attention.html) — press play and watch reserve-up-front memory fill with empty space while paged memory packs in several times as many requests.

### SGLang and RadixAttention

[SGLang](https://arxiv.org/abs/2312.07104) is similar in scope; its speciality is cache reuse. **RadixAttention** keeps cached prefixes in a tree, so any requests sharing an opening (a system prompt, earlier turns) automatically reuse the shared part. That makes it especially strong for agents and multi-turn chat, and it is widely used for large MoE models.

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart TB
  API["API server<br/>OpenAI-compatible<br/>tokenize · validate"]:::neutral --> Q["Request queue"]:::neutral
  Q --> SCH["<b>Scheduler</b> · every step<br/>continuous batching<br/>chunked prefill · preemption"]:::net
  SCH <--> KVM["<b>KV cache manager</b><br/>block tables · prefix cache<br/>free list · CPU swap"]:::cache
  SCH --> EX["<b>Model executor</b><br/>one forward pass for the batch<br/>CUDA graphs · attention kernels"]:::compute
  EX --> W0["GPU worker 0"]:::compute
  EX --> W1["GPU worker 1…n<br/>(tensor parallel)"]:::compute
  EX --> SMP["Sampler<br/>+ structured-output mask"]:::compute
  SMP --> DET["Detokenize · stream<br/>back to clients"]:::neutral
  SMP -. "new tokens join<br/>next step's batch" .-> SCH
  classDef compute fill:#dbe7ff,stroke:#2f6feb,stroke-width:1px,rx:12,ry:12,color:#0b1f44
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef net fill:#ece2ff,stroke:#8250df,stroke-width:1px,rx:12,ry:12,color:#2a124f
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
  classDef idle fill:#f6f8fa,stroke:#c1c8cf,stroke-width:1px,rx:12,ry:12,color:#59636e,stroke-dasharray:4 3
```

*Inside an inference engine such as vLLM or SGLang. Every step the scheduler picks which sequences run, the KV cache manager finds them memory, and the executor runs one batched forward pass.*

### TensorRT-LLM

NVIDIA's engine builds on the [TensorRT compiler](../01-systems/kernels-and-compilers.md). The traditional workflow compiles an "engine" for one GPU type, maximum batch size, context length and precision; change any of those and you rebuild. That ahead-of-time optimisation is where its extra speed comes from. It also has more knobs to tune, and brand-new models can arrive later than in vLLM. NVIDIA has added a [PyTorch backend](https://nvidia.github.io/TensorRT-LLM/_sources/torch.md.txt) (from version 0.17) that runs models without the separate build step, narrowing the gap.

vLLM starts quickly because it mostly skips ahead-of-time building: it runs the model through PyTorch with fast kernels such as FlashAttention, with a short warm-up (`torch.compile` and CUDA-graph capture) at startup.

### Choosing an engine

- **Default:** vLLM or SGLang: easy to start, broad model and hardware support (including AMD).
- **Agents and multi-turn:** SGLang's cache reuse often wins.
- **Cost at very large scale:** 10–20% more throughput from TensorRT-LLM on NVIDIA hardware can save a lot of GPUs, which pays for the extra engineering. NVIDIA's engine also tends to get optimisations for new GPUs first.
- **Frontier labs** run in-house engines tuned to their own models and hardware.

The engines borrow each other's ideas constantly, so differences keep shrinking.

### Engine features worth knowing

- **Chunked prefill:** split a long prompt into chunks run alongside other users' decode steps so nobody stutters ([Sarathi-Serve](https://arxiv.org/abs/2403.02310)); on by default in vLLM and SGLang.
- **Structured output:** the developer passes a schema through the API (for example OpenAI's structured outputs, or a JSON schema to vLLM or SGLang), and the engine masks any token that would break it, so the reply always parses. This is constrained decoding; see [Prompting](../07-applications/prompting.md).
- **CUDA graphs:** record the decode step's kernels once and replay them, removing launch overhead.

### Prefix caching and security

Sharing a prefix cache across users doesn't let anyone read another user's text: a block is reused only when your prompt is token-for-token identical, and then the notes are exactly what your own prompt would have produced. The risk is **timing**: a cache hit returns the first token faster, so an attacker can guess someone else's prompt, send the guess and time the reply. Researchers detected global cache sharing across users at seven API providers this way ([Gu et al., 2025](https://arxiv.org/abs/2502.07776)), and vLLM has had advisories for timing side channels in its prefix cache ([GHSA-4qjh-9fv9-r85r](https://osv.dev/GHSA-4qjh-9fv9-r85r)). Multi-tenant services therefore share only content common to everyone (a public system prompt) or isolate caches per customer. vLLM's `cache_salt` request field mixes a per-tenant value into the cache keys so one tenant's requests never match another's; the name comes from password salts. Isolation has to hold on every path: a 2026 advisory found a vLLM tool-continuation path that dropped the salt ([CVE-2026-105752](https://advisories.gitlab.com/pypi/vllm/CVE-2026-105752/)).

### NVIDIA Dynamo: orchestration across a cluster

An engine makes one model fast on a few GPUs. **[Dynamo](https://github.com/ai-dynamo/dynamo)** works a level up, coordinating many engines (vLLM, SGLang or TensorRT-LLM) across many servers as one service. NVIDIA describes four core pieces ([NVIDIA](https://developer.nvidia.com/blog/introducing-nvidia-dynamo-a-low-latency-distributed-inference-framework-for-scaling-reasoning-ai-models)):

1. **Disaggregated serving:** separate prefill and decode engines, with the KV cache moved between them by the NIXL transfer library ([Disaggregated serving](disaggregation.md)).
2. **KV-aware routing:** send each request to the engine already holding its cache.
3. **KV cache management:** offload cold cache to CPU memory, SSD or remote storage and bring it back on a hit.
4. **Planner:** watch traffic and change how many engines do prefill versus decode (say 5P3D to 4P4D).

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart TB
  C["Clients · OpenAI-compatible API"]:::neutral --> DY["<b>Orchestration: NVIDIA Dynamo</b><br/>KV-aware routing · disaggregation · KV tiers · planner"]:::net
  DY --> V["Engine: vLLM"]:::compute
  DY --> SG["Engine: SGLang"]:::compute
  DY --> TR["Engine: TensorRT-LLM"]:::compute
  V --> FW["Framework and compilers<br/>PyTorch · torch.compile · TensorRT"]:::neutral
  SG --> FW
  TR --> FW
  FW --> K["Kernels<br/>cuBLAS · FlashAttention · Triton"]:::neutral
  K --> G["GPUs"]:::memory
  classDef compute fill:#dbe7ff,stroke:#2f6feb,stroke-width:1px,rx:12,ry:12,color:#0b1f44
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef net fill:#ece2ff,stroke:#8250df,stroke-width:1px,rx:12,ry:12,color:#2a124f
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
  classDef idle fill:#f6f8fa,stroke:#c1c8cf,stroke-width:1px,rx:12,ry:12,color:#59636e,stroke-dasharray:4 3
```

*The serving stack: engines make one model fast on a few GPUs; an orchestrator coordinates many engines across a cluster.*

### Benchmarking and load testing

One test request tells you very little; what matters is behaviour under load. A load test sends many requests at set concurrency levels (say 10, 50, 100) and records how the numbers move: total throughput rises while each user's tokens per second falls, the batching trade-off.

| Metric | What it tells you |
|---|---|
| TTFT | Prefill and queueing |
| Per-user TPS / inter-token latency | Decode speed under the current batch |
| Throughput | Total tokens per second across users |
| p50 / p99 | Typical request versus the slowest 1 in 100 |

Tips:

1. **Use realistic traffic:** match your real prompt and output lengths; short prompts hide prefill problems.
2. **Mind the cache:** identical test prompts all hit the cache and look unrealistically fast; vary them like real users do.
3. **Report the tail:** an average can look fine while the p99 is terrible, and at scale 1% is a lot of people.

Tools include each engine's benchmark scripts (for example vLLM's), NVIDIA GenAI-Perf, and profilers such as Nsight to see which kernels take the time.

## Code

[`s2a.serving`](../src/s2a/serving.py): KV memory used by up-front reservation versus paged blocks, chunked-prefill step counts, and latency percentiles.

```python
from s2a.serving import reserved_tokens, paged_tokens, waste_fraction, latency_percentiles

lens = [300, 1200, 50, 4000, 700]
waste_fraction(reserved_tokens(lens, max_len=8192), lens)   # ~0.85 wasted
waste_fraction(paged_tokens(lens, block_size=16), lens)     # <0.01 wasted
```

Interactive widget: [PagedAttention: reserved vs paged](https://ankitrgupta1.github.io/silicon-to-agents/widgets/paged-attention.html). Lab notebook: planned.

## Numbers that matter

In the example above, reserving 8,192 slots per sequence uses about 6× more KV memory than paging in 16-token blocks, so roughly 6× fewer sequences fit.

## Current consensus (as of 2026-12)

- vLLM and SGLang are the default open engines; TensorRT-LLM is chosen for maximum NVIDIA performance at scale.
- Paged KV memory, continuous batching, prefix caching, chunked prefill, CUDA graphs and structured output are standard engine features.
- Multi-tenant deployments isolate prefix caches per tenant.
- Cluster-level orchestration (Dynamo, or engine-native equivalents) handles disaggregation, KV-aware routing and cache tiering.

## What changed

- 2026-12: First version, written from study sessions on *Inference Engineering* (Kiely, 2026), sections 4.3–4.5, with chunked prefill, structured output and cache-sharing security added.
- 2026-12: Added diagrams and an interactive widget.
- 2026-12: Added an architecture diagram and restyled the diagrams.

## Open questions

- How much do per-tenant cache salts cost in hit rate for multi-tenant agent platforms?

## Resources

- Philip Kiely, *Inference Engineering* (Baseten Books, 2026), sections 4.3–4.5 (B, P)
- Kwon et al., [*Efficient Memory Management for Large Language Model Serving with PagedAttention*](https://arxiv.org/abs/2309.06180) (2023) (B, P)
- Zheng et al., [*SGLang: Efficient Execution of Structured Language Model Programs*](https://arxiv.org/abs/2312.07104) (2023) (P)
- NVIDIA, [*TensorRT-LLM PyTorch backend*](https://nvidia.github.io/TensorRT-LLM/_sources/torch.md.txt) (P)
- NVIDIA, [*Introducing NVIDIA Dynamo*](https://developer.nvidia.com/blog/introducing-nvidia-dynamo-a-low-latency-distributed-inference-framework-for-scaling-reasoning-ai-models) (2025) (B, P)
- Gu et al., [*Auditing Prompt Caching in Language Model APIs*](https://arxiv.org/abs/2502.07776) (ICML 2025) (B, P)

## Check yourself

Try each one before opening the answer.

**1. What problem does PagedAttention solve?**

<details>
<summary>Answer</summary>

Wasted KV-cache memory. Older engines reserved a contiguous chunk per request sized for the longest possible reply, and most of it sat empty. PagedAttention allocates small fixed-size blocks only as each sequence grows, so waste is at most part of one block per sequence and many more users fit per GPU.

</details>

**2. Is a shared prefix cache a security risk? How do multi-tenant services handle it?**

<details>
<summary>Answer</summary>

It doesn't expose other users' text directly, because reuse needs an exact token match. But cache hits are faster, so an attacker can test guesses by timing the first token. Services share only content common to all users or isolate caches per tenant, for example with vLLM's `cache_salt`, and must keep that isolation on every request path.

</details>

**3. Why does a single test request tell you little, and why look at p99?**

<details>
<summary>Answer</summary>

Real traffic arrives concurrently, and batching changes everything: throughput rises while each user's speed falls, which only shows up under load. The p99 is the slowest 1 in 100 requests, the experience of your unhappiest users; an average can look good while that tail is bad.

</details>
