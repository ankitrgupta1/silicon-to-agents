---
id: inference.kv-cache
title: KV Cache
layer: 06-inference
pathways: [builder, practitioner]
level: intermediate
prereqs: [foundations.attention, hardware.memory-hbm]
status: evolving
last_reviewed: 2026-12-16
review_every_days: 120
---

# KV Cache

## TL;DR

While generating, a model stores the keys and values of every earlier token so it doesn't recompute them. That store, the KV cache, grows with every token and every user. It often decides how many users fit on a GPU, how long a context can be, and how much a long agent conversation costs.

## Intuition

Generating text is a loop: predict one token, append it, predict the next. Each new token needs to attend to all earlier tokens (see [Attention](../03-foundations/attention.md)), which means it needs their keys and values.

Recomputing them every step would redo all past work for every new token. Instead the model computes each token's keys and values once and keeps them. It's like taking notes during a meeting instead of replaying the recording every time someone asks a question. The catch is that the notebook keeps growing, and it lives in scarce, fast GPU memory.

This splits inference into two phases:

- **Prefill:** process the whole prompt at once, filling the cache. Lots of math in parallel, so it is usually **compute-bound**.
- **Decode:** generate one token at a time, reading the entire cache at each step. Little math per byte read, so it is usually **memory-bandwidth-bound**.

## How it works

For each layer, each new token produces a key and a value vector per KV head. Per token, across the whole model:

$$
\text{bytes per token} = 2 \times L \times H_{kv} \times d_{\text{head}} \times b
$$

where $L$ is the number of layers, $H_{kv}$ the number of KV heads, $d_{\text{head}}$ the head dimension, $b$ bytes per number, and the 2 covers K and V. Total cache = bytes per token × tokens in context × concurrent sequences.

Each decode step has to read **all the model weights** plus **every sequence's whole KV cache** from GPU memory. Weights are shared across a batch, but each user's cache is their own. So as batches and contexts grow, cache reads can dominate.

## Code

- **[Interactive calculator](https://ankitrgupta1.github.io/silicon-to-agents/widgets/kv-cache.html):** sliders for model shape, precision, context length, users and GPU memory. Runs in your browser.
- [`s2a.kv_cache`](../src/s2a/kv_cache.py): sizing functions, tested in CI.
- [KV-cache calculator notebook](../calculators/kv-cache.ipynb): the same math in Python, on CPU or in Colab.

## Numbers that matter

Llama-3-8B-style model (32 layers, 8 KV heads, head dimension 128, BF16), from the calculator:

| Quantity | Value |
|---|---|
| KV cache per token | 128 KiB |
| One 8k-token conversation | 1 GiB |
| One 128k-token conversation | 16 GiB, about as large as the model's weights |
| 8k-token conversations that fit on an 80 GB GPU (after ~16 GB weights, ~4 GB overhead) | about 55 in BF16, about 111 in FP8 |

**Why decode slows down as you add users.** On a GPU with about 3.35 TB/s of memory bandwidth (H100 SXM):

| Batch (8k tokens each) | Bytes read per decode step | Lower bound per step |
|---|---|---|
| 1 user | 16 GB weights + 1.1 GB cache ≈ 17 GB | ≈ 5 ms |
| 32 users | 16 GB weights + 34 GB cache ≈ 50 GB | ≈ 15 ms |

Batching still raises total throughput (32 tokens per step instead of 1), but every user's next token arrives more slowly. At this point cache reads, not weights, are most of the traffic.

**Why it matters for agents.** Agents carry long, growing contexts: tool definitions, tool results and history. Every extra token in context costs cache memory for as long as the conversation lives, and is read again at every step.

## How the cache is made smaller or cheaper

| Technique | Idea | Trade-off |
|---|---|---|
| **GQA / MQA** | Fewer KV heads, shared by query heads | Small quality cost; built into the model |
| **MLA** | Store a compressed latent instead of full K and V; DeepSeek-V2 reported cutting its KV cache by 93.3% | Built into the model; more complex kernels |
| **Hybrid architectures** | Most layers use linear attention or state-space blocks with a fixed-size state; only some layers keep a growing cache | Built into the model; long-range recall is still being studied |

How MLA, sliding windows and hybrids work, and which models use them: [Efficient attention](../04-architectures/efficient-attention.md).
| **KV quantization** | Store the cache in FP8 or lower (KIVI goes to 2 bits) | Some accuracy loss, mostly at very low bits |
| **PagedAttention** | Allocate the cache in fixed-size blocks, like OS virtual memory, instead of one big reserved chunk per request | Mostly a win; needs paging-aware kernels |
| **Prefix caching** | Reuse the cache for shared prompt prefixes (system prompts, tool definitions, documents) across requests | Only helps when prefixes repeat exactly |
| **Eviction / windows** | Keep only recent tokens plus a few "attention sink" tokens (StreamingLLM), or drop low-importance tokens (H2O) | Loses information; risky for retrieval-heavy tasks |
| **Offloading** | Move cold cache blocks to CPU memory or SSD and bring them back when needed (e.g. LMCache) | Transfer latency |
| **Disaggregated serving** | Run prefill and decode on different GPUs and ship the cache between them | Network cost; see [Inference](inference.md) |

**Connection you see as a user:** API "prompt caching" discounts are prefix caching made visible. The provider keeps your repeated prefix's KV cache around, so it doesn't recompute it.

## Prefix caching in practice

**It matches tokens exactly, from the start.** Each token's keys and values depend on every token before it, so a cache can be reused only up to the first token that differs. "Hi, help me plan a trip" and "Hello, help me plan a trip" share nothing of the message itself (though a shared system prompt in front of both is still reused). Engines store the cache in fixed-size blocks (often 16 tokens), identify each block by a hash of all tokens up to it, and reuse whole matching blocks.

**Typical wins:**

- A chatbot whose every conversation starts with the same long instructions: the first request computes them, later ones reuse them and prefill only their own question.
- Several questions about one long document: the document is processed once.
- Turn ten of a chat, or step ten of an agent: turns one to nine are the prefix, so only the newest message and tool results need prefill. Agents are extremely prefill-heavy (Manus reports an input-to-output ratio around 100:1), which is why its team called the KV-cache hit rate [the most important metric for a production agent](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus).

**"A cache miss is a bug."** Most misses come from your own prompt design:

- A timestamp or request ID at the top of the prompt changes every time and invalidates everything after it. Move it to the end, or make it coarser (the date).
- Reordering tools or files between turns, or serializing JSON with unstable key order.
- Editing earlier history instead of appending.
- Adding or removing tool definitions mid-conversation (they sit near the front).

Put stable content (instructions, tool definitions, documents) first and changing content last. Some misses are unavoidable: the very first request, or a cache that expired (provider caches typically last minutes unless you pay for longer).

**What it costs.** Providers price cache hits well below fresh input. Anthropic, for example, charges cache reads at 0.1× the base input price on most models (lower on some newer ones) and cache writes at 1.25× for a 5-minute lifetime ([pricing, checked 2026-12](https://platform.claude.com/docs/en/about-claude/pricing)). Caching cuts the cost of *reading* context, not of generating output.

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart LR
  SP["System prompt + tool definitions<br/><b>cached once, shared</b>"]:::cache --> DOC["100-page contract<br/>cached"]:::cache
  SP --> CH["Chat A: turns 1–9<br/>cached"]:::cache
  SP --> TS["⚠ timestamp inserted here<br/>everything after misses"]:::memory
  DOC --> Q1["Q: termination clause?<br/>only this is prefilled"]:::compute
  DOC --> Q2["Q: who pays damages?<br/>only this is prefilled"]:::compute
  CH --> T10["Turn 10<br/>only this is prefilled"]:::compute
  classDef compute fill:#dbe7ff,stroke:#2f6feb,stroke-width:1px,rx:12,ry:12,color:#0b1f44
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef net fill:#ece2ff,stroke:#8250df,stroke-width:1px,rx:12,ry:12,color:#2a124f
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
  classDef idle fill:#f6f8fa,stroke:#c1c8cf,stroke-width:1px,rx:12,ry:12,color:#8c959f,stroke-dasharray:4 3
```

*Prefix caching as a tree: requests reuse every cached block up to the first token that differs. Stable content first, changing content last.*

### Where the cache lives

GPU memory is small, so engines move colder cache blocks to CPU memory or local SSD and pull them back on a hit; fetching is still much faster than recomputing a long prefill. When GPU memory is full, a server has three options: **queue** new requests, **offload** (swap) some running requests' caches to CPU memory, or **drop and recompute** their prefill when they resume ([vLLM](https://arxiv.org/abs/2309.06180) implements swapping and recomputation as preemption).

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart LR
  HOT["GPU HBM<br/>active and hot prefix blocks<br/>fastest · tens of GB"]:::cache
  WARM["CPU memory<br/>recently used prefixes<br/>hundreds of GB"]:::memory
  COLD["Local SSD / remote store<br/>long-lived shared prefixes<br/>TBs"]:::neutral
  HOT -- "evict cold blocks" --> WARM
  WARM -- "evict" --> COLD
  COLD -. "prefetch on a hit" .-> WARM
  WARM -. "copy back on a hit<br/>still faster than recompute" .-> HOT
  classDef compute fill:#dbe7ff,stroke:#2f6feb,stroke-width:1px,rx:12,ry:12,color:#0b1f44
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef net fill:#ece2ff,stroke:#8250df,stroke-width:1px,rx:12,ry:12,color:#2a124f
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
  classDef idle fill:#f6f8fa,stroke:#c1c8cf,stroke-width:1px,rx:12,ry:12,color:#8c959f,stroke-dasharray:4 3
```

*KV-cache storage tiers: blocks move down as they cool and back up on a hit. Fetching a long prefix is usually much faster than prefilling it again.*

### Cache-aware routing

A service runs many copies of a model, each with its own cache. If the next turn lands on a different server, that server doesn't hold the prefix and must prefill it all again; plain round-robin load balancing makes this the norm. **Cache-aware routing** sends each request to the server holding the longest matching prefix. It is like sticky sessions, but keyed on content rather than user, so two users sharing a system prompt can both land on the server that has it. It must also watch load: if that server is swamped, recomputing elsewhere can be faster than queueing. It pays off when there are several replicas, requests share long beginnings, and prefill is a big share of cost or latency.

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart LR
  REQ["Next turn of a chat<br/>or agent step"]:::neutral --> RT{"Cache-aware router<br/>longest matching prefix?<br/>is that replica overloaded?"}:::net
  RT -- "has the prefix: cache hit" --> A["Replica A<br/>holds this prefix"]:::cache
  RT -. "A swamped: recompute once" .-> C["Replica C<br/>prefills, then caches"]:::compute
  B["Replica B<br/>holds other prefixes"]:::idle
  RR["Round-robin balancer"]:::memory -. "lands anywhere: miss" .-> B
  classDef compute fill:#dbe7ff,stroke:#2f6feb,stroke-width:1px,rx:12,ry:12,color:#0b1f44
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef net fill:#ece2ff,stroke:#8250df,stroke-width:1px,rx:12,ry:12,color:#2a124f
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
  classDef idle fill:#f6f8fa,stroke:#c1c8cf,stroke-width:1px,rx:12,ry:12,color:#8c959f,stroke-dasharray:4 3
```

*Cache-aware routing sends each request to the replica that already holds its prefix, while still watching load. Plain round-robin turns most turns into misses.*

### Long contexts

At long context the cache, not the model, becomes the problem: one 128k-token conversation can need as much memory as the weights, and every decode step reads all of it, so decode slows as the conversation grows even with perfect cache hits. The fixes all shrink the cache or move it: smaller-cache architectures (GQA, MLA, hybrids), quantizing the cache, and offloading or splitting it across GPUs (see the table above).

## Current consensus (as of 2026-11)

- PagedAttention-style block allocation and automatic prefix caching are standard in serving engines such as vLLM and SGLang.
- New models increasingly cut the cache at the architecture level (GQA as a baseline, MLA, or hybrid linear/full attention) rather than relying only on serving tricks.
- FP8 KV caches are common in production. Lower precisions and eviction are used more cautiously.
- Large deployments move the KV cache between GPUs and memory tiers (disaggregated prefill/decode, KV-aware routing, offload). Treating the cache as a resource you manage at cluster level is one of the main serving trends.

## What changed

- 2026-11: First version of this page.
- 2026-11: Added the interactive calculator and hidden answers to *Check yourself*.
- 2026-12: Added *Prefix caching in practice*: exact-match rules, prompt layout, pricing, storage tiers and preemption, cache-aware routing and long contexts, from study sessions on *Inference Engineering* (Kiely, 2026).
- 2026-12: Added diagrams.
- 2026-12: Added an architecture diagram and restyled the diagrams.
- 2026-12: Linked the new Efficient attention page for MLA and hybrid architectures.

## Open questions

- The simple formula doesn't fit MLA or hybrid models. How should the calculator model them? (Planned: per-layer cache types.)
- For agents, when is it cheaper to keep a session's cache warm versus recomputing from a summary?

## Resources

- Kwon et al., [*Efficient Memory Management for Large Language Model Serving with PagedAttention*](https://arxiv.org/abs/2309.06180) (vLLM, 2023) (B, P)
- Zheng et al., [*SGLang: Efficient Execution of Structured Language Model Programs*](https://arxiv.org/abs/2312.07104) (RadixAttention prefix caching) (P)
- Ainslie et al., [*GQA*](https://arxiv.org/abs/2305.13245) (2023) (P)
- DeepSeek-AI, [*DeepSeek-V2*](https://arxiv.org/abs/2405.04434) (MLA, 2024) (P)
- Liu et al., [*KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache*](https://arxiv.org/abs/2402.02750) (2024) (P)
- Xiao et al., [*Efficient Streaming Language Models with Attention Sinks*](https://arxiv.org/abs/2309.17453) (StreamingLLM, 2023) (P)
- Zhang et al., [*H2O: Heavy-Hitter Oracle*](https://arxiv.org/abs/2306.14048) (2023) (P)
- Google DeepMind, [*How to Scale Your Model*, "All About Transformer Inference"](https://jax-ml.github.io/scaling-book/inference/) (P)
- Yichao "Peak" Ji, [*Context Engineering for AI Agents: Lessons from Building Manus*](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus) (2025; designing agents around cache hits) (B)
- Philip Kiely, *Inference Engineering* (Baseten Books, 2026), section 5.3 (B, P)

## Check yourself

Try each one before opening the answer.

**1. Why is prefill usually compute-bound but decode memory-bound?**

<details>
<summary>Answer</summary>

In prefill, every weight loaded from memory is used for all the prompt's tokens at once, so there's a lot of math per byte read (high arithmetic intensity). In decode, each sequence adds just one token per step, but the GPU still has to read every weight and that sequence's whole cache, so there's very little math per byte. The GPU waits on memory, not on its compute units.

</details>

**2. With the [calculator](https://ankitrgupta1.github.io/silicon-to-agents/widgets/kv-cache.html), find the context length at which one conversation's cache is as large as the model's weights.**

<details>
<summary>Answer</summary>

For the Llama-3-8B shape in BF16, weights are about 16 GB and the cache is 128 KiB (131,072 bytes) per token, so the crossover is about $16 \times 10^9 / 131{,}072 \approx 122{,}000$ tokens, a little under 128k. For a model with fewer KV heads per parameter (more aggressive GQA, or MLA) the crossover is much further out.

</details>

**3. An agent's system prompt and tool definitions total 6,000 tokens and are identical on every request. For the Llama-3-8B shape, what does prefix caching save?**

<details>
<summary>Answer</summary>

- **Memory:** 6,000 × 128 KiB ≈ 750 MiB per conversation. Without sharing, 20 concurrent conversations store 20 copies (about 15 GiB). With prefix caching they share one.
- **Compute:** prefill costs roughly 2 × parameters FLOPs per token, so skipping 6,000 tokens saves about 2 × 8×10⁹ × 6,000 ≈ 10¹⁴ FLOPs per request.
- **Latency:** time to first token drops, because only the new part of the prompt needs prefill.

</details>

**4. You run eight copies of a model behind a round-robin load balancer and the cache hit rate is terrible. Why, and what would you change?**

<details>
<summary>Answer</summary>

Each turn of a conversation lands on a different server, which doesn't hold that conversation's earlier cache, so every request is effectively a fresh prefill. Switch to cache-aware routing: send each request to the server with the longest matching prefix, while watching load so one popular prefix doesn't swamp a single server.

</details>

**5. Your agent puts the current time, to the second, at the top of every request. What happens, and how do you fix it?**

<details>
<summary>Answer</summary>

The first tokens differ on every request, and every later token's cache depends on them, so nothing after the timestamp is ever reused: every request pays for a full prefill. Remove it if the model doesn't need it; otherwise move it to the end, after the stable content, or make it coarser (just the date).

</details>
