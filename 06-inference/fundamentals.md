---
id: inference.fundamentals
title: Inference Fundamentals
layer: 06-inference
pathways: [builder, practitioner]
level: intro
prereqs: [foundations.tokenization, architectures.transformer]
status: stable
last_reviewed: 2026-12-07
review_every_days: 180
---

# Inference Fundamentals

## TL;DR

Generating text has two phases. **Prefill** reads the whole prompt in one parallel pass and is limited by compute. **Decode** writes the reply one token at a time and is limited by memory bandwidth, because every step re-reads all the weights to do very little math. Almost every serving trick (batching, caching, quantization, speculation) exists to get more useful work out of each trip through memory.

## Intuition

Picture a very fast chef (the GPU's compute units) whose ingredients sit in a storeroom down the hall (GPU memory, HBM). The chef chops far faster than the cart can bring ingredients. If each trip brings enough for a lot of chopping, the chef stays busy. If each trip brings enough for one onion, the chef mostly waits.

- **Tokens** are chunks of text, often parts of words ("un", "believ", "able"). Models read and write one token at a time. See [Tokenization](../03-foundations/tokenization.md).
- **Weights** are the billions of numbers the model learned. To produce each token, the model runs through all of them, which means fetching them from memory.
- **Prefill** is a full cart: one trip through the weights serves every prompt token at once.
- **Decode** is one onion per trip: one trip through the weights produces one token per sequence.

## How it works

### From hitting send to the first token

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart TB
  subgraph HBM["GPU memory (HBM)"]
    direction LR
    WT[("Weights<br/>all layers")]:::memory
    KVC[("KV cache<br/>K and V for every layer,<br/>every earlier token")]:::cache
  end
  IN["Token IDs"]:::neutral --> EMB["Embedding lookup"]:::compute
  EMB --> L1
  subgraph STACK["Transformer stack · e.g. 32–80 layers"]
    direction TB
    L1["Layer 1<br/>attention → MLP"]:::compute --> L2["Layer 2<br/>attention → MLP"]:::compute --> LN["… Layer N<br/>attention → MLP"]:::compute
  end
  LN --> HEAD["Output head<br/>scores for every vocabulary token"]:::compute --> SAMP["Sampler<br/>picks the next token"]:::neutral
  WT -. "streamed through<br/>every step" .-> STACK
  KVC <-. "each layer reads its own K,V<br/>and appends the new token's" .-> STACK
  classDef compute fill:#dbe7ff,stroke:#2f6feb,stroke-width:1px,rx:12,ry:12,color:#0b1f44
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef net fill:#ece2ff,stroke:#8250df,stroke-width:1px,rx:12,ry:12,color:#2a124f
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
  classDef idle fill:#f6f8fa,stroke:#c1c8cf,stroke-width:1px,rx:12,ry:12,color:#8c959f,stroke-dasharray:4 3
  style HBM fill:#f6f8fa,stroke:#d1d9e0,color:#59636e,rx:16,ry:16
  style STACK fill:#f6f8fa,stroke:#d1d9e0,color:#59636e,rx:16,ry:16
```

*The model as it runs during inference: a stack of identical layers. Every step streams all the weights through the compute units, and each layer's attention reads and extends its own slice of the KV cache.*

1. The text is split into tokens by the tokenizer.
2. **Prefill:** all prompt tokens go through every layer in one parallel pass. The weights are already loaded in GPU memory. As the tokens pass through each layer, their keys and values are saved: the [KV cache](kv-cache.md) is built layer by layer during prefill, not after it.
3. The first output token comes out at the end of prefill. That delay is the **time to first token (TTFT)**.
4. **Decode** takes over: each new token goes through every layer, attends to the cached keys and values, adds its own entry to the cache, and produces the next token.

On the next turn of a chat, the new message is prefilled too. If the earlier turns are still cached, only the new part needs processing (prefix caching; see [KV cache](kv-cache.md)).

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart LR
  A["Prompt text"]:::neutral --> B["Tokenizer<br/>text → tokens"]:::neutral
  B --> C["<b>Prefill</b><br/>all prompt tokens<br/>in one parallel pass<br/><i>compute-bound</i>"]:::compute
  C -- "builds, layer by layer" --> KV[("KV cache<br/>in GPU memory")]:::cache
  C --> D["First token<br/><i>time to first token</i>"]:::neutral
  D --> E["<b>Decode step</b><br/>one new token per sequence<br/><i>memory-bound</i>"]:::memory
  KV <-- "read all · append one" --> E
  E -- "repeat until done" --> E
  E --> F["Streamed reply<br/><i>tokens per second</i>"]:::neutral
  classDef compute fill:#dbe7ff,stroke:#2f6feb,stroke-width:1px,rx:12,ry:12,color:#0b1f44
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef net fill:#ece2ff,stroke:#8250df,stroke-width:1px,rx:12,ry:12,color:#2a124f
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
  classDef idle fill:#f6f8fa,stroke:#c1c8cf,stroke-width:1px,rx:12,ry:12,color:#8c959f,stroke-dasharray:4 3
```

*From send to reply: prefill builds the KV cache and the first token; decode then reads the whole cache and appends one entry per new token.*

### Compute-bound versus memory-bound: the roofline

A GPU can do some number of operations per second and move some number of bytes per second. Their ratio, the **ops:byte ratio**, is how much math a kernel must do per byte it reads to keep compute busy. An H100 SXM does about 989 TFLOP/s of dense BF16 and moves 3.35 TB/s, so about **295 FLOPs per byte** ([NVIDIA, checked 2026-12](https://www.nvidia.com/en-us/data-center/h100/); the page lists 1,979 TFLOP/s *with* sparsity).

A kernel's own work-to-traffic ratio is its **arithmetic intensity**. Below the hardware ratio it is memory-bound; above it, compute-bound. The **roofline** is just `performance = min(peak compute, intensity × bandwidth)`.

The operation that matters most is a weight matrix applied to the tokens in a step. The weights are read once per step whatever the number of tokens, so:

$$
\text{intensity} \approx \frac{2 \cdot T \cdot d_{in} d_{out}}{b \cdot d_{in} d_{out}} = \frac{2T}{b}
$$

for T tokens per step and b bytes per weight (when the matrix is much bigger than the activations). In BF16 (b = 2) the intensity is roughly **the number of tokens in the step**:

| Step | Tokens per weight read | Intensity (FLOPs/byte) | On an H100 |
|---|---|---|---|
| Decode, 1 sequence | 1 | ~1 | heavily memory-bound |
| Decode, batch of 64 | 64 | ~64 | still memory-bound |
| Prefill of a 4,096-token prompt | 4,096 | ~1,800 | compute-bound |

So decode is memory-bound mainly because **every step re-reads all the weights (and each sequence's KV cache) to produce one token per sequence**. Attention adds to this, because each new token reads the whole cache, which is why long chats decode more slowly.

> **A note on the book.** *Inference Engineering* (Kiely, 2026) shows decode is memory-bound with a worked example of naive attention that gets an intensity of about 62. That example uses full 4,096 × 128 query matrices, which is the shape of prefill, and its low intensity comes from writing the N × N score matrix to memory, which is exactly what FlashAttention avoids. The conclusion is right, but the weight-reading argument above is the main reason.

> **Try it:** [Roofline explorer](https://ankitrgupta1.github.io/silicon-to-agents/widgets/roofline.html) — slide the tokens per step from one (decode) to thousands (prefill) and watch the point climb the memory slope until it hits the compute roof.

### Batching

Batching runs many users' sequences through the same step. One trip through the weights now produces one token for *each* of them, so total throughput rises almost for free while decode is memory-bound. Prefill already keeps the GPU busy, so the big win is in decode.

Modern engines use **continuous batching** (introduced by [Orca](https://www.usenix.org/conference/osdi22/presentation/yu)): requests join and leave the running batch at every step instead of waiting for a group to form. The real cost of a bigger batch is that each step gets slower (more math, and more KV cache to read), so each user's tokens arrive a little more slowly, and every user's cache takes memory. Choosing the batch size trades total throughput against per-user speed.

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart LR
  W[("Weights in HBM<br/>read once per step")]:::memory --> S{{"One decode step<br/>batch of 64"}}:::compute
  U["Users 1 … 64<br/>each needs its next token"]:::neutral --> S
  KV[("64 KV caches<br/>one per sequence")]:::cache --> S
  S --> O["64 new tokens<br/>for one weight read"]:::compute
  classDef compute fill:#dbe7ff,stroke:#2f6feb,stroke-width:1px,rx:12,ry:12,color:#0b1f44
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef net fill:#ece2ff,stroke:#8250df,stroke-width:1px,rx:12,ry:12,color:#2a124f
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
  classDef idle fill:#f6f8fa,stroke:#c1c8cf,stroke-width:1px,rx:12,ry:12,color:#8c959f,stroke-dasharray:4 3
```

*Batching: every sequence in the batch shares one read of the weights, so total throughput rises while decode is memory-bound. Each sequence's own KV cache is still read separately.*

### The two ceilings on context

- **The context window** is the most tokens a model can handle in one sequence, fixed when it is built. Everything sent to the model counts: system instructions, tool definitions, your messages, its replies, files, tool results and thinking.
- **GPU memory** is the practical limit. Weights take their share; the KV caches of all active sequences fill the rest. When it fills, the server queues new requests, offloads some caches, or drops them and recomputes later.

### Turns and thinking

A **turn** is one round: the user sends a message and the model replies, including any tool calls it makes along the way. Whether old reasoning ("thinking") is resent on later turns is mostly up to the harness (the app or API around the model). Many harnesses keep thinking during a turn's chain of tool calls, so the model can continue its reasoning, then drop it from later turns to save context. Providers document the rules for their models, for example [Anthropic's extended thinking docs](https://docs.claude.com/en/docs/build-with-claude/extended-thinking); these rules change between model generations.

### Measuring speed

| Metric | Meaning | Set mostly by |
|---|---|---|
| TTFT | Time until the first token appears | Prefill (prompt length, queueing, cache hits) |
| TPS / ITL | Tokens per second per user, or inter-token latency | Decode (memory bandwidth, batch size, context length) |
| Throughput | Total tokens per second across all users | Batch size and hardware |

Per token, prefill is far faster than decode: thousands of prompt tokens can go through in a fraction of a second, while decode typically streams tens to low hundreds of tokens per second per user.

## Code

[`s2a.roofline`](../src/s2a/roofline.py): ops:byte ratios, the roofline, the intensity of a linear layer for a given number of tokens, and a memory-bandwidth floor for decode steps. Tested in CI.

```python
from s2a.roofline import H100_SXM_BF16, linear_layer_intensity, is_memory_bound

H100_SXM_BF16.ops_per_byte                         # ~295
linear_layer_intensity(1, 4096, 14336)             # ~1   -> decode, batch 1
linear_layer_intensity(4096, 4096, 14336)          # ~1,800 -> prefill
```

Interactive widget: [Roofline explorer](https://ankitrgupta1.github.io/silicon-to-agents/widgets/roofline.html). Lab notebook: planned.

## Numbers that matter

| Quantity | Value |
|---|---|
| H100 SXM ops:byte ratio (dense BF16) | ~295 FLOPs/byte |
| Linear-layer intensity at decode, batch 1, BF16 | ~1 FLOP/byte |
| Batch size where decode's linear layers stop being memory-bound on an H100 (ignoring the KV cache) | roughly 300 sequences |
| Decode floor for an 8B BF16 model, 1 user at 8k context | ~5 ms per token (see [KV cache](kv-cache.md)) |

## Current consensus (as of 2026-12)

- Continuous batching and paged KV caches are standard in serving engines (vLLM, SGLang, TensorRT-LLM).
- Engines often split long prompts into chunks and mix them with decode steps ("chunked prefill") so a big prompt doesn't stall everyone else's tokens; at large scale, prefill and decode run on separate GPUs ([disaggregation](inference.md)).
- TTFT and per-user TPS are tracked as latency percentiles (p50, p90, p99), not averages.

## What changed

- 2026-12: First version, written from study sessions on *Inference Engineering* (Kiely, 2026), with gaps filled in.
- 2026-12: Added diagrams and an interactive widget.
- 2026-12: Added an architecture diagram and restyled the diagrams.

## Open questions

- How much of the chunked-prefill benefit remains once prefill and decode are disaggregated?

## Resources

- Philip Kiely, *Inference Engineering* (Baseten Books, 2026), chapters 1–2 (B, P)
- Yu et al., [*Orca: A Distributed Serving System for Transformer-Based Generative Models*](https://www.usenix.org/conference/osdi22/presentation/yu) (OSDI 2022; continuous batching) (P)
- Williams, Waterman & Patterson, [*Roofline: An Insightful Visual Performance Model*](https://doi.org/10.1145/1498765.1498785) (CACM 2009) (P)
- Agrawal et al., [*SARATHI: Efficient LLM Inference by Piggybacking Decodes with Chunked Prefills*](https://arxiv.org/abs/2308.16369) (2023) (P)
- Google DeepMind, [*How to Scale Your Model*, "All About Transformer Inference"](https://jax-ml.github.io/scaling-book/inference/) (P)

## Check yourself

Try each one before opening the answer.

**1. Walk through what happens between a user hitting send and seeing the first token.**

<details>
<summary>Answer</summary>

The text is tokenized. In prefill, all the prompt tokens go through the model in one parallel pass; the weights are already in GPU memory. The KV cache is built layer by layer during that pass. The first token comes out at the end of prefill, and that delay is the time to first token. Then decode takes over, generating one token at a time and adding each one to the cache.

</details>

**2. Why is prefill compute-bound but decode memory-bound?**

<details>
<summary>Answer</summary>

It's about math per byte fetched. In prefill, one read of the weights is used for thousands of prompt tokens at once, so there is plenty of math per byte and compute is the limit. In decode, the same full read of the weights (plus the KV cache) produces just one token per sequence, so there is very little math per byte and memory bandwidth is the limit. Decode does not redo earlier work; the cache holds it.

</details>

**3. Why does batching raise throughput, and what does it cost?**

<details>
<summary>Answer</summary>

Decode is memory-bound, so a step that reads the weights once can compute a token for 64 sequences in roughly the time it takes for one: all the sequences' tokens go through the same pass together. Total tokens per second rise a lot. With continuous batching, new requests join at the next step, so waiting for others is not the main cost. The cost is that each step gets slower as the batch grows (more math, more KV cache to read), so each user sees fewer tokens per second, and every sequence's cache uses memory.

</details>
