---
id: architectures.efficient-attention
title: "Efficient Attention: Sliding Window, Linear, Gated, Compressed and MLA"
layer: 04-architectures
pathways: [fundamentals, practitioner]
level: intermediate
prereqs: [foundations.attention, architectures.transformer]
status: evolving
last_reviewed: 2026-12-16
review_every_days: 120
---

# Efficient Attention: Sliding Window, Linear, Gated, Compressed and MLA

## TL;DR

Full attention lets every token look at every earlier token, so the work grows with the square of the length and the KV cache grows with the length. Five families of fixes trade a little of that for speed and memory: **sliding window** (look only at recent tokens), **linear** attention (keep a fixed-size running summary), **gated** linear attention (a summary with a learned write-and-erase gate), **compressed** attention (keep recent tokens exactly, summarise older ones) and **multi-latent attention** (keep every token but store each cache entry much smaller). Most models mix a cheap kind in most layers with full attention every few layers. The choice is made when the model is built and trained, not when you serve it.

> **Try it:** [Efficient attention, animated](https://ankitrgupta1.github.io/silicon-to-agents/widgets/efficient-attention.html): watch tokens arrive and see which earlier tokens each one looks at, and what each design keeps in memory (cache entries growing, being evicted, folded into summaries, zipped, or replaced by a fixed notebook). A second panel shows the costs at real context lengths.

## Intuition

Think of reading a very long meeting transcript.

- **Full attention:** every time someone speaks, you scroll back through the whole transcript. The meeting gets slower and slower.
- **Sliding window:** you only keep the last few pages in your head. Fast, but you forget page one.
- **Linear attention:** you keep one page of notes and update it as people speak. The page never grows, but it can't hold every detail.
- **Gated:** the same notes, with a smarter pen that decides what's worth writing down and what to rub out.
- **Compressed:** the last hour word for word, anything older boiled down to a line every few minutes: a mix of the window and the notes.
- **Multi-latent:** you keep the whole transcript, but every line is written in tiny shorthand that you expand when you read it.

## How it works

### The problem

With 1,000 tokens, causal attention makes about half a million query-key comparisons; with 10,000 tokens it's about 50 million, a hundred times more for ten times the length. FlashAttention and PagedAttention make that work and memory far more efficient, but they don't change the quadratic shape ([kernels](../01-systems/kernels-and-compilers.md), [KV cache](../06-inference/kv-cache.md)). The book (section 2.5) lists five algorithmic fixes:

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart TB
  P["Problem: full attention<br/>every token looks at every earlier token<br/>work grows with length², KV cache grows with length"]:::idle
  P --> A["Look at less"]:::neutral
  P --> B["Remember less"]:::neutral
  P --> C["Store it smaller"]:::neutral
  A --> W["Sliding window<br/>only the last w tokens"]:::compute
  B --> L["Linear attention<br/>a fixed-size running summary"]:::compute
  L --> G["Gated attention / Gated DeltaNet<br/>the summary, with a learned<br/>write-and-erase gate"]:::compute
  B --> CP["Compressed attention<br/>recent tokens exact,<br/>older ones summarised in blocks"]:::compute
  C --> M["Multi-latent attention (MLA)<br/>every token kept,<br/>each KV entry zipped"]:::cache
  classDef compute fill:#dbe7ff,stroke:#2f6feb,stroke-width:1px,rx:12,ry:12,color:#0b1f44
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef net fill:#ece2ff,stroke:#8250df,stroke-width:1px,rx:12,ry:12,color:#2a124f
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
  classDef idle fill:#f6f8fa,stroke:#c1c8cf,stroke-width:1px,rx:12,ry:12,color:#8c959f,stroke-dasharray:4 3
```

*The five fixes from book section 2.5, grouped by what they give up.*

### 1. Sliding-window attention

Each token attends only to the previous *w* tokens, so the work becomes length × *w* instead of length², and each windowed layer only caches *w* entries. Mistral 7B used a 4,096-token window ([Jiang et al., 2023](https://arxiv.org/abs/2310.06825)). On its own it forgets anything older than the window, so modern models interleave it with full layers: Gemma 3 uses five local layers with a 1,024-token window for every global layer, so only the global layers attend to the long context ([Gemma 3 report](https://arxiv.org/abs/2503.19786)).

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart LR
  subgraph FULL["Full attention: token 10,000 looks at"]
    direction LR
    f1["token 1"]:::memory ~~~ f2["…"]:::memory ~~~ f3["token 9,999"]:::memory
  end
  subgraph WIN["Sliding window (w = 1,024): token 10,000 looks at"]
    direction LR
    w0["tokens 1–8,975<br/>ignored"]:::idle ~~~ w1["token 8,976"]:::compute ~~~ w2["…"]:::compute ~~~ w3["token 9,999"]:::compute
  end
  FULL ~~~ WIN
  classDef compute fill:#dbe7ff,stroke:#2f6feb,stroke-width:1px,rx:12,ry:12,color:#0b1f44
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef net fill:#ece2ff,stroke:#8250df,stroke-width:1px,rx:12,ry:12,color:#2a124f
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
  classDef idle fill:#f6f8fa,stroke:#c1c8cf,stroke-width:1px,rx:12,ry:12,color:#8c959f,stroke-dasharray:4 3
  style FULL fill:#f6f8fa,stroke:#d1d9e0,color:#59636e,rx:16,ry:16
  style WIN fill:#f6f8fa,stroke:#d1d9e0,color:#59636e,rx:16,ry:16
```

*Sliding-window attention: each token only attends to the last w tokens, so work per token and the cache per layer stop growing once the sequence is longer than the window.*

### 2. Linear attention

Replace the softmax over all past tokens with a running state that every new token reads and updates ([Katharopoulos et al., 2020](https://arxiv.org/abs/2006.16236)). Cost per token stays constant however long the context, and there is no growing cache for those layers, just a fixed-size state. The price is detail: a squeezed summary is worse at recalling exact facts from far back. MiniMax-01 uses its "lightning" linear attention in 7 of every 8 layers, with ordinary softmax attention in the eighth ([MiniMax](https://huggingface.co/blog/MiniMax-AI/minimax01)).

### 3. Gated attention

Gating adds a learned control over what enters and leaves the state, so the notes stay useful longer (for example [Gated DeltaNet](https://arxiv.org/abs/2412.06464)). Qwen3-Next mixes Gated DeltaNet with standard (gated) attention at 3:1, so 75% of layers are linear; the Qwen team reports this beat single-type stacks in their experiments ([Alibaba Cloud](https://www.alibabacloud.com/blog/602580)).

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart LR
  T1["new token"]:::neutral --> R["read the notes<br/>(fixed size)"]:::compute --> O["output"]:::neutral
  T1 --> U["update the notes"]:::cache
  U --> N[("notes / state<br/>same size at token 10<br/>or token 1,000,000")]:::memory
  N --> R
  GATE["gate: what to write,<br/>what to erase"]:::net -.-> U
  classDef compute fill:#dbe7ff,stroke:#2f6feb,stroke-width:1px,rx:12,ry:12,color:#0b1f44
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef net fill:#ece2ff,stroke:#8250df,stroke-width:1px,rx:12,ry:12,color:#2a124f
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
  classDef idle fill:#f6f8fa,stroke:#c1c8cf,stroke-width:1px,rx:12,ry:12,color:#8c959f,stroke-dasharray:4 3
```

*Linear attention keeps a running summary instead of every past token. Gated variants (Gated DeltaNet) learn what to write and what to forget, so the notes stay useful longer.*

### 4. Compressed attention

Keep recent tokens exactly and compress older blocks of tokens into single summary entries, so the cache still grows, but much more slowly. DeepSeek's Native Sparse Attention combines three paths: compressed coarse-grained tokens, a selection of fine-grained tokens, and a sliding window for local context ([Yuan et al., 2025](https://arxiv.org/abs/2502.11089)). DeepSeek-V4's Compressed Sparse Attention compresses every *m* tokens' KV cache into one entry and then picks the most relevant entries ([DeepSeek-V4](https://arxiv.org/abs/2606.19348)).

### 5. Multi-latent attention (MLA)

MLA doesn't change who looks at what: every token still attends to every earlier token. It changes **storage**. A learned down-projection squeezes each token's keys and values into a small latent vector, which is what the KV cache stores; a learned up-projection expands it back when attention reads it. Both are trained with the model. Every token keeps its own entry (nothing is merged), but each entry is much smaller, so far more users fit on a GPU. DeepSeek-V2 reported a 93.3% smaller KV cache ([DeepSeek-V2](https://arxiv.org/abs/2405.04434)); DeepSeek-V3 and Kimi K2 use it too.

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart LR
  H["token's hidden state"]:::neutral --> Z["down-projection<br/>(learned 'zip')"]:::compute --> L[("small latent<br/>stored in KV cache<br/>e.g. 576 numbers<br/>instead of 32,768")]:::cache
  L --> UP["up-projection<br/>(learned 'unzip')<br/>K and V for every head"]:::compute --> A["attention, as usual,<br/>over every past token"]:::memory
  classDef compute fill:#dbe7ff,stroke:#2f6feb,stroke-width:1px,rx:12,ry:12,color:#0b1f44
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef net fill:#ece2ff,stroke:#8250df,stroke-width:1px,rx:12,ry:12,color:#2a124f
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
  classDef idle fill:#f6f8fa,stroke:#c1c8cf,stroke-width:1px,rx:12,ry:12,color:#8c959f,stroke-dasharray:4 3
```

*Multi-latent attention changes storage, not who looks at what: each token's cache entry is a small learned latent that is expanded back into keys and values when attention reads it.*

### Hybrids: why models mix them

Every cheap variant loses some exact recall. A few full-attention layers restore it, so most layers can be cheap. The memory saving is large: with a 5:1 local/global stack and a 1,024-token window, a 128k-token context needs under 18% of the KV cache that all-full attention would (`hybrid_kv_bytes`, below).

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart LR
  subgraph G3["Gemma 3 · 5 local : 1 global"]
    direction TB
    a1["local · 1,024 window"]:::compute ~~~ a2["local"]:::compute ~~~ a3["local"]:::compute ~~~ a4["local"]:::compute ~~~ a5["local"]:::compute ~~~ a6["GLOBAL · sees everything"]:::memory
  end
  subgraph Q3["Qwen3-Next · 3 linear : 1 full"]
    direction TB
    b1["Gated DeltaNet<br/>fixed-size state"]:::cache ~~~ b2["Gated DeltaNet"]:::cache ~~~ b3["Gated DeltaNet"]:::cache ~~~ b4["Gated attention<br/>FULL, KV cache"]:::memory
  end
  subgraph MM["MiniMax-01 · 7 linear : 1 softmax"]
    direction TB
    c1["Lightning (linear) ×7"]:::cache ~~~ c2["Softmax attention ×1"]:::memory
  end
  G3 ~~~ Q3 ~~~ MM
  classDef compute fill:#dbe7ff,stroke:#2f6feb,stroke-width:1px,rx:12,ry:12,color:#0b1f44
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef net fill:#ece2ff,stroke:#8250df,stroke-width:1px,rx:12,ry:12,color:#2a124f
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
  classDef idle fill:#f6f8fa,stroke:#c1c8cf,stroke-width:1px,rx:12,ry:12,color:#8c959f,stroke-dasharray:4 3
  style G3 fill:#f6f8fa,stroke:#d1d9e0,color:#59636e,rx:16,ry:16
  style Q3 fill:#f6f8fa,stroke:#d1d9e0,color:#59636e,rx:16,ry:16
  style MM fill:#f6f8fa,stroke:#d1d9e0,color:#59636e,rx:16,ry:16
```

*Hybrids: most layers are cheap, and a few full-attention layers keep exact recall of anything in the context. Each block pattern repeats up the stack.*

### Which models use which (as of 2026-12)

| Approach | Examples | Source |
|---|---|---|
| Sliding window + full layers | Gemma 3 (5:1, window 1,024), Mistral 7B (window 4,096), gpt-oss (alternating, 128-token band) | [Gemma 3](https://arxiv.org/abs/2503.19786), [Mistral](https://arxiv.org/abs/2310.06825), [OpenAI](https://openai.com/index/introducing-gpt-oss/) |
| Linear + full layers | MiniMax-01 / M1 (7:1) | [MiniMax](https://huggingface.co/blog/MiniMax-AI/minimax01) |
| Gated linear + full layers | Qwen3-Next (3:1) | [Alibaba Cloud](https://www.alibabacloud.com/blog/602580) |
| Compressed / sparse | DeepSeek NSA, DeepSeek-V4 | [NSA](https://arxiv.org/abs/2502.11089), [DeepSeek-V4](https://arxiv.org/abs/2606.19348) |
| Multi-latent attention | DeepSeek-V2/V3, Kimi K2 | [DeepSeek-V2](https://arxiv.org/abs/2405.04434) |

**Closed models.** OpenAI and Anthropic don't publish the attention design of their main models. The nearest public hints are OpenAI's: the Sparse Transformer paper ([Child et al., 2019](https://arxiv.org/abs/1904.10509)), GPT-3's mix of dense and locally banded sparse layers ([Brown et al., 2020](https://arxiv.org/abs/2005.14165)), and the open-weight gpt-oss, whose attention alternates banded-window and fully dense layers with a 128-token band, following GPT-3 ([gpt-oss model card](https://deploymentsafety.openai.com/gpt-oss)).

### Picking one

You rarely pick at serving time: the attention design is part of the model. If you run DeepSeek you get MLA; if you run Gemma you get sliding windows. For model builders, roughly: long-context cost points to windowed, linear, gated or compressed layers; serving many users per GPU points to MLA (or GQA); and nearly everyone keeps some full-attention layers. For inference engineers, the design changes the KV-cache maths, which kernels you need, and how well an engine supports the model.

## Code

[`s2a.efficient_attention`](../src/s2a/efficient_attention.py): comparison counts (including `compressed_pairs`), per-layer cache entries for each design, hybrid KV memory and the MLA compression ratio. The [animated widget](https://ankitrgupta1.github.io/silicon-to-agents/widgets/efficient-attention.html) uses the same formulas.

```python
from s2a.efficient_attention import attention_pairs, hybrid_kv_bytes, mla_ratio

attention_pairs(10_000) / attention_pairs(1_000)                 # ~100x work for 10x length
hybrid_kv_bytes(128_000, 60, 6, "window", 1.0, window=1024) / \
    hybrid_kv_bytes(128_000, 60, 1, "window", 1.0)                # ~0.17 of full attention's cache
mla_ratio(kv_heads=128, head_dim=128, latent_dim=512, rope_dim=64)  # ~57x smaller than full MHA K and V
```

## Numbers that matter

| What | Value | Source |
|---|---|---|
| Work for 10× longer context, full attention | ~100× | `attention_pairs` |
| Gemma 3 layer pattern | 5 local (1,024 window) : 1 global | [Gemma 3](https://arxiv.org/abs/2503.19786) |
| Qwen3-Next layer pattern | 3 Gated DeltaNet : 1 attention | [Alibaba Cloud](https://www.alibabacloud.com/blog/602580) |
| MiniMax-01 layer pattern | 7 lightning (linear) : 1 softmax | [MiniMax](https://huggingface.co/blog/MiniMax-AI/minimax01) |
| DeepSeek-V2 KV-cache saving from MLA | 93.3% | [DeepSeek-V2](https://arxiv.org/abs/2405.04434) |

## Current consensus (as of 2026-12)

- Pure full attention is giving way to hybrids: cheap layers (windowed, linear/gated or compressed) for most of the stack, full attention every few layers.
- MLA (and GQA) are the main tools for shrinking the KV cache per token; they compose with the hybrids.
- Closed frontier labs don't publish their attention designs.

## What changed

- 2026-12: First version, covering book section 2.5 from a voice study session, with model examples, hybrid memory arithmetic and an animated widget.

## Open questions

- How far can the ratio of cheap to full layers go before long-context recall suffers?
- How should prefix caching and disaggregation handle fixed-size linear states alongside ordinary KV caches?

## Resources

- Philip Kiely, *Inference Engineering* (Baseten Books, 2026), section 2.5 (B, P)
- Gemma Team, [*Gemma 3 Technical Report*](https://arxiv.org/abs/2503.19786) (2025) (P)
- Yang et al., [*Gated Delta Networks*](https://arxiv.org/abs/2412.06464) (2024) (P)
- Yuan et al., [*Native Sparse Attention*](https://arxiv.org/abs/2502.11089) (2025) (P)
- DeepSeek-AI, [*DeepSeek-V2*](https://arxiv.org/abs/2405.04434), MLA (2024) (P)
- See also: [Attention](../03-foundations/attention.md), [KV cache](../06-inference/kv-cache.md)

## Check yourself

Try each one before opening the answer.

**1. Why do sliding-window models keep a few full-attention layers?**

<details>
<summary>Answer</summary>

Windowed layers save the work and memory, but they can't see anything older than the window. The few full layers can still see the whole context, so a fact from the start of a long prompt isn't lost: it can be picked up by a full layer and carried forward.

</details>

**2. How is compressed attention different from linear attention?**

<details>
<summary>Answer</summary>

Linear attention squeezes everything into one fixed-size state, so memory stays constant but detail is lost. Compressed attention keeps recent tokens exactly and only summarises older blocks, and those summaries still accumulate (slowly). So it remembers more than linear attention and costs a bit more: a mix of a window for the recent part and summaries for the old part.

</details>

**3. Which of the five keeps every token but stores each one smaller, and why does that matter for serving?**

<details>
<summary>Answer</summary>

Multi-latent attention. Each token's KV-cache entry is compressed into a small learned latent and expanded when attention reads it; nothing is merged or dropped. Because the cache per token is many times smaller (DeepSeek-V2 reported 93.3% less), a GPU can hold far more users' conversations at once, which raises throughput and cuts cost per token.

</details>
