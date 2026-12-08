---
id: inference.quantization
title: Quantization
layer: 06-inference
pathways: [builder, practitioner]
level: intermediate
prereqs: [inference.fundamentals, inference.kv-cache]
status: evolving
last_reviewed: 2026-12-07
review_every_days: 120
---

# Quantization

## TL;DR

Quantization stores weights (and sometimes activations and the KV cache) in fewer bits, such as 8 or 4 instead of 16. Less data per weight means faster memory-bound decode, room for more KV cache and more users, and lower cost. The risk is rounding error, which is controlled with floating-point formats, per-block scale factors and careful handling of outliers, and checked with evaluations against the 16-bit baseline.

## Intuition

It is rounding: 3.14159 stored as 3.14. Audio works the same way. A CD maps a smooth wave onto 16-bit levels; fewer bits means more rounding error, heard as hiss. In a model the error shows up as slightly worse answers instead.

Two ideas do most of the work:

- **Where the levels sit.** 8 bits give only 256 values. An integer format (INT8) spaces them evenly, like marks on a ruler. A floating-point format (FP8) packs them finely near zero, where most weights live, and spreads them out further away, so it still reaches the rare large values (outliers) that matter a lot to quality.
- **Scale factors.** Before rounding, divide a group of numbers by a scale chosen so the group's largest value lands on the format's top level. Everything else in the group fits beneath it. Smaller groups (blocks of 16 or 32 neighbouring weights) each get their own "recording volume".

## How it works

### Why it speeds things up

| Phase | Effect of halving the bits |
|---|---|
| Decode (memory-bound) | Half the bytes per weight to read, so roughly up to twice the tokens per second |
| Prefill (compute-bound) | Lower-precision tensor cores have about twice the throughput |
| Memory | Freed memory holds more KV cache: more users or longer contexts |

Overheads (dequantizing, scales, kernels) mean the gain is smaller in practice. *Inference Engineering* (Kiely, 2026) puts one step down (say 16 → 8 bits) at about 30–50% better LLM performance.

### Integer versus floating point: a worked example

Suppose most weights are around 0.01–0.02 but one is 50, and the whole tensor shares one scale.

- **INT8:** 255 evenly spaced levels from −50 to +50, so each step is about 0.4 wide. All the tiny weights round to zero and their information is lost.
- **FP8 (E4M3):** the scale maps 50 to the top value (448). Near zero the levels are very fine, so 0.01 and 0.02 stay distinct while 50 still fits.

Floating-point formats have a sign bit, exponent bits (range) and mantissa bits (detail). E4M3 has 4 exponent and 3 mantissa bits; E5M2 trades detail for range. FP4 (E2M1) has only 15 distinct values: ±{0, 0.5, 1, 1.5, 2, 3, 4, 6} ([OCP MX spec](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf)).

### Block scaling: a worked example

A row of eight weights: four near 0.01 (0.012, 0.015, 0.011, 0.013) and four near 5 (4.8, 5.2, 5.0, 4.9).

- **One scale for the row:** it must stretch to 5.2, so the four tiny weights all round to the same value (zero in FP4).
- **Two blocks of four:** the first block's scale is set from 0.015, the second from 5.2. Each block spreads its few levels over its own range, so 0.011 and 0.015 stay distinguishable.

The block size is fixed by the format, not learned: **NVFP4 uses 16 values per block** with an FP8 (E4M3) scale plus a per-tensor scale ([NVIDIA](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/)); the **OCP MX formats (MXFP8, MXFP6, MXFP4) use 32** with a power-of-two scale. "MX" means *microscaling* (the book's table expands it as "mixed-precision", which is not right). The scale costs little: one 8-bit scale per 16 weights makes NVFP4 about 4.5 bits per weight.

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart LR
  R["Row of BF16 weights<br/>e.g. 4,096 values"]:::neutral --> B["Split into blocks<br/>of 16 (NVFP4) or 32 (MX)"]:::neutral
  B --> S["Per block:<br/>scale = max |w| ÷ 6<br/>(6 = FP4's top value)"]:::compute
  S --> Q["Divide by scale,<br/>round to nearest of<br/>±0, 0.5, 1, 1.5, 2, 3, 4, 6"]:::compute
  Q --> St[("Store: 4-bit codes<br/>+ one 8-bit scale per block<br/>≈ 4.5 bits per weight")]:::cache
  St --> U["At compute time:<br/>code × scale ≈ original"]:::memory
  classDef compute fill:#dbe7ff,stroke:#2f6feb,stroke-width:1px,rx:12,ry:12,color:#0b1f44
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef net fill:#ece2ff,stroke:#8250df,stroke-width:1px,rx:12,ry:12,color:#2a124f
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
  classDef idle fill:#f6f8fa,stroke:#c1c8cf,stroke-width:1px,rx:12,ry:12,color:#8c959f,stroke-dasharray:4 3
```

*Block scaling in NVFP4. Each block's largest value lands on the grid's top value, so small blocks keep their small values distinct.*

> **Try it:** [Block quantization explorer](https://ankitrgupta1.github.io/silicon-to-agents/widgets/quantization.html) — start with one scale for the whole row and watch the tiny weights collapse to zero, then shrink the block size and see them survive.

### What gets quantized

| Target | Typical choice | Notes |
|---|---|---|
| Weights only | INT4/FP4 weights, 16-bit math (e.g. GPTQ, AWQ) | Helps memory-bound decode most |
| Weights and activations | FP8 (Hopper and later), FP4 (Blackwell and later) | Also speeds up compute-bound prefill |
| KV cache | FP8 is common | Halves the cache, so twice the users or context; errors show up first on long contexts. See [KV cache](kv-cache.md) |

Post-training methods differ in how they protect sensitive values. [LLM.int8()](https://arxiv.org/abs/2208.07339) keeps outlier features in 16-bit, [SmoothQuant](https://arxiv.org/abs/2211.10438) moves activation outliers into the weights, [GPTQ](https://arxiv.org/abs/2210.17323) corrects rounding error using second-order information, and [AWQ](https://arxiv.org/abs/2306.00978) protects the weights that matter most to activations. Some layers (often embeddings, the output head, or the first and last blocks) are usually kept at higher precision.

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart LR
  subgraph MEM["GPU memory"]
    direction TB
    W[("Weights<br/>FP4 codes + FP8 block scales")]:::memory
    KV[("KV cache<br/>FP8")]:::cache
  end
  A["Activations in<br/>BF16 or FP8"]:::neutral --> TC
  W --> TC["Tensor core<br/>multiplies low-bit values,<br/>applies block scales"]:::compute
  TC --> ACC["Accumulate in FP32<br/>so rounding errors<br/>don't pile up"]:::compute
  ACC --> OUT["Output activations<br/>back to BF16"]:::neutral
  KV --> ATT["Attention<br/>reads the FP8 cache"]:::compute
  KEEP["Often kept at 16-bit:<br/>embeddings, output head,<br/>norms, some first/last layers"]:::idle
  classDef compute fill:#dbe7ff,stroke:#2f6feb,stroke-width:1px,rx:12,ry:12,color:#0b1f44
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef net fill:#ece2ff,stroke:#8250df,stroke-width:1px,rx:12,ry:12,color:#2a124f
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
  classDef idle fill:#f6f8fa,stroke:#c1c8cf,stroke-width:1px,rx:12,ry:12,color:#8c959f,stroke-dasharray:4 3
  style MEM fill:#f6f8fa,stroke:#d1d9e0,color:#59636e,rx:16,ry:16
```

*Where each precision lives in a quantized deployment. Products are summed at higher precision, and the most sensitive pieces usually stay at 16 bits.*

### Why 16-bit was the starting point

Training nudges weights by tiny amounts millions of times; with too few bits those nudges round away. Training was FP32 until [mixed-precision training](https://arxiv.org/abs/1710.03740) (2017): do the heavy matrix math in 16-bit on tensor cores (introduced with NVIDIA Volta), but keep a 32-bit master copy of the weights to accumulate updates. BF16, which keeps FP32's exponent range with fewer mantissa bits, made 16-bit training stable and became the default with Ampere (2020). Released models are usually saved in BF16, then quantized further for serving. Hardware and models have co-evolved since: [FP8](https://arxiv.org/abs/2209.05433) arrived with Hopper (2022) and some labs now train with FP8 matrix math (e.g. [DeepSeek-V3](https://arxiv.org/abs/2412.19437)); FP4 arrived with Blackwell.

### Why fewer bits can still work

It is not that weights are small: floating point and scales handle any range. It is that within a small block, values are fairly similar, so 16 well-placed levels are enough, while the few that stand out get special handling. Large models also have redundancy, so small independent errors tend to average out, and models trained or fine-tuned with low precision in mind ("quantization-aware training") learn to tolerate it. Below about 4 bits, quality usually drops sharply; research like [BitNet b1.58](https://arxiv.org/abs/2402.17764) (weights of −1, 0 or +1, trained that way from scratch) is promising but not mainstream.

### Checking quality

Judge by outputs, not by how much the weights moved:

1. Run the 16-bit model and the quantized model on the same evaluations: standard benchmarks plus tests for your own use case.
2. Compare against the 16-bit baseline, not just a pass mark.
3. Look hardest at long contexts, reasoning and tricky tasks, where errors appear first.

FP8 is usually close to lossless; FP4 needs more care.

## Code

[`s2a.quant`](../src/s2a/quant.py) simulates quantization ("fake quant"): it builds the FP4, FP8 and INT grids, rounds onto them with per-tensor or per-block scales, and reports error and storage cost. The tests reproduce both worked examples above.

```python
import numpy as np
from s2a.quant import FP4_E2M1, fake_quantize, mse

row = np.array([0.012, 0.015, 0.011, 0.013, 4.8, 5.2, 5.0, 4.9])
per_row, _ = fake_quantize(row, FP4_E2M1)                 # tiny values -> 0
per_block, scales = fake_quantize(row, FP4_E2M1, block_size=4)
mse(row, per_block) < mse(row, per_row)                   # True
```

Interactive widget: [Block quantization explorer](https://ankitrgupta1.github.io/silicon-to-agents/widgets/quantization.html). Lab notebook: planned.

## Numbers that matter

| Format | Bits per weight (incl. scales) | 70B-parameter model |
|---|---|---|
| BF16 | 16 | 140 GB |
| FP8 | 8 | 70 GB |
| MXFP4 (block 32) | 4.25 | ~37 GB |
| NVFP4 (block 16) | 4.5 | ~39 GB |

## Current consensus (as of 2026-12)

- FP8 weights and activations are a safe default on Hopper-class GPUs; FP8 KV caches are common.
- 4-bit floating-point formats with fine-grained block scales (NVFP4, MXFP4) are the frontier on Blackwell; NVIDIA reports Blackwell Ultra peak dense NVFP4 at about 3× its FP8 throughput ([NVIDIA, 2025](https://developer.nvidia.com/blog/3-ways-nvfp4-accelerates-ai-training-and-inference)).
- Some models now ship trained natively at low precision rather than quantized afterwards.

## What changed

- 2026-12: First version, written from study sessions on *Inference Engineering* (Kiely, 2026), with corrections and gaps filled in.
- 2026-12: Added diagrams and an interactive widget.
- 2026-12: Added an architecture diagram and restyled the diagrams.

## Open questions

- NVIDIA quotes about 50 PFLOP/s of NVFP4 inference compute for its Rubin platform ([NVIDIA](https://developer.nvidia.com/blog/?p=112492)). How much of that shows up in delivered tokens per second once memory bandwidth is accounted for?
- Where is the practical floor for native low-bit training: FP4, or lower?

## Resources

- Philip Kiely, *Inference Engineering* (Baseten Books, 2026), section 5.1 (B, P)
- Micikevicius et al., [*Mixed Precision Training*](https://arxiv.org/abs/1710.03740) (2017) (P)
- Micikevicius et al., [*FP8 Formats for Deep Learning*](https://arxiv.org/abs/2209.05433) (2022) (P)
- Rouhani et al., [*Microscaling Data Formats for Deep Learning*](https://arxiv.org/abs/2310.10537) (2023) (P)
- NVIDIA, [*Introducing NVFP4 for Efficient and Accurate Low-Precision Inference*](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/) (2025) (B, P)
- Frantar et al., [*GPTQ*](https://arxiv.org/abs/2210.17323) (2022); Lin et al., [*AWQ*](https://arxiv.org/abs/2306.00978) (2023) (P)

## Check yourself

Try each one before opening the answer.

**1. Why does quantization make decode faster?**

<details>
<summary>Answer</summary>

Decode is memory-bound: each step reads all the weights to produce one token per sequence. With fewer bits per weight there are fewer bytes to read each step, so each step finishes sooner. The freed memory also holds more KV cache, so more sequences can be batched.

</details>

**2. In a block of 16 weights, what is the scale set to, and why does a block size of 16 beat one scale per row?**

<details>
<summary>Answer</summary>

The scale is set from the block's largest magnitude, so that value lands on the format's top level and every other value in the block fits beneath it without overflowing. With one scale per row, a few large values stretch the range and the small ones collapse onto the same level. Per-block scales let each small group use its few levels across just its own range, at a cost of about one 8-bit scale per 16 weights.

</details>

**3. What are the trade-offs of FP8 versus FP4, and how would you check quality didn't drop?**

<details>
<summary>Answer</summary>

Gains: less memory, faster decode (and faster prefill when activations are quantized too), more room for KV cache and users, lower cost; one step down is roughly 30–50% faster in practice. FP8 is usually close to lossless; FP4 gives more savings but is riskier and needs fine-grained block scaling. To check, run the 16-bit baseline and the quantized model through the same benchmarks and your own task tests, compare the scores, and pay special attention to long-context and hard reasoning cases.

</details>
