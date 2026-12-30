---
id: hardware.gpu-architecture
title: GPU Architecture and Generations
layer: 00-hardware
pathways: [builder, practitioner]
level: intro
prereqs: [inference.fundamentals]
status: evolving
last_reviewed: 2026-12-09
review_every_days: 120
---

# GPU Architecture and Generations

## TL;DR

A GPU is many identical mini-processors (**streaming multiprocessors**, SMs), each with **tensor cores** for matrix multiplies and **CUDA cores** for everything else, fed by a ladder of memories from tiny-and-fast registers to big-and-slow HBM. Each NVIDIA generation adds lower-precision tensor cores (FP8 on Hopper, FP4 on Blackwell), more and faster memory, and faster links between GPUs. You rent them as whole 8-GPU servers, single GPUs, or MIG slices of one GPU.

## Intuition

Think of a factory with 132 identical workshops. Each workshop (SM) has a giant press that stamps out matrix multiplications (tensor cores), general workers who trim, sort and pack (CUDA cores), a small workbench (shared memory) and pockets (registers). Down the hall is a shared shelf (L2 cache) and, further away, the big storeroom (HBM). A big matrix multiply is cut into tiles, and each workshop gets a few tiles to do in parallel.

## How it works

### Inside a GPU

**Streaming multiprocessors.** The H100 SXM has 132 SMs ([NVIDIA](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)). To multiply two large matrices, the output is cut into tiles (say 128 × 128); each tile needs only certain rows of one input and certain columns of the other, so tiles can be computed independently and are shared out across the SMs. A single multiplication of two numbers is never split; it is the big job that is divided.

**Tensor cores** do one thing: matrix multiply-accumulate on small blocks, in several formats (FP16, BF16, FP8, FP4 depending on generation). They do almost all the arithmetic in a transformer. Lower precision means more numbers per step, which is why FP8 and FP4 are faster on hardware that supports them.

**CUDA cores** are general-purpose: additions, comparisons, scaling, activation functions, normalization, applying quantization scales, sampling, address arithmetic. **Special function units** handle things like exponentials for softmax. They do a small share of the total math, but nothing finishes without them.

**The memory hierarchy** (H100 figures from NVIDIA's [Hopper tuning guide](https://docs.nvidia.com/cuda/archive/11.8.0/hopper-tuning-guide/index.html) and [product page](https://www.nvidia.com/en-us/data-center/h100/), checked 2026-12):

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart LR
  R["<b>Registers</b><br/>each thread's own<br/>64K × 32-bit per SM<br/><i>fastest</i>"]:::cache
  S["<b>Shared memory / L1</b><br/>per SM workbench<br/>up to 228 KB"]:::cache
  L2["<b>L2 cache</b><br/>shared by all SMs<br/>50 MB"]:::cache
  H[("<b>HBM</b><br/>weights + KV cache<br/>80 GB · 3.35 TB/s<br/><i>slowest of the four</i>")]:::memory
  R <--> S <--> L2 <--> H
  classDef compute fill:#dbe7ff,stroke:#2f6feb,stroke-width:1px,rx:12,ry:12,color:#0b1f44
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef net fill:#ece2ff,stroke:#8250df,stroke-width:1px,rx:12,ry:12,color:#2a124f
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
  classDef idle fill:#f6f8fa,stroke:#c1c8cf,stroke-width:1px,rx:12,ry:12,color:#59636e,stroke-dasharray:4 3
```

*The H100's memory hierarchy, from tiny and fast to big and slow. Fast kernels keep data as far left as they can.*

Fast kernels such as FlashAttention keep tiles in registers and shared memory and make as few trips to HBM as possible (see [Kernels, fusion and compilers](../01-systems/kernels-and-compilers.md)).

### Generations

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart TB
  A["<b>Ampere · 2020</b><br/>A100<br/>BF16 tensor cores<br/>MIG introduced"]:::neutral --> H["<b>Hopper · 2022</b><br/>H100 · 80 GB<br/>FP8 tensor cores"]:::compute
  H --> H2["<b>H200</b><br/>same compute<br/>141 GB · 4.8 TB/s"]:::memory
  H2 --> B["<b>Blackwell · 2024</b><br/>B200 · 180 GB · 8 TB/s<br/>FP4 tensor cores<br/>NVL72 racks"]:::compute
  B --> RU["<b>Rubin</b><br/>288 GB HBM4<br/>50 PF NVFP4<br/>with Vera CPU"]:::net
  classDef compute fill:#dbe7ff,stroke:#2f6feb,stroke-width:1px,rx:12,ry:12,color:#0b1f44
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef net fill:#ece2ff,stroke:#8250df,stroke-width:1px,rx:12,ry:12,color:#2a124f
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
  classDef idle fill:#f6f8fa,stroke:#c1c8cf,stroke-width:1px,rx:12,ry:12,color:#59636e,stroke-dasharray:4 3
```

*NVIDIA data-centre generations used for LLM serving. Each step adds lower-precision tensor cores, more and faster memory, and faster links between GPUs.*

- **Hopper (2022): H100.** First NVIDIA generation with FP8 tensor cores, which is when 8-bit inference took off.
- **H200.** The same Hopper chip with 141 GB of HBM3E at 4.8 TB/s instead of 80 GB at 3.35 TB/s ([NVIDIA](https://www.nvidia.com/en-us/data-center/h200/)). Same compute, so **prefill and time to first token barely change**; faster memory makes **decode** faster, and more memory fits bigger batches and longer KV caches, so throughput and users per GPU rise.
- **Ada Lovelace (same era): L4, L40S.** Cheaper, graphics-oriented cards with less and slower memory and no NVLink: fine for small models and cost-sensitive work, not for large LLMs.
- **Blackwell (2024): B200, B300.** Adds FP4 tensor cores with hardware for per-block scales (NVFP4). A DGX B200 has 8 GPUs with 1,440 GB and 64 TB/s in total, i.e. 180 GB and 8 TB/s per GPU ([NVIDIA](https://www.nvidia.com/en-us/data-center/dgx-b200/)); the HGX B200 board is rated at 1,000 W per GPU ([Lenovo](https://lenovopress.lenovo.com/LP2226)). Blackwell also brought the GB200 NVL72 rack: 72 GPUs in one NVLink domain.
- **Rubin.** HBM4 and 50 PFLOP/s of NVFP4 inference per GPU, 288 GB per GPU, paired with the **Vera** CPU ([NVIDIA](https://www.nvidia.com/en-us/data-center/technologies/rubin/)). NVIDIA's regional product pages list per-GPU HBM4 bandwidth as both 19.2 and 22 TB/s, so treat it as about 20 TB/s until final specs settle.
- **Grace and Vera CPUs.** NVIDIA's Arm CPUs, paired with GPUs in "superchips" (GB200 is Grace + Blackwell) over a fast chip-to-chip link (NVLink-C2C). The GPU can reach the CPU's large memory quickly, which helps KV-cache offload.

### Why FP4 needed new silicon

A tensor core is fixed hardware built for particular number formats. Hopper's support FP16, BF16, FP8 and INT8 but not FP4, so 4-bit weights on Hopper must be converted up before multiplying: you save memory but get no extra speed. A 4-bit multiplier is a small, simple circuit; the harder parts are the extras (reading and applying a scale for every 16 values, accumulating at higher precision) and the bet of spending chip area before research showed block-scaled 4-bit models kept their quality. Hardware and model research move together (see [Quantization](../06-inference/quantization.md)).

### Instances: how you rent GPUs

- **Whole 8-GPU servers** joined by NVLink are the standard unit for big models; that is why tensor parallelism of 8 (TP8) is so common.
- **Single GPUs** for mid-sized models.
- **Multi-Instance GPU (MIG)** splits one GPU into up to seven isolated instances, each with its own memory, cache and compute ([NVIDIA](https://www.nvidia.com/en-us/technologies/multi-instance-gpu/)). A 5 GB embedding model on a whole 80 GB H100 leaves about 94% of the memory idle; with MIG the same GPU can run seven copies, or a mix of small models, each walled off from the others.

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart TB
  subgraph WHOLE["One whole H100 · one 5 GB model"]
    direction LR
    U["5 GB used"]:::compute
    I["~75 GB idle"]:::idle
  end
  subgraph SPLIT["Same H100 with MIG · 7 isolated slices"]
    direction LR
    s1["slice 1 · embedding model"]:::compute
    s2["slice 2 · embedding model"]:::compute
    s3["slice 3 · speech model"]:::compute
    s4["slices 4–7 · other small models"]:::compute
  end
  WHOLE -- "partition" --> SPLIT
  classDef compute fill:#dbe7ff,stroke:#2f6feb,stroke-width:1px,rx:12,ry:12,color:#0b1f44
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef net fill:#ece2ff,stroke:#8250df,stroke-width:1px,rx:12,ry:12,color:#2a124f
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
  classDef idle fill:#f6f8fa,stroke:#c1c8cf,stroke-width:1px,rx:12,ry:12,color:#59636e,stroke-dasharray:4 3
  style WHOLE fill:#f6f8fa,stroke:#d1d9e0,color:#59636e,rx:16,ry:16
  style SPLIT fill:#f6f8fa,stroke:#d1d9e0,color:#59636e,rx:16,ry:16
```

*Multi-Instance GPU: one physical GPU becomes up to seven isolated GPUs, each with its own memory, cache and compute, so small models don't waste a whole card.*

### Beyond NVIDIA

- **AMD Instinct** GPUs, programmed through ROCm; vLLM and SGLang run on them.
- **Google TPUs**, programmed through JAX and XLA; Google serves Gemini on them.
- **AWS Trainium and Inferentia**, cheaper inside Amazon's cloud.
- **Groq and Cerebras** keep models in very large amounts of on-chip SRAM instead of HBM, so decode is extremely fast. NVIDIA now offers a Groq 3 LPX inference rack alongside Vera Rubin ([NVIDIA](https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/)).

The trade-off for all of them is software: fewer supported models and fewer engine features than CUDA.

### Local inference

On Apple silicon the CPU and GPU share one large memory pool, so surprisingly large quantized models fit on a laptop; llama.cpp, Ollama and Apple's MLX make this easy. The same rule applies: decode is limited by memory bandwidth, which is far lower than a data-centre GPU's, so tokens arrive more slowly. Phone models must be small (a few billion parameters at 4 bits) to fit and to save battery. The appeal is privacy, offline use and no per-token cost.

## Code

[`s2a.hardware`](../src/s2a/hardware.py): how many GPUs a model needs to fit, how much of a whole GPU a small model leaves idle, and how many copies fit with MIG.

```python
from s2a.hardware import weights_bytes, min_gpus, mig_copies, idle_fraction

min_gpus(weights_bytes(70e9, 1), kv_bytes=10e9, gpu_bytes=80e9)   # 2 H100s for 70B in FP8
idle_fraction(5e9, 80e9)                                          # ~0.94 of an H100 idle
mig_copies(5e9, slice_bytes=10e9)                                 # 7
```

Lab notebook: planned.

## Numbers that matter

| GPU | Memory | Bandwidth | Lowest tensor-core format | Source (checked 2026-12) |
|---|---|---|---|---|
| H100 SXM | 80 GB HBM3 | 3.35 TB/s | FP8 | [NVIDIA](https://www.nvidia.com/en-us/data-center/h100/) |
| H200 SXM | 141 GB HBM3E | 4.8 TB/s | FP8 | [NVIDIA](https://www.nvidia.com/en-us/data-center/h200/) |
| B200 (in DGX B200) | 180 GB HBM3E | 8 TB/s | FP4 | [NVIDIA](https://www.nvidia.com/en-us/data-center/dgx-b200/) |
| Rubin | 288 GB HBM4 | ~20 TB/s | FP4 (NVFP4) | [NVIDIA](https://www.nvidia.com/en-us/data-center/technologies/rubin/) |

## Current consensus (as of 2026-12)

- Hopper remains widely deployed; Blackwell NVL72 racks carry most new frontier serving; Vera Rubin is ramping.
- Memory bandwidth and capacity, not peak FLOPs, usually decide decode speed and cost.
- Rack-scale NVLink domains are becoming the unit of deployment for large MoE models.

## What changed

- 2026-12: First version, written from study sessions on *Inference Engineering* (Kiely, 2026), chapter 3, with gaps filled in.

## Open questions

- How much of Rubin's quoted NVFP4 compute turns into delivered tokens per second once memory bandwidth is the limit?

## Resources

- Philip Kiely, *Inference Engineering* (Baseten Books, 2026), chapter 3 (B, P)
- NVIDIA, [*NVIDIA Hopper Architecture In-Depth*](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/) (P)
- NVIDIA, [*Hopper Tuning Guide*](https://docs.nvidia.com/cuda/archive/11.8.0/hopper-tuning-guide/index.html) (P)
- NVIDIA, [*Multi-Instance GPU*](https://www.nvidia.com/en-us/technologies/multi-instance-gpu/) (P)
- Hwu, Kirk & El Hajj, *Programming Massively Parallel Processors* (P)

## Check yourself

Try each one before opening the answer.

**1. If tensor cores do most of the math, why does a GPU also need CUDA cores?**

<details>
<summary>Answer</summary>

Tensor cores only do one operation: small matrix multiply-accumulate. Everything else in a model (activation functions, normalization, softmax's exponentials, applying quantization scales, sampling, address arithmetic) is not a matrix multiply, so general-purpose CUDA cores and special function units handle it. They do a small share of the arithmetic, but the model can't run without them.

</details>

**2. Why does an H200 speed up decode but not time to first token, compared with an H100?**

<details>
<summary>Answer</summary>

Same compute, faster and bigger memory. Time to first token comes from prefill, which is compute-bound, so it barely changes. Decode is memory-bound, so 4.8 TB/s instead of 3.35 TB/s means each step reads the weights sooner, and 141 GB instead of 80 GB fits bigger batches and longer KV caches, so throughput and users per GPU rise.

</details>

**3. Why can't you get FP4 speed on a Hopper GPU even if you store weights in 4 bits?**

<details>
<summary>Answer</summary>

Hopper's tensor cores have no FP4 circuits, so 4-bit weights must be converted to a supported format (FP8 or FP16) before multiplying. You save memory and bandwidth for storage, but the multiply itself runs at the higher-precision rate.

</details>
