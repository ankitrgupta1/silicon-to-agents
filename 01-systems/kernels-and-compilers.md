---
id: systems.kernels-and-compilers
title: Kernels, Fusion and Compilers
layer: 01-systems
pathways: [builder, practitioner]
level: intro
prereqs: [inference.fundamentals]
status: evolving
last_reviewed: 2026-12-07
review_every_days: 120
---

# Kernels, Fusion and Compilers

## TL;DR

A model runs on a GPU as a long chain of small programs called **kernels** (a matrix multiply, a normalization, attention). Most kernels are written once by experts in CUDA or Triton and reused through libraries. Because memory is the slow part, the big wins come from **fusing** kernels so data makes fewer trips to memory (FlashAttention is the famous case) and from cutting **launch overhead** with CUDA graphs. Frameworks (PyTorch) choose and run kernels; compilers (`torch.compile`, TensorRT, XLA) generate fused ones.

## Intuition

A kernel is one small job the GPU knows how to do, like "multiply these two grids of numbers" or "apply this function to every number". Processing a token is not one big program; it is a list of these jobs in order: multiply, add, normalise, attention, multiply again, through every layer.

Each job fetches its inputs from the storeroom (GPU memory) and puts its results back. Two jobs in a row mean two round trips. Fusing them into one job means one round trip for the same answer.

## How it works

### CUDA and kernel languages

**CUDA** is NVIDIA's platform for programming its GPUs, essentially C++ with GPU extensions. NVIDIA ships tuned kernels in libraries such as cuBLAS (matrix maths) and cuDNN. **[Triton](https://triton-lang.org/)**, originally from OpenAI, lets you write kernels in a Python-like language that compiles to GPU code; many new kernels are written in it. Most engineers never write kernels by hand: they use ones someone has already optimised.

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart TB
  subgraph GPU["H100 SXM GPU"]
    direction TB
    subgraph SMS["132 streaming multiprocessors (SMs)"]
      direction LR
      subgraph SM["Inside one SM"]
        direction TB
        TC["Tensor cores<br/>matrix multiply-accumulate"]:::compute
        CC["CUDA cores<br/>elementwise maths"]:::compute
        SFU["Special function units<br/>exp, etc."]:::compute
        RF["Registers · 64K × 32-bit"]:::cache
        SMEM["Shared memory / L1<br/>up to 228 KB"]:::cache
      end
      MORE["… 131 more SMs"]:::idle
    end
    L2["L2 cache · 50 MB · shared by all SMs"]:::cache
    HBM[("HBM3 · 80 GB · 3.35 TB/s<br/>weights and KV cache")]:::memory
  end
  SMS <--> L2 <--> HBM
  classDef compute fill:#dbe7ff,stroke:#2f6feb,stroke-width:1px,rx:12,ry:12,color:#0b1f44
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef net fill:#ece2ff,stroke:#8250df,stroke-width:1px,rx:12,ry:12,color:#2a124f
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
  classDef idle fill:#f6f8fa,stroke:#c1c8cf,stroke-width:1px,rx:12,ry:12,color:#8c959f,stroke-dasharray:4 3
  style GPU fill:#f6f8fa,stroke:#d1d9e0,color:#59636e,rx:16,ry:16
  style SMS fill:#f6f8fa,stroke:#d1d9e0,color:#59636e,rx:16,ry:16
  style SM fill:#f6f8fa,stroke:#d1d9e0,color:#59636e,rx:16,ry:16
```

*GPU architecture from fastest-and-smallest to slowest-and-biggest. Fast kernels keep tiles in registers and shared memory and make as few trips to HBM as possible. Figures for the H100 SXM from NVIDIA's Hopper architecture blog and tuning guide.*

### Kernel fusion

The book's example: multiply a vector by 2, then by 3.

- **Two kernels:** read, multiply by 2, write; read again, multiply by 3, write. Four memory trips.
- **One fused kernel:** read, multiply by 6, write. Two trips, same answer, half the traffic.

For memory-bound work, time follows bytes moved, so fusing k elementwise kernels cuts traffic about k times. **[FlashAttention](https://arxiv.org/abs/2205.14135)** fuses all of attention into one kernel that works in tiles held in fast on-chip memory, so the huge N × N score matrix is never written to GPU memory at all.

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart TB
  subgraph U["Two kernels · 4 memory trips"]
    direction LR
    m1[("HBM: x")]:::memory -- "read" --> k1["kernel ×2"]:::compute -- "write" --> m2[("HBM: tmp")]:::memory -- "read" --> k2["kernel ×3"]:::compute -- "write" --> m3[("HBM: y")]:::memory
  end
  subgraph F["One fused kernel · 2 memory trips"]
    direction LR
    f1[("HBM: x")]:::memory -- "read" --> fk["kernel ×2 then ×3<br/>intermediate stays on chip"]:::compute -- "write" --> f3[("HBM: y")]:::memory
  end
  U ~~~ F
  classDef compute fill:#dbe7ff,stroke:#2f6feb,stroke-width:1px,rx:12,ry:12,color:#0b1f44
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef net fill:#ece2ff,stroke:#8250df,stroke-width:1px,rx:12,ry:12,color:#2a124f
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
  classDef idle fill:#f6f8fa,stroke:#c1c8cf,stroke-width:1px,rx:12,ry:12,color:#8c959f,stroke-dasharray:4 3
  style U fill:#f6f8fa,stroke:#d1d9e0,color:#59636e,rx:16,ry:16
  style F fill:#f6f8fa,stroke:#d1d9e0,color:#59636e,rx:16,ry:16
```

*Kernel fusion: the same answer with half the memory traffic. FlashAttention applies the same idea to all of attention.*

### Frameworks: PyTorch

**PyTorch** is where the model is written. In normal ("eager") mode, each operation you write calls a matching, already-compiled kernel as it runs; PyTorch is the conductor choosing kernels, not translating your code into new ones. **[`torch.compile`](https://docs.pytorch.org/docs/stable/torch.compiler.html)** is the exception: it captures the whole model, fuses operations, and generates new kernels (usually in Triton), while still calling library kernels for big matrix multiplications ([PyTorch 2 paper](https://doi.org/10.1145/3620665.3640366)).

Released models are usually shared as **safetensors** files on Hugging Face and loaded with the **Transformers** library, which is great for trying a model but too slow for serving many users. That gap is what [inference engines](../06-inference/inference.md) fill.

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart LR
  M["Model code<br/>PyTorch"]:::neutral --> E["Eager mode<br/>each op calls a ready-made kernel"]:::compute
  M --> TC["torch.compile<br/>captures the graph, fuses ops"]:::compute
  M --> TRT["Export (often ONNX) → TensorRT<br/>engine built for one GPU and setup"]:::compute
  E --> LIB["Library kernels<br/>cuBLAS · cuDNN · FlashAttention"]:::neutral
  TC --> GEN["Generated Triton kernels<br/>+ library kernels for big matmuls"]:::neutral
  TRT --> OPT["Fused, tuned kernels<br/>fixed shapes and precision"]:::neutral
  LIB --> G["GPU · launched one by one,<br/>or replayed as a CUDA graph"]:::memory
  GEN --> G
  OPT --> G
  classDef compute fill:#dbe7ff,stroke:#2f6feb,stroke-width:1px,rx:12,ry:12,color:#0b1f44
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef net fill:#ece2ff,stroke:#8250df,stroke-width:1px,rx:12,ry:12,color:#2a124f
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
  classDef idle fill:#f6f8fa,stroke:#c1c8cf,stroke-width:1px,rx:12,ry:12,color:#8c959f,stroke-dasharray:4 3
```

*Three routes from model code to GPU kernels: flexible eager mode, compiled fusions, and rigid but fast ahead-of-time engines.*

### Ahead-of-time compilers: TensorRT and ONNX

**[TensorRT](https://developer.nvidia.com/tensorrt)** is NVIDIA's compiler. It takes a finished model (often exported to the standard **ONNX** format first) and builds an engine optimised for one specific GPU and configuration, with fused kernels and the fastest settings. It is faster than plain PyTorch but more rigid: change the GPU or key settings and you rebuild. TensorRT-LLM builds on it for language models.

### CUDA graphs

Each kernel launch from the CPU costs a few microseconds. A decode step can launch thousands of tiny kernels, and since each runs very briefly, launch overhead can be a big share of the step. A **[CUDA graph](https://developer.nvidia.com/blog/cuda-graphs/)** records the whole sequence once and replays it with a single launch. Serving engines capture graphs for common batch sizes at startup; this is part of the warm-up you see when vLLM starts.

### Beyond NVIDIA

- **AMD** GPUs (Instinct MI300 series and later) are programmed through **ROCm**, AMD's counterpart to CUDA, with HIP as its CUDA-like language. vLLM and SGLang run on ROCm, and Triton kernels can target both vendors. The gap has been software maturity: fewer tuned kernels and later support for new models.
- **Google TPUs** are AI-specific chips programmed through frameworks such as **JAX**, compiled by **XLA** rather than with hand-picked kernels. Google serves Gemini on them, and vLLM has a TPU backend.
- **The lock-in:** a great deal of AI software assumes CUDA, which makes switching away from NVIDIA costly and is a big part of its lead.

### Profiling

To find out why something is slow, profilers such as NVIDIA Nsight Systems and Nsight Compute, or the PyTorch profiler, show which kernels take the time and whether they are compute- or memory-bound (compare against the [roofline](../06-inference/inference.md)).

## Code

[`s2a.fusion`](../src/s2a/fusion.py): runs a chain of operations unfused and fused and counts memory traffic (the ×2, ×3 example is a test), plus traffic and launch-overhead estimates with and without CUDA graphs.

```python
import numpy as np
from s2a.fusion import run_unfused, run_fused, launch_overhead_seconds

ops = [lambda v: v * 2, lambda v: v * 3]
run_unfused(np.array([1.0, 2.0, 3.0]), ops)   # ([6, 12, 18], 12 values moved)
run_fused(np.array([1.0, 2.0, 3.0]), ops)     # ([6, 12, 18], 6 values moved)
launch_overhead_seconds(2000)                 # 0.01 s of launches per step
launch_overhead_seconds(2000, graphs=True)    # one launch
```

Lab notebook: planned.

## Numbers that matter

| Quantity | Value |
|---|---|
| Traffic saved by fusing k elementwise kernels | about k× |
| Launch overhead, 2,000 kernels at ~5 µs each | ~10 ms per step, comparable to a whole decode step |
| With a CUDA graph | one launch |

## Current consensus (as of 2026-12)

- Serving stacks combine library kernels (cuBLAS, CUTLASS), hand-written attention and MoE kernels (FlashAttention, FlashInfer), compiler-generated fusions (`torch.compile`) and CUDA graphs.
- Triton is the most common way new kernels are written outside NVIDIA, and it helps portability to AMD.
- Hardware choice is increasingly about software support as much as raw specs.

## What changed

- 2026-12: First version, written from study sessions on *Inference Engineering* (Kiely, 2026), chapter 4, with CUDA graphs, ROCm and TPUs added.
- 2026-12: Added diagrams.
- 2026-12: Added an architecture diagram and restyled the diagrams.

## Open questions

- How far will AI-written kernels and newer DSLs reduce CUDA lock-in?

## Resources

- Philip Kiely, *Inference Engineering* (Baseten Books, 2026), sections 4.1–4.2 (B, P)
- Dao et al., [*FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*](https://arxiv.org/abs/2205.14135) (2022) (P)
- Tillet, Kung & Cox, [*Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations*](https://doi.org/10.1145/3315508.3329973) (2019) (P)
- Ansel et al., [*PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation*](https://doi.org/10.1145/3620665.3640366) (2024) (P)
- NVIDIA, [*Getting Started with CUDA Graphs*](https://developer.nvidia.com/blog/cuda-graphs/) (P)
- NVIDIA, [*NVIDIA Hopper Architecture In-Depth*](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/) and [*Hopper Tuning Guide*](https://docs.nvidia.com/cuda/archive/11.8.0/hopper-tuning-guide/index.html) (H100 SM count, 50 MB L2, 228 KB shared memory per SM; checked 2026-12) (P)

## Check yourself

Try each one before opening the answer.

**1. Why does fusing two elementwise kernels speed things up even though the math is the same?**

<details>
<summary>Answer</summary>

Each kernel reads its input from GPU memory and writes its output back. Two kernels mean two round trips; one fused kernel keeps the intermediate result on chip and makes a single round trip. For memory-bound work, time follows bytes moved, so halving the traffic roughly halves the time.

</details>

**2. Does PyTorch turn your model code into new CUDA kernels?**

<details>
<summary>Answer</summary>

Normally no: in eager mode each operation calls a ready-made, already-compiled kernel (for example from cuBLAS). With `torch.compile`, PyTorch captures the model, fuses operations and generates new kernels (usually Triton), while still using library kernels for large matrix multiplications.

</details>

**3. What problem do CUDA graphs solve, and why does it matter most in decode?**

<details>
<summary>Answer</summary>

Every kernel launch costs a few microseconds of CPU time. Decode steps run thousands of very short kernels, so launches can take a large share of the step. A CUDA graph records the sequence once and replays it with one launch, removing most of that overhead.

</details>
