# 01 · Systems

The software that turns hardware into fast tensor maths: kernels, compilers and profilers.

## Why this layer matters

The same model on the same GPU can run several times faster or slower depending on the code underneath. You will rarely write a kernel yourself, but you will choose engines, flags and compilers, and you will need to tell when the GPU is waiting for memory instead of working.

```mermaid
flowchart BT
  A["<b>02 · Distributed</b><br/>many GPUs"]:::neutral
  H["<b>01 · Systems</b><br/>kernels, fusion, compilers"]:::here
  B["<b>00 · Hardware</b><br/>cores and memory"]:::neutral
  H -- "gives: fast maths on one GPU" --> A
  B -- "gives: cores to fill, slow memory to avoid" --> H
  classDef here fill:#dbe7ff,stroke:#2f6feb,stroke-width:2px,rx:12,ry:12,color:#0b1f44
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
```

*Where Systems sits: what it takes from the layer below and gives to the layer above.*

## Read this

**[Kernels, fusion and compilers](kernels-and-compilers.md)**\
What actually runs on a GPU, and why does joining steps together help?

## You've got it when you can

- explain kernel fusion without using the word "kernel"
- say what `torch.compile` generates itself and what it leaves to library kernels
- describe what FlashAttention avoids writing to memory

## Not covered yet

| Topic | What it will cover | Status |
|---|---|---|
| CUDA programming in depth | Grids, blocks, threads, memory coalescing, occupancy (the basics are in [Kernels, fusion and compilers](kernels-and-compilers.md)) | planned |
| Writing a kernel | Matrix multiply and attention from scratch in Triton or CUDA | planned |
| Compiler internals | XLA, MLIR and what the graph looks like at each stage | planned |
| Profiling lab | Reading a real Nsight or PyTorch profiler trace | planned |
| AI-written kernels | Models that search for faster kernels, and how to benchmark them fairly | planned |

## Go deeper

- [GPU MODE lectures](https://github.com/gpu-mode/lectures): recorded talks with code on CUDA, Triton, FlashAttention and profiling
- [*How to Optimize a CUDA Matmul Kernel*](https://siboehm.com/articles/22/CUDA-MMM), Simon Boehm: one kernel improved step by step
- [Triton](https://triton-lang.org/) tutorials: the gentlest way to write your first kernel
