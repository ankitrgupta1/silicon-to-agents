# 00 · Hardware

The machines that do the maths, and the limits (compute, memory bandwidth, network, power) that shape every layer above.

## Why this layer matters

Most of the clever ideas higher up exist because of a hardware limit. Quantization, batching and the KV cache all make sense once you know that a GPU can do maths far faster than it can fetch the numbers to do it on. Learn the limits here and the rest of the stack stops looking like a list of tricks.

```mermaid
flowchart BT
  A["<b>01 · Systems</b><br/>kernels and compilers"]:::neutral
  H["<b>00 · Hardware</b><br/>chips, memory, links, power"]:::here
  H -- "gives: compute, bandwidth, capacity" --> A
  classDef here fill:#dbe7ff,stroke:#2f6feb,stroke-width:2px,rx:12,ry:12,color:#0b1f44
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
```

*Hardware is where the climb starts: this is what it gives to the layers above.*

## Read in this order

1. **[GPU architecture and generations](gpu-architecture.md)**\
   What is inside a GPU, and what changed each generation?
2. **[High bandwidth memory (HBM)](hbm.md)**\
   Why is GPU memory fast, and why is it scarce?
3. **[Interconnects](interconnects.md)**\
   How do GPUs talk to each other, and why does distance cost so much?
4. **[Datacenter physics](datacenter-physics.md)**\
   Why has power become a limit on AI?

## You've got it when you can

- explain why decode speed follows memory bandwidth and not compute
- say why tensor parallelism stays inside a server but pipeline parallelism can cross servers
- read a GPU spec sheet and pick out the two numbers that matter for your workload

## Not covered yet

| Topic | What it will cover | Status |
|---|---|---|
| Number formats | FP32, BF16, FP8 and FP4 side by side (what they mean for inference is in [Quantization](../06-inference/quantization.md)) | planned |
| Current accelerators | AMD Instinct, Google TPUs, Trainium and wafer-scale chips in depth (a short tour is in [GPU architecture](gpu-architecture.md)) | planned |
| Other links | PCIe, UALink and the TPU interconnect | planned |
| Hardware cards | Versioned, sourced spec sheets that the calculators can read | planned |

## Go deeper

- [*How to Scale Your Model*](https://jax-ml.github.io/scaling-book/), Google DeepMind: how to reason from chip limits to model speed; the best single read for this layer
- *Programming Massively Parallel Processors*, Hwu, Kirk and El Hajj: the standard textbook on GPU programming
