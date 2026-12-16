# 00 · Hardware

The physical machines that do the math, and the limits (compute, memory bandwidth, interconnect, power) that shape every layer above.

## Topics

| Topic | What it covers | Status |
|---|---|---|
| [GPU architecture and generations](gpu-architecture.md) | SMs, tensor and CUDA cores, the memory hierarchy, Hopper to Rubin, why FP4 needs new silicon, instances and MIG, other accelerators, local inference | **draft** |
| Number formats | FP32, BF16, FP8, FP4 (NVFP4, MXFP4) and what each costs | planned |
| Current accelerators | NVIDIA, AMD Instinct, Google TPUs, Trainium, wafer-scale and inference chips | planned |
| [Memory (HBM)](hbm.md) | How HBM is built, where its bandwidth comes from, wide vs fast, scarcity, High Bandwidth Flash | **draft** |
| [Interconnects](interconnects.md) | NVLink/NVSwitch, InfiniBand vs Ethernet (RoCE, Ultra Ethernet), RDMA, credit-based flow control; PCIe, UALink and TPU ICI planned | **draft** |
| [Datacenter physics](datacenter-physics.md) | Power and liquid cooling, where the power comes from, tokens per watt, reliability at scale | **draft** |
| Hardware cards | Versioned, sourced spec sheets used by the calculators | planned |

## Start here

- Google DeepMind, *How to Scale Your Model* (online book) (P)
- Hwu, Kirk & El Hajj, *Programming Massively Parallel Processors* (P)
- Stanford CS336, lecture on GPUs and TPUs (P)
