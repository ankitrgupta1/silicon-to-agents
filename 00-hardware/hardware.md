# 00 · Hardware

The physical machines that do the math, and the limits (compute, memory bandwidth, interconnect, power) that shape every layer above.

## Topics

| Topic | What it covers | Status |
|---|---|---|
| GPU architecture | SMs, warps, tensor cores, the memory hierarchy, arithmetic intensity | planned |
| Number formats | FP32, BF16, FP8, FP4 (NVFP4, MXFP4) and what each costs | planned |
| Current accelerators | NVIDIA, AMD Instinct, Google TPUs, Trainium, wafer-scale and inference chips | planned |
| Memory (HBM) | HBM generations, capacity vs bandwidth, offload tiers | planned |
| Interconnects | NVLink/NVSwitch, PCIe, InfiniBand vs Ethernet, UALink, TPU ICI | planned |
| [Datacenter physics](datacenter-physics.md) | Power and liquid cooling, where the power comes from, tokens per watt (cost per token and reliability planned) | **draft** |
| Hardware cards | Versioned, sourced spec sheets used by the calculators | planned |

## Start here

- Google DeepMind, *How to Scale Your Model* (online book) (P)
- Hwu, Kirk & El Hajj, *Programming Massively Parallel Processors* (P)
- Stanford CS336, lecture on GPUs and TPUs (P)
