# 02 · Distributed

Training and serving models too big for one device: how the work and the memory are split across many GPUs.

## Why this layer matters

Large models don't fit on one GPU, so they are cut up. Every way of cutting trades memory for communication, and the right cut depends on which link the pieces must talk over. The same three cuts turn up in training and in serving.

```mermaid
flowchart BT
  A["<b>03 · Foundations</b><br/>the maths being split"]:::neutral
  H["<b>02 · Distributed</b><br/>parallelism, collectives"]:::here
  B["<b>01 · Systems</b><br/>kernels on each GPU"]:::neutral
  H -- "gives: room for models bigger than one GPU" --> A
  B -- "gives: each GPU's share of the work" --> H
  classDef here fill:#dbe7ff,stroke:#2f6feb,stroke-width:2px,rx:12,ry:12,color:#0b1f44
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
```

*Where Distributed sits: what it takes from the layer below and gives to the layer above.*

## Read this

**[Model parallelism for inference](parallelism.md)**\
How do you split one model across many GPUs? Try it: [MoE routing](https://ankitrgupta1.github.io/silicon-to-agents/widgets/moe-routing.html).

## You've got it when you can

- name the three ways to cut a model and what each one sends over the wire
- explain why the slowest GPU sets the pace in expert parallelism
- choose a layout for a model that needs 16 GPUs on two servers

## Not covered yet

| Topic | What it will cover | Status |
|---|---|---|
| Collectives | All-reduce, all-gather and all-to-all; NCCL; ring against tree | planned |
| Data and context parallelism | Copies of the model on different data; one long sequence split across GPUs | planned |
| ZeRO and FSDP | Sharding optimizer state, gradients and weights | planned |
| Training memory | Activation checkpointing, gradient accumulation, mixed precision | planned |
| Reliability at scale | Checkpointing and recovery (failure rates are in [Datacenter physics](../00-hardware/datacenter-physics.md)) | planned |
| RL infrastructure | Separating rollouts from learning, with inference engines in the loop | planned |

## Go deeper

- [*The Ultra-Scale Playbook*](https://huggingface.co/spaces/nanotron/ultrascale-playbook), Hugging Face: training on GPU clusters, with measurements
- [Megatron-LM](https://arxiv.org/abs/1909.08053) (2019): the tensor-parallel split most systems still use
