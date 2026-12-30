# 05 · Training

How a model gets its abilities: data, pretraining, and the training that comes after it.

## Why this layer matters

Training is one short loop repeated a very large number of times. The tiny version linked below runs on a laptop and uses the same steps as a frontier run. What changes at scale is the data, the number of machines, and what happens after pretraining. This is the thinnest layer here so far: one page is written.

```mermaid
flowchart BT
  A["<b>06 · Inference</b><br/>running the weights"]:::neutral
  H["<b>05 · Training</b><br/>loop, data, post-training"]:::here
  B["<b>04 · Architectures</b><br/>the design"]:::neutral
  H -- "gives: trained weights" --> A
  B -- "gives: empty weights to fill" --> H
  classDef here fill:#dbe7ff,stroke:#2f6feb,stroke-width:2px,rx:12,ry:12,color:#0b1f44
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
```

*Where Training sits: what it takes from the layer below and gives to the layer above.*

## Read this

**[Train a tiny GPT](tiny-gpt.md)**\
What happens in one training step? Try it: [lab](../labs/tiny-gpt.ipynb).

## You've got it when you can

- write the training loop from memory in five lines
- explain what a gap between training loss and held-out loss tells you
- say why sampling from a trained model needs no gradients

## Not covered yet

| Topic | What it will cover | Status |
|---|---|---|
| Data | Web crawls, deduplication, quality filtering, synthetic data | planned |
| Pretraining and scaling laws | Chinchilla, over-training, learning-rate schedules, stability | planned |
| Post-training | SFT, chat templates, LoRA and QLoRA, preference optimization (LoRA's maths is in [Linear algebra](../prereqs/linear-algebra.md)) | planned |
| RL for reasoning | Verifiable rewards, GRPO, reward hacking | planned |
| Test-time compute | Chain of thought, best-of-N, thinking budgets | planned |
| Distillation and merging | Teaching small models from large ones; combining models | planned |
| Alignment and interpretability | Constitutional approaches, refusals, probing, sparse autoencoders | planned |

## Go deeper

- [*RLHF Book*](https://rlhfbook.com/), Nathan Lambert: post-training, free online
- [*Build a Reasoning Model (From Scratch)*](https://github.com/rasbt/reasoning-from-scratch), Sebastian Raschka: reinforcement learning for reasoning, in code
- [DeepSeek-R1](https://arxiv.org/abs/2501.12948) (2025) and [DeepSeekMath](https://arxiv.org/abs/2402.03300) (2024, introduces GRPO)
