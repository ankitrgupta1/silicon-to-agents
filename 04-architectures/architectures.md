# 04 · Architectures

How the parts are arranged into a model, and the variations on the standard transformer.

## Why this layer matters

Open models look different on paper but are mostly one block repeated dozens of times. The differences sit in two places: how attention saves memory, and whether each token uses all of the weights or only some. Those two choices decide how the model will behave when you serve it.

```mermaid
flowchart BT
  A["<b>05 · Training</b><br/>fitting the weights"]:::neutral
  H["<b>04 · Architectures</b><br/>blocks, experts, efficient attention"]:::here
  B["<b>03 · Foundations</b><br/>attention, embeddings"]:::neutral
  H -- "gives: a design with empty weights" --> A
  B -- "gives: the parts to arrange" --> H
  classDef here fill:#dbe7ff,stroke:#2f6feb,stroke-width:2px,rx:12,ry:12,color:#0b1f44
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
```

*Where Architectures sits: what it takes from the layer below and gives to the layer above.*

## Read in this order

1. **[The transformer block](transformer.md)**\
   What are the repeated blocks made of, and where do the parameters live? Try it: [lab](../labs/transformer-block.ipynb).
2. **[Mixture of experts](moe.md)**\
   How can a model be huge but cheap to run? Try it: [MoE routing](https://ankitrgupta1.github.io/silicon-to-agents/widgets/moe-routing.html).
3. **[Efficient attention](efficient-attention.md)**\
   What do you give up to make long context affordable? Try it: [efficient attention](https://ankitrgupta1.github.io/silicon-to-agents/widgets/efficient-attention.html).

## You've got it when you can

- read a model's config file and say which attention it uses and whether it's an MoE
- explain the difference between total and active parameters
- say when a sliding window would hurt you

## Not covered yet

| Topic | What it will cover | Status |
|---|---|---|
| State-space models | Mamba, RWKV and other recurrent designs in depth (linear attention and hybrids are in [Efficient attention](efficient-attention.md)) | planned |
| Other directions | Diffusion language models, recurrent depth, byte-level models | planned |
| Multimodal models | Native multimodal designs (how vision and speech are served is in [Other modalities](../06-inference/other-modalities.md)) | planned |

## Go deeper

- [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762) (2017): the original paper, still short and readable
- [*The Big LLM Architecture Comparison*](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison), Sebastian Raschka: recent open models side by side
