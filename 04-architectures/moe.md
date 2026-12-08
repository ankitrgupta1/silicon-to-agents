---
id: architectures.moe
title: Mixture of Experts
layer: 04-architectures
pathways: [practitioner]
level: intermediate
prereqs: [architectures.transformer]
status: evolving
last_reviewed: 2026-12-07
review_every_days: 120
---

# Mixture of Experts

## TL;DR

A Mixture-of-Experts (MoE) layer replaces a transformer block's single MLP with many smaller MLPs ("experts") and a learned router that sends each token to just a few of them. Total parameters (knowledge) grow with the number of experts, while compute per token grows only with the number chosen. A trillion-parameter MoE model may do the math of a ~30B model per token. The catch: it saves compute, not memory, because every expert still has to be stored.

## Intuition

Picture a hospital with 256 specialist doctors and a receptionist. Each patient sees only the eight specialists that fit their problem. The hospital as a whole knows a great deal, but each visit stays quick.

In an MoE model the patients are **tokens**, not questions, and the choice is made **separately at every layer**. In one question, "sky" and "colour" can take entirely different routes, and the same token visits different experts in layer 1 and layer 2. The experts are not topic specialists like "maths" or "French"; what each one handles emerges in training and is usually a fuzzy pattern.

## How it works

### Inside one MoE layer

```text
x = x + attention(norm(x))            # shared: every token, same weights
scores = norm(x) @ W_router           # one score per expert, per token
top_k  = the k highest scores         # e.g. 8 of 256
w      = softmax(scores[top_k])       # mixing weights for the chosen experts
x = x + sum_j w_j * expert_j(norm(x)) # only the chosen experts run
```

- **Experts:** N feed-forward networks (usually SwiGLU MLPs) of **identical shape**, each with its own weights. Only the MLP is replaced; attention stays shared.
- **Router (gating network):** a single learned linear layer from the token's hidden state to N logits.
- **Top-k selection:** keep the k largest logits and softmax over them. Unchosen experts do no work for that token, which is what "sparse" means.
- **Shared experts:** some models add one or more experts that every token always uses, for common knowledge (e.g. [DeepSeekMoE](https://arxiv.org/abs/2401.06066)).
- **Dense early layers:** some models keep the first few layers as ordinary MLPs; [DeepSeek-V3](https://arxiv.org/abs/2412.19437) does this for its first three.

The structure (number of experts, their size, k, the router) is designed by engineers and written in code like any other layer. Only *what each expert becomes good at* emerges.

One-sentence version for interviews: *an MoE layer replaces the dense FFN with N expert FFNs and a learned top-k gating network, so each token activates only k experts, decoupling total parameter count from per-token compute.*

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart LR
  X["Token's hidden state"]:::neutral --> A["Shared attention<br/>same weights for every token"]:::compute
  A --> R{"Router<br/>one score per expert"}:::net
  R -- "top-k: weight 0.6" --> E3["Expert 3<br/>SwiGLU MLP"]:::compute
  R -- "top-k: weight 0.4" --> E6["Expert 6<br/>SwiGLU MLP"]:::compute
  R -. "not chosen: no compute" .-> E1["Expert 1"]:::idle
  R -.-> E2["Expert 2"]:::idle
  R -.-> E8["… Expert N"]:::idle
  SH["Shared expert<br/>(some models)"]:::cache
  A --> SH
  E3 --> S(("Σ")):::neutral
  E6 --> S
  SH --> S
  S --> N["Next layer<br/>routes afresh"]:::neutral
  classDef compute fill:#dbe7ff,stroke:#2f6feb,stroke-width:1px,rx:12,ry:12,color:#0b1f44
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef net fill:#ece2ff,stroke:#8250df,stroke-width:1px,rx:12,ry:12,color:#2a124f
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
  classDef idle fill:#f6f8fa,stroke:#c1c8cf,stroke-width:1px,rx:12,ry:12,color:#8c959f,stroke-dasharray:4 3
```

*One MoE layer. Every token goes through the same attention; the router then picks k experts for that token, and only those run. Every expert must still be stored.*

> **Try it:** [MoE routing and expert parallelism](https://ankitrgupta1.github.io/silicon-to-agents/widgets/moe-routing.html) — click words in "What is the colour of the sky?" to see which experts each one picks, change the layer to see it route afresh, and spread experts over GPUs to watch the load.

### How experts specialise

Everything is trained end to end with ordinary backpropagation, in one run, with every layer's router and experts updated together:

1. **Forward:** each token goes to its top-k experts; their outputs are summed, weighted by the router.
2. **Backward:** gradients flow only into the experts that token visited, scaled by its router weight. Unchosen experts get no update from it.
3. **The router learns too:** its scores multiply the expert outputs, so the gradient tells it whether giving an expert more weight would have reduced the loss.

The experts diverge because each one is updated only by the tokens it receives:

- **Random initialisation breaks the tie.** Identical starting weights would get identical updates forever.
- **A feedback loop amplifies differences.** An expert slightly better at some kind of token gets routed more of them and gets better still.
- **Load balancing prevents collapse.** Left alone, a few experts win early, get all the tokens, and the rest starve ("expert collapse"). The [Switch Transformer](https://arxiv.org/abs/2101.03961) adds an auxiliary loss, `N · Σᵢ fᵢ · Pᵢ`, where fᵢ is the fraction of tokens sent to expert i and Pᵢ its mean router probability; it is smallest when routing is even. This does not tell experts to learn different things; it forces them to *receive* different tokens, and that is what makes them specialise.
- **Auxiliary-loss-free balancing.** DeepSeek-V3 instead adds a per-expert bias to the routing scores, nudged down when an expert is overloaded and up when it is underused.

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart TB
  T["Token IDs"]:::neutral --> E["Embedding"]:::compute
  E --> D1
  subgraph DENSE["First few layers: dense (DeepSeek-V3: 3)"]
    D1["Attention → one MLP"]:::compute
  end
  D1 --> M1
  subgraph MOE["Remaining layers: MoE (DeepSeek-V3: 58)"]
    direction TB
    M1["Attention (shared)"]:::compute --> R1{"Router"}:::net --> X1["8 of 256 routed experts<br/>+ 1 shared expert"]:::compute
    X1 --> M2["Next layer: attention → router → experts …"]:::compute
  end
  M2 --> H["Output head"]:::compute --> NT["Next token"]:::neutral
  classDef compute fill:#dbe7ff,stroke:#2f6feb,stroke-width:1px,rx:12,ry:12,color:#0b1f44
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef net fill:#ece2ff,stroke:#8250df,stroke-width:1px,rx:12,ry:12,color:#2a124f
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
  classDef idle fill:#f6f8fa,stroke:#c1c8cf,stroke-width:1px,rx:12,ry:12,color:#8c959f,stroke-dasharray:4 3
  style DENSE fill:#f6f8fa,stroke:#d1d9e0,color:#59636e,rx:16,ry:16
  style MOE fill:#f6f8fa,stroke:#d1d9e0,color:#59636e,rx:16,ry:16
```

*A DeepSeek-V3-style MoE model end to end: a few dense layers, then many MoE layers, each with its own router and experts (layer counts from the DeepSeek-V3 report).*

### Following one request

"What is the colour of the sky?" is tokenized. In prefill all tokens enter layer 1 together, pass through shared attention, then the router picks experts **per token**: "sky" to one set, "colour" to another. Each token's chosen experts process it, and the results move to layer 2, which routes afresh, and so on, building the KV cache along the way. At the top the model predicts "The"; in decode each new token makes the same journey, routed to its own experts at every layer.

### Compute versus memory

- **Compute per token** scales with k (plus shared experts), not N.
- **Memory** must hold all N experts in every layer, because any token may need any of them.
- **Memory traffic** is partly saved for a single sequence (only chosen experts' weights are read), but a large batch touches nearly every expert, so decode reads most of the weights anyway.

This is why serving large MoE models leans on spreading experts across GPUs: see expert parallelism in [02 · Distributed](../02-distributed/distributed.md).

## Code

[`s2a.moe`](../src/s2a/moe.py): top-k routing, a NumPy MoE layer built from the same SwiGLU as [`s2a.transformer`](../src/s2a/transformer.py), the Switch load-balancing loss, and total versus active parameter counts. Tests check the layer against a manual sum of the chosen experts.

```python
import numpy as np
from s2a.moe import init_moe, moe_forward, moe_param_counts

params = init_moe(d_model=16, d_ff=32, n_experts=8)
out, chosen = moe_forward(np.random.randn(5, 16), params, k=2)
moe_param_counts(d_model=7168, d_ff=2048, n_experts=256, k=8, n_shared=1)
```

Interactive widget: [MoE routing and expert parallelism](https://ankitrgupta1.github.io/silicon-to-agents/widgets/moe-routing.html). Lab notebook: planned.

## Numbers that matter

| | DeepSeek-V3 ([report](https://arxiv.org/abs/2412.19437)) |
|---|---|
| Total parameters | 671B |
| Active per token | 37B |
| Routed experts per MoE layer | 256, with 8 chosen per token |
| Shared experts per MoE layer | 1 |

Per MoE layer, the expert weights in `s2a.moe.moe_param_counts` for that shape are about 28× larger in total than the ones a single token uses.

## Current consensus (as of 2026-12)

- Most large open-weight frontier models are MoE, with many fine-grained experts, a small k, and often a shared expert.
- Load balancing is essential; methods range from auxiliary losses to bias-based, loss-free schemes.
- MoE shifts serving bottlenecks from compute to memory capacity and GPU-to-GPU communication.

## What changed

- 2026-12: First version, written from study sessions on *Inference Engineering* (Kiely, 2026), which covers MoE only briefly, with the training mechanics filled in.
- 2026-12: Added diagrams and an interactive widget.
- 2026-12: Added an architecture diagram and restyled the diagrams.

## Open questions

- How interpretable are expert specialisations in today's fine-grained MoEs?
- How do routing choices interact with quantization and speculative decoding at serving time?

## Resources

- Shazeer et al., [*Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer*](https://arxiv.org/abs/1701.06538) (2017) (P)
- Lepikhin et al., [*GShard*](https://arxiv.org/abs/2006.16668) (2020) (P)
- Fedus, Zoph & Shazeer, [*Switch Transformers*](https://arxiv.org/abs/2101.03961) (2021) (P)
- Jiang et al., [*Mixtral of Experts*](https://arxiv.org/abs/2401.04088) (2024) (B, P)
- Dai et al., [*DeepSeekMoE*](https://arxiv.org/abs/2401.06066) (2024) (P)
- DeepSeek-AI, [*DeepSeek-V3 Technical Report*](https://arxiv.org/abs/2412.19437) (2024) (P)
- Philip Kiely, *Inference Engineering* (Baseten Books, 2026), sections 2.2.4 and 5.4.2 (B)

## Check yourself

Try each one before opening the answer.

**1. Is routing decided per question, per token, or per layer?**

<details>
<summary>Answer</summary>

Per token *and* per layer. Every layer has its own router and experts, and each token is routed independently at each layer. Two tokens in the same question can use different experts, and one token uses different experts at different layers.

</details>

**2. MoE saves what, exactly: compute, memory, or both?**

<details>
<summary>Answer</summary>

Mainly compute: each token runs only k experts. Memory capacity is not saved, since all experts must be stored because any token may need any of them. Memory traffic is saved for a single sequence, but a big batch touches nearly all experts, so most weights are read each step anyway.

</details>

**3. Why is a load-balancing mechanism needed, and how does it make experts specialise?**

<details>
<summary>Answer</summary>

Without it, a few experts that happen to do well early receive most tokens, improve further, and the rest starve (expert collapse). The balancing loss (or bias) pushes the router to spread tokens evenly. Since each expert learns only from the tokens it receives, being fed different tokens is what makes the experts end up different.

</details>
