---
id: inference.cost-and-product
title: Inference Cost and Product Decisions
layer: 06-inference
pathways: [builder, practitioner]
level: intro
prereqs: [inference.fundamentals]
status: evolving
last_reviewed: 2026-12-14
review_every_days: 90
---

# Inference Cost and Product Decisions

## TL;DR

Your product decides your inference setup, not the other way round. Start on an API; move to your own models when volume, latency, reliability or specialisation make it worth it. Compare hardware by **cost per million tokens**, which depends as much on keeping GPUs busy as on the GPU itself. Choose models with your own evals, then shrink them with fine-tuning or distillation. Measure what users feel: p50 and p99, end to end.

## Intuition

A GPU is like a taxi you rent by the hour. A faster, pricier taxi carries more passengers per hour and can be cheaper per passenger, but only if it's full. An empty taxi costs the same and carries no one.

## How it works

### When to run your own models (book section 1.1)

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart TB
  Q1{"Is the product proven<br/>and traffic steady?"}:::net -- "not yet" --> API["Use an API<br/>pay per token, top models,<br/>nothing to run"]:::cache
  Q1 -- "yes" --> Q2{"Does volume make<br/>self-hosting cheaper?"}:::net
  Q2 -- "no" --> API
  Q2 -- "yes" --> OWN
  Q1 -- "need special latency,<br/>uptime or data control" --> OWN["Run your own models<br/>open weights on your GPUs<br/>or a dedicated deployment"]:::compute
  OWN --> SPEC["Specialise<br/>fine-tune or distill a smaller model<br/>for your exact task"]:::compute
  classDef compute fill:#dbe7ff,stroke:#2f6feb,stroke-width:1px,rx:12,ry:12,color:#0b1f44
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef net fill:#ece2ff,stroke:#8250df,stroke-width:1px,rx:12,ry:12,color:#2a124f
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
  classDef idle fill:#f6f8fa,stroke:#c1c8cf,stroke-width:1px,rx:12,ry:12,color:#8c959f,stroke-dasharray:4 3
```

*When to move from an API to running your own models: cost at volume, latency, reliability and specialisation.*

An API is almost always the right start: pay per token, nothing to manage, top models. *Inference Engineering* (Kiely, 2026) gives three reasons to run your own as you grow (its preface makes the case strongly, so read it as a vendor's view): **cost** at high volume, **latency** you can tune (a real-time voice agent, say), and **reliability** you control. **Specialisation** adds a fourth: an open model fine-tuned on your exact task can beat a bigger general model at that one job.

### Know your app (section 1.2)

- **AI-native or not:** if the product *is* the AI (a coding assistant), inference quality and speed are the whole experience.
- **Online or offline:** a person waiting (latency matters) versus background jobs like overnight document processing (cheapest tokens win).
- **Consumer or business:** consumer traffic is huge and spiky, so you need fast scaling; business customers care more about reliability, security and contracts.

### Choosing a model (section 1.3)

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart LR
  B["Prove it works with<br/>the biggest, smartest model"]:::neutral --> E["Build evals from<br/>your real use cases"]:::net --> S{"Smaller model<br/>good enough?"}:::net
  S -- "yes" --> SH["Ship the smaller model"]:::cache
  S -- "close" --> FT["Fine-tune it on<br/>your examples"]:::compute --> E
  S -- "no" --> DI["Distill: train a small model<br/>on the big model's answers"]:::compute --> E
  classDef compute fill:#dbe7ff,stroke:#2f6feb,stroke-width:1px,rx:12,ry:12,color:#0b1f44
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef net fill:#ece2ff,stroke:#8250df,stroke-width:1px,rx:12,ry:12,color:#2a124f
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
  classDef idle fill:#f6f8fa,stroke:#c1c8cf,stroke-width:1px,rx:12,ry:12,color:#8c959f,stroke-dasharray:4 3
```

*The usual model-selection path: start big, measure with your own evals, then shrink with fine-tuning or distillation while the evals still pass.*

- **Evaluation:** public benchmarks are a starting point, not an answer. Build tests from your own real use cases and score models on those.
- **Fine-tuning:** train an open model further on your examples so it gets very good at your task.
- **Distillation:** train a small model to imitate a big one's outputs ([Hinton et al., 2015](https://arxiv.org/abs/1503.02531)), keeping most of the quality for your task at a fraction of the cost and latency.

### Cost per token

$$
\text{cost per million tokens} = \frac{\text{price per hour}}{\text{millions of tokens served per hour} \times \text{utilization}}
$$

Example from our session (illustrative prices): GPU A at $2/h serving 2M tokens/h costs $1.00 per million; GPU B at $4/h serving 6M tokens/h costs about $0.67. The pricier GPU is cheaper per token, *if both are kept busy*. At 25% utilization GPU B costs about $2.67 per million and the busy cheaper card wins.

> **Try it:** [Cost per token calculator](https://ankitrgupta1.github.io/silicon-to-agents/widgets/cost-per-token.html) — drag price, speed and utilization for two GPUs and see where the cheaper card wins, then compare self-hosting with an API price.

**When an older, cheaper GPU wins:** small models that don't need the extra speed; low traffic that can't fill big batches; offline jobs where speed doesn't matter; and availability, since the newest GPUs often need long contracts while older ones rent by the hour.

**API versus self-hosting:** reserved GPUs cost the same every hour. Their monthly cost divided by the API's price per token gives the break-even volume; below it the API is cheaper, above it (and within your capacity) self-hosting is.

### Keeping GPUs busy

- **Batching:** continuous batching packs as many users as possible into each step.
- **Autoscaling:** add GPUs when busy, release them when quiet; cold starts (minutes to load a big model) are the catch.
- **Background work:** fill spare capacity with jobs that can wait, which is why batch APIs are cheaper.
- **Sharing:** several small models per GPU (MIG or side by side).
- **Routing:** spread load evenly, balanced against cache-aware routing.

At hyperscaler scale they never get every GPU fully busy, but pooling helps: one shared scheduler across teams (Google's is Borg, [Verma et al., 2015](https://research.google/pubs/large-scale-cluster-management-at-google-with-borg/)), training and experiments that soak up spare capacity when user traffic dips, routing traffic to regions where it's quieter, selling spare capacity as cheap interruptible "spot" GPUs, and long reservations by large customers.

### Measuring latency (section 1.4)

Report **percentiles**, not averages: p50 is the typical request, p99 the slowest 1 in 100, which is what your unhappiest users feel. And measure **end to end**, because users feel more than the model:

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart LR
  U["User hits send"]:::neutral --> NW["Network<br/>to the server"]:::neutral --> QU["Queue<br/>waiting for a slot"]:::memory --> PF["Prefill<br/>→ first token"]:::compute --> DC["Decode<br/>streams the reply"]:::memory
  DC --> TL{"Agent?<br/>calls a tool"}:::net
  TL -- "yes: run tool,<br/>then call the model again" --> PF
  TL -- "no" --> DONE["User sees the<br/>finished answer"]:::neutral
  classDef compute fill:#dbe7ff,stroke:#2f6feb,stroke-width:1px,rx:12,ry:12,color:#0b1f44
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef net fill:#ece2ff,stroke:#8250df,stroke-width:1px,rx:12,ry:12,color:#2a124f
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
  classDef idle fill:#f6f8fa,stroke:#c1c8cf,stroke-width:1px,rx:12,ry:12,color:#8c959f,stroke-dasharray:4 3
```

*End-to-end latency is everything the user waits for: network, queueing, prefill, decode and, in an agent, every tool call and extra model call in the loop.*

A fast model can still feel slow if queueing, network or a chain of agent steps adds up.

## Code

[`s2a.economics`](../src/s2a/economics.py): cost per million tokens with utilization, picking the cheaper option, API versus self-hosting break-even, end-to-end and agent latency.

```python
from s2a.economics import cost_per_million, breakeven_tokens_per_month, agent_latency

cost_per_million(4, 6e6)                  # ~$0.67 when fully busy
cost_per_million(4, 6e6, utilization=.25) # ~$2.67 when mostly idle
breakeven_tokens_per_month(8, 2, 1.0)     # 11.68B tokens/month for 8 GPUs at $2/h vs $1/M API
agent_latency(5, ttft=0.5, output_tokens=200, tokens_per_s=100, tool_seconds=1.0)  # 16.5 s
```

## Numbers that matter

| Situation | Cost per million tokens |
|---|---|
| $2/h GPU, 2M tokens/h, fully busy | $1.00 |
| $4/h GPU, 6M tokens/h, fully busy | ~$0.67 |
| Same $4/h GPU, 25% busy | ~$2.67 |

## Current consensus (as of 2026-12)

- Teams prototype on frontier APIs and move high-volume, well-defined workloads to smaller open or distilled models.
- Cost per token, not GPU list price, is the comparison that matters; vendors now market it directly.
- Tail latency and end-to-end agent latency matter more than single-call speed for user experience.

## What changed

- 2026-12: First version, written from study sessions on *Inference Engineering* (Kiely, 2026), chapter 1, with cost per token and utilization at scale added.

## Open questions

- How should agent products budget end-to-end latency across many model and tool calls?

## Resources

- Philip Kiely, *Inference Engineering* (Baseten Books, 2026), preface and chapter 1 (B, P)
- Hinton, Vinyals & Dean, [*Distilling the Knowledge in a Neural Network*](https://arxiv.org/abs/1503.02531) (2015) (P)
- Verma et al., [*Large-scale cluster management at Google with Borg*](https://research.google/pubs/large-scale-cluster-management-at-google-with-borg/) (EuroSys 2015) (P)

## Check yourself

Try each one before opening the answer.

**1. A $2/h GPU serves 2M tokens an hour; a $4/h GPU serves 6M. Which is cheaper per token, and what's the catch?**

<details>
<summary>Answer</summary>

The $4/h GPU: about $0.67 per million versus $1.00. The catch is utilization: you pay for every hour, busy or idle, so if the faster GPU sits mostly idle its cost per token rises sharply (about $2.67 at 25% busy) and the cheaper, busier card wins.

</details>

**2. Name three reasons to move from an API to running your own models.**

<details>
<summary>Answer</summary>

Cost at high volume, latency you can tune, and reliability you control; plus specialisation, since a fine-tuned open model can beat a bigger general model on your one task. Below the break-even volume, or before the product is proven, an API is usually better.

</details>

**3. Why report p99 and end-to-end latency rather than the model's average speed?**

<details>
<summary>Answer</summary>

Averages hide the slow tail; p99 is what your unhappiest 1 in 100 users experience, which at scale is many people. And users feel the whole pipeline (network, queueing, prefill, decode, plus every tool and model call in an agent loop), so a fast model can still feel slow.

</details>
