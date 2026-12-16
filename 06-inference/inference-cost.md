---
id: inference.cost-and-product
title: Inference Cost and Product Decisions
layer: 06-inference
pathways: [builder, practitioner]
level: intro
prereqs: [inference.fundamentals]
status: evolving
last_reviewed: 2026-12-15
review_every_days: 90
---

# Inference Cost and Product Decisions

## TL;DR

Your product decides your inference setup, not the other way round. Start on an API; move to your own models when volume, latency, reliability or specialisation make it worth it. Compare hardware by **cost per million tokens**, which depends as much on keeping GPUs busy as on the GPU itself. Choose models with your own evals, then shrink them with fine-tuning or distillation. Measure what users feel: p50 and p99, end to end, against an SLO, and count goodput (requests that met it), not just throughput.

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

#### Building a small eval set

You don't need thousands of tests to start. Collect **50 to 100 real examples** from your users: the common cases, plus the tricky ones and the ones that went wrong. For each, write down what a good answer looks like. Then run every change through the same set (a new model, quantization, a new prompt, a distilled student) and compare scores. This is how you'd catch FP4 quietly hurting quality on *your* task when public benchmarks look fine.

Worked example from our session, an ambient clinical-note app (it listens to a doctor's visit and writes the note):

- **Accuracy:** every fact in the note (a drug, a dose, a symptom) must appear in the conversation. Nothing made up.
- **Completeness:** nothing important is dropped, such as an allergy or the follow-up plan.
- **Format:** the note follows the structure clinicians expect, for example history, exam, assessment and plan.
- **Test set:** real or realistic recordings with the hard cases (crosstalk, accents, people correcting themselves, medical jargon), each with an ideal note written or approved by a clinician.

### Cost per token

$$
\text{cost per million tokens} = \frac{\text{price per hour}}{\text{millions of tokens served per hour} \times \text{utilization}}
$$

Example from our session (illustrative prices): GPU A at $2/h serving 2M tokens/h costs $1.00 per million; GPU B at $4/h serving 6M tokens/h costs about $0.67. The pricier GPU is cheaper per token, *if both are kept busy*. At 25% utilization GPU B costs about $2.67 per million and the busy cheaper card wins.

> **Try it:** [Cost per token calculator](https://ankitrgupta1.github.io/silicon-to-agents/widgets/cost-per-token.html) — drag price, speed and utilization for two GPUs and see where the cheaper card wins, then compare self-hosting with an API price.

**When an older, cheaper GPU wins:** small models that don't need the extra speed; low traffic that can't fill big batches; offline jobs where speed doesn't matter; and availability, since the newest GPUs often need long contracts while older ones rent by the hour.

**API versus self-hosting:** reserved GPUs cost the same every hour. Their monthly cost divided by the API's price per token gives the break-even volume; below it the API is cheaper, above it (and within your capacity) self-hosting is.

### Pricing models

| How you pay | Good for | The catch |
|---|---|---|
| **Per token (API)** | Starting out, spiky or low traffic | Highest price per token at volume |
| **Per GPU-hour, on demand** | Growing traffic you can mostly keep busy | You pay for idle hours; the newest GPUs may not be available |
| **Reserved capacity** (a year or more) | Steady, predictable traffic | Lowest rate, but you pay whether you use it or not |

The usual path is API first, on-demand GPUs as traffic grows, and reserved capacity once traffic is steady enough to keep it busy. Many teams mix them: reserved for the base load, on demand or an API for the peaks.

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

### SLOs, error budgets and goodput

A **service level objective (SLO)** turns "be fast" into a number you can measure and alert on, for example *99% of requests get their first token within 500 ms*. That is a p99 target on time to first token, so it ties straight back to percentiles. The **error budget** is what's left over: one minus the target ([Google SRE book](https://sre.google/sre-book/embracing-risk/)). A 99% target over a million requests allows 10,000 misses. While you're within the budget you can ship changes freely; once it's spent, you slow down and fix reliability first ([SRE best practices](https://sre.google/sre-book/service-best-practices/)).

**Goodput** counts only the work that met the SLO. Throughput counts every token or request served. The term comes from networking, where it means useful data delivered, without retries and overhead. In LLM serving, [DistServe (Zhong et al., OSDI 2024)](https://arxiv.org/abs/2401.09670) defines per-GPU goodput as the highest request rate a GPU can serve while still meeting the SLO attainment goal (say 90%), and argues it is what really sets cost per query.

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart LR
  B["Bigger batches"]:::compute --> T["Throughput rises<br/>more tokens per second"]:::compute
  B --> L["Each request waits longer<br/>p99 latency rises"]:::memory
  L --> M{"Past the SLO?"}:::net
  M -- "no" --> G1["Goodput rises<br/>with throughput"]:::cache
  M -- "yes" --> G2["Goodput falls<br/>requests miss the target"]:::idle
  classDef compute fill:#dbe7ff,stroke:#2f6feb,stroke-width:1px,rx:12,ry:12,color:#0b1f44
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef net fill:#ece2ff,stroke:#8250df,stroke-width:1px,rx:12,ry:12,color:#2a124f
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
  classDef idle fill:#f6f8fa,stroke:#c1c8cf,stroke-width:1px,rx:12,ry:12,color:#8c959f,stroke-dasharray:4 3
```

*Why goodput stops you over-batching: throughput keeps climbing with batch size, but once requests start missing the SLO, goodput turns down.*

Goodput isn't specific to LLMs: any system with a target (API calls, video streams, batch jobs) can count only the work that met it.

## Code

[`s2a.economics`](../src/s2a/economics.py): cost per million tokens with utilization, picking the cheaper option, API versus self-hosting break-even, end-to-end and agent latency, and error budgets, SLO attainment and goodput.

```python
from s2a.economics import cost_per_million, breakeven_tokens_per_month, agent_latency

cost_per_million(4, 6e6)                  # ~$0.67 when fully busy
cost_per_million(4, 6e6, utilization=.25) # ~$2.67 when mostly idle
breakeven_tokens_per_month(8, 2, 1.0)     # 11.68B tokens/month for 8 GPUs at $2/h vs $1/M API
agent_latency(5, ttft=0.5, output_tokens=200, tokens_per_s=100, tool_seconds=1.0)  # 16.5 s

from s2a.economics import error_budget, goodput
error_budget(0.99, 1_000_000)             # 10,000 requests may miss the SLO
goodput([0.2, 0.4, 0.6, 0.9], threshold=0.5, seconds=1)  # 2 req/s good, though 4 req/s served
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
- 2026-12: Added the chapter 1 gaps: SLOs, error budgets and goodput; building a small eval set (with a clinical-note example); and pricing models.

## Open questions

- How should agent products budget end-to-end latency across many model and tool calls?

## Resources

- Philip Kiely, *Inference Engineering* (Baseten Books, 2026), preface and chapter 1 (B, P)
- Hinton, Vinyals & Dean, [*Distilling the Knowledge in a Neural Network*](https://arxiv.org/abs/1503.02531) (2015) (P)
- Beyer et al. (eds.), [*Site Reliability Engineering*](https://sre.google/sre-book/embracing-risk/), chapters 3 and 4 on error budgets and SLOs (Google, 2016) (B, P)
- Zhong et al., [*DistServe*](https://arxiv.org/abs/2401.09670), which defines goodput for LLM serving (OSDI 2024) (P)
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

**4. Your SLO is "99% of requests get a first token within 500 ms". Over a million requests, what's the error budget, and what do you do when it runs out?**

<details>
<summary>Answer</summary>

1% of requests, so 10,000 may miss the target. While you're inside the budget you can keep shipping changes. Once it's spent, you pause risky changes and work on reliability until the budget recovers (or the period resets).

</details>

**5. Doubling the batch size raised throughput by 60%. Why might your team still reject the change?**

<details>
<summary>Answer</summary>

Bigger batches make each request wait longer. If p99 latency now breaks the SLO, many of those extra tokens belong to requests that missed their target. Goodput (requests that met the SLO, per second) can fall even while throughput rises, and goodput is what users and cost per useful query depend on.

</details>

**6. When does reserved GPU capacity beat paying by the hour?**

<details>
<summary>Answer</summary>

When traffic is steady and predictable enough to keep the reserved GPUs busy, so the lower rate pays off. For spiky or uncertain traffic you'd pay for idle hours, so on-demand GPUs or an API cost less.

</details>
