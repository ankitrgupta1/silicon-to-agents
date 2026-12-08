---
id: distributed.parallelism
title: Model Parallelism for Inference
layer: 02-distributed
pathways: [practitioner]
level: intermediate
prereqs: [architectures.transformer, inference.fundamentals]
status: evolving
last_reviewed: 2026-12-07
review_every_days: 120
---

# Model Parallelism for Inference

## TL;DR

Big models don't fit on one GPU: a trillion parameters in 8-bit is about a terabyte of weights. **Tensor parallelism** splits every layer across GPUs so each token is processed faster, but needs two all-reduces per layer over very fast links, so it stays inside one server. **Pipeline parallelism** gives each GPU a group of layers and suits slower links between servers. **Expert parallelism** spreads a mixture-of-experts model's experts across GPUs. Large deployments combine them.

## Intuition

Think of a model as an assembly line of 60–100 stations (layers). Each station has an attention part and a feed-forward (MLP) part, each with its own weights.

- **Tensor parallelism:** every station is staffed by four workers, each handling a quarter of that station's job, who pool their results before passing the item on. The item moves through the line faster, but the workers must talk constantly.
- **Pipeline parallelism:** worker 1 runs stations 1–20, worker 2 stations 21–40, and so on, like a relay. Little talking, but for a single item only one worker is busy at a time, so you keep many items moving down the line at once.
- **Expert parallelism:** in an MoE model, the specialists are split across rooms, and each token is sent to the rooms holding its chosen specialists.

## How it works

### Tensor parallelism (TP)

Each GPU holds **a slice of every layer's attention and MLP weights** (and its share of the KV cache, since attention heads are split too). For each token, all GPUs work on the same layer at the same time, each on its slice.

The [Megatron-LM](https://arxiv.org/abs/1909.08053) trick keeps communication down. In the MLP, the first matrices are split by **columns**, so each GPU computes its own subset of hidden units; the last matrix is split by **rows** to line up with exactly those units. Each GPU can run the whole MLP on its slice without talking, ending with a *partial sum* of the output. One **all-reduce** (every GPU adds up the partials and gets the same total) finishes the MLP. Attention is split the same way, by heads. So:

> In tensor parallelism, each transformer layer needs **two all-reduces per forward pass**: one after attention and one after the MLP.

The weights never move; only the partial results are combined. Because that happens twice per layer for every token, the links must be very fast, which in practice means NVLink within one server ("node"). TP is the choice for **lower latency**.

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart LR
  X["Input x<br/>copied to all 4 GPUs"]:::neutral --> A0 & A1 & A2 & A3
  subgraph ATT["Attention, split by heads"]
    A0["GPU 0<br/>heads 1–8"]:::compute
    A1["GPU 1<br/>heads 9–16"]:::compute
    A2["GPU 2<br/>heads 17–24"]:::compute
    A3["GPU 3<br/>heads 25–32"]:::compute
  end
  A0 & A1 & A2 & A3 --> R1(("all-reduce 1<br/>NVLink")):::net
  R1 --> M0 & M1 & M2 & M3
  subgraph MLP["MLP: column split, then row split"]
    M0["GPU 0<br/>¼ of hidden units"]:::compute
    M1["GPU 1<br/>¼ of hidden units"]:::compute
    M2["GPU 2<br/>¼ of hidden units"]:::compute
    M3["GPU 3<br/>¼ of hidden units"]:::compute
  end
  M0 & M1 & M2 & M3 --> R2(("all-reduce 2<br/>NVLink")):::net
  R2 --> Y["Next layer"]:::neutral
  classDef compute fill:#dbe7ff,stroke:#2f6feb,stroke-width:1px,rx:12,ry:12,color:#0b1f44
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef net fill:#ece2ff,stroke:#8250df,stroke-width:1px,rx:12,ry:12,color:#2a124f
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
  classDef idle fill:#f6f8fa,stroke:#c1c8cf,stroke-width:1px,rx:12,ry:12,color:#8c959f,stroke-dasharray:4 3
  style ATT fill:#f6f8fa,stroke:#d1d9e0,color:#59636e,rx:16,ry:16
  style MLP fill:#f6f8fa,stroke:#d1d9e0,color:#59636e,rx:16,ry:16
```

*Four-way tensor parallelism for one transformer layer. Weights never move; only partial results are summed, twice per layer.*

### Pipeline parallelism (PP)

Split the layers into contiguous **stages**, one per GPU or group of GPUs, and pass activations from stage to stage. There is one hand-off per stage boundary, so it tolerates slower links between servers. A single request doesn't get faster, since stages run in order and the others wait (the "bubble"). With m micro-batches or requests in flight across p stages, a simple ([GPipe](https://arxiv.org/abs/1811.06965)-style) schedule leaves a fraction `(p − 1) / (m + p − 1)` idle, so it needs lots of concurrent work. PP is mainly for **fitting** a model across servers.

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart LR
  subgraph S1["Stage 1 · layers 1–20"]
    G1["GPU 1"]:::compute
  end
  subgraph S2["Stage 2 · layers 21–40"]
    G2["GPU 2"]:::compute
  end
  subgraph S3["Stage 3 · layers 41–60"]
    G3["GPU 3"]:::compute
  end
  subgraph S4["Stage 4 · layers 61–80"]
    G4["GPU 4"]:::compute
  end
  IN["Requests"]:::neutral --> G1
  G1 -- "activations" --> G2
  G2 -- "activations" --> G3
  G3 -- "activations" --> G4
  G4 --> OUT["Tokens"]:::neutral
  classDef compute fill:#dbe7ff,stroke:#2f6feb,stroke-width:1px,rx:12,ry:12,color:#0b1f44
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef net fill:#ece2ff,stroke:#8250df,stroke-width:1px,rx:12,ry:12,color:#2a124f
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
  classDef idle fill:#f6f8fa,stroke:#c1c8cf,stroke-width:1px,rx:12,ry:12,color:#8c959f,stroke-dasharray:4 3
  style S1 fill:#f6f8fa,stroke:#d1d9e0,color:#59636e,rx:16,ry:16
  style S2 fill:#f6f8fa,stroke:#d1d9e0,color:#59636e,rx:16,ry:16
  style S3 fill:#f6f8fa,stroke:#d1d9e0,color:#59636e,rx:16,ry:16
  style S4 fill:#f6f8fa,stroke:#d1d9e0,color:#59636e,rx:16,ry:16
```

*Pipeline parallelism: each stage holds a group of layers and hands activations on, one hand-off per boundary. Many requests in flight keep every stage busy.*

### Expert parallelism (EP)

In a mixture-of-experts (see [04 · Architectures](../04-architectures/architectures.md)) model, place different experts on different GPUs. After the router picks experts for each token, an **all-to-all** sends each token to the GPUs that hold its experts and brings the results back. Attention can be replicated or tensor-parallel. With 256 experts on 8 GPUs, each GPU holds 32 *whole* experts (not slices), plus its KV cache and a copy or shard of the shared attention. There are two all-to-alls per MoE layer: one to send tokens out to their experts, one to bring the results back.

**Why EP is for throughput and TP for latency.** TP splits the *work* on each token, so each token finishes sooner. EP splits the *storage*: each GPU holds only its share of the experts, leaving lots of memory for KV cache and therefore very large batches. It doesn't make a single token faster, since each expert still runs whole on one GPU and tokens have to travel between GPUs.

**Hot experts.** If the router keeps choosing experts that happen to sit on one GPU, that GPU becomes the bottleneck and every other GPU waits for it before the layer can finish. Besides training-time load balancing (see the MoE topic in [04 · Architectures](../04-architectures/architectures.md)), serving systems replicate the busiest experts onto other GPUs. DeepSeek's open-source [Expert Parallelism Load Balancer (EPLB)](https://github.com/deepseek-ai/eplb) duplicates heavily loaded experts and packs the copies across GPUs, and tries to keep experts of the same group on the same node to cut inter-node traffic.

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart LR
  T["Tokens after<br/>shared attention"]:::neutral --> RT{"Router<br/>top-k per token"}:::net
  RT == "all-to-all: send out" ==> P0 & P1 & P2 & P3
  subgraph EP["256 experts on 8 GPUs (4 shown)"]
    P0["GPU 0<br/>experts 0, 8, 16 …<br/>32 whole experts"]:::compute
    P1["GPU 1<br/>experts 1, 9, 17 …"]:::compute
    P2["GPU 2<br/>experts 2, 10, 18 …"]:::compute
    P3["GPU 3 … 7"]:::compute
  end
  P0 & P1 & P2 & P3 == "all-to-all: send back" ==> C["Combine weighted<br/>expert outputs"]:::neutral
  classDef compute fill:#dbe7ff,stroke:#2f6feb,stroke-width:1px,rx:12,ry:12,color:#0b1f44
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef net fill:#ece2ff,stroke:#8250df,stroke-width:1px,rx:12,ry:12,color:#2a124f
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
  classDef idle fill:#f6f8fa,stroke:#c1c8cf,stroke-width:1px,rx:12,ry:12,color:#8c959f,stroke-dasharray:4 3
  style EP fill:#f6f8fa,stroke:#d1d9e0,color:#59636e,rx:16,ry:16
```

*Expert parallelism: whole experts live on different GPUs, and every MoE layer does two all-to-alls. The layer finishes only when the busiest GPU does.*

> **Try it:** [MoE routing and expert parallelism](https://ankitrgupta1.github.io/silicon-to-agents/widgets/moe-routing.html) — turn up the router's preference for GPU 0's experts and watch one GPU become the bottleneck.

### Combining them

A common layout is **TP inside each server and PP (or EP) across servers**. With five servers of four GPUs each, you might run five pipeline stages, each a four-way tensor-parallel group. Separately, whole copies of the model ("replicas", i.e. data parallelism) are added to serve more traffic, and a router spreads requests across them.

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart LR
  subgraph NODE["One 8-GPU server (HGX H100 class)"]
    direction LR
    subgraph GPUS["8 × H100 · 80 GB HBM each"]
      direction TB
      G0["GPU 0"]:::compute
      G1["GPU 1"]:::compute
      G2["GPU 2 … 6"]:::compute
      G7["GPU 7"]:::compute
    end
    SW["NVSwitch fabric<br/>any GPU ↔ any GPU<br/>900 GB/s per GPU<br/><i>tensor parallelism lives here</i>"]:::net
    G0 & G1 & G2 & G7 <--> SW
    CPU["CPUs + system memory<br/>KV offload · scheduling"]:::neutral
    NIC["Network cards<br/>~400 Gb/s per GPU"]:::net
    SW -.- CPU
    SW --- NIC
  end
  NIC == "InfiniBand / Ethernet<br/>~18× slower than NVLink<br/><i>pipeline / expert parallelism</i>" ==> OUT["Other servers"]:::neutral
  classDef compute fill:#dbe7ff,stroke:#2f6feb,stroke-width:1px,rx:12,ry:12,color:#0b1f44
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef net fill:#ece2ff,stroke:#8250df,stroke-width:1px,rx:12,ry:12,color:#2a124f
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
  classDef idle fill:#f6f8fa,stroke:#c1c8cf,stroke-width:1px,rx:12,ry:12,color:#8c959f,stroke-dasharray:4 3
  style NODE fill:#f6f8fa,stroke:#d1d9e0,color:#59636e,rx:16,ry:16
  style GPUS fill:#f6f8fa,stroke:#d1d9e0,color:#59636e,rx:16,ry:16
```

*Inside one server: eight GPUs fully connected through NVSwitch, with much slower network links to other servers. A GB200 NVL72 rack stretches the NVSwitch fabric to 72 GPUs.*

### Multi-node inference

A **node** is one server, typically 8 GPUs joined by NVLink. Eight 80 GB H100s give about 640 GB, not enough for the largest models plus their KV caches, so the model spans several nodes. The link between nodes is the constraint: on HGX H100/H200 boards NVLink gives each GPU 900 GB/s, while each GPU's network card is typically 400 Gb/s (about 50 GB/s) InfiniBand or Ethernet ([NVIDIA multi-node NVLink guide](https://docs.nvidia.com/multi-node-nvlink-systems/multi-node-tuning-guide/overview.html)). So the chattiest form of parallelism (TP) stays inside a node, and the less chatty ones (PP, and EP's all-to-all) cross nodes.

**Multi-node versus pipeline parallelism.** Pipeline parallelism is a *technique* (split by layers). Multi-node inference is a *situation* (one model on several servers), handled by combining techniques: usually TP inside each node and PP or EP between nodes. PP is one of the tools for multi-node, and it can also be used inside a single server.

**Rack-scale NVLink.** NVIDIA's GB200 NVL72 joins 72 Blackwell GPUs in a single NVLink domain at 1.8 TB/s per GPU ([NVIDIA](https://docs.nvidia.com/multi-node-nvlink-systems/multi-node-tuning-guide/overview.html)), so to software it behaves much like one giant server. That lets large MoE models run their all-to-all at NVLink speed instead of over the network, with 72 GPUs' memory for experts and KV cache.

> **Gap in the book.** *Inference Engineering* (Kiely, 2026) covers tensor and expert parallelism and multi-node inference but says little about pipeline parallelism, which is standard for spanning servers.

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart LR
  subgraph N1["Server 1 · pipeline stage 1"]
    direction TB
    a["4 GPUs<br/>tensor parallel"]:::compute
  end
  subgraph N2["Server 2 · stage 2"]
    direction TB
    b["4 GPUs<br/>tensor parallel"]:::compute
  end
  subgraph N3["Server 3 · stage 3"]
    direction TB
    c["4 GPUs<br/>tensor parallel"]:::compute
  end
  N1 -- "activations · InfiniBand<br/>~50 GB/s per GPU" --> N2
  N2 -- "activations" --> N3
  NV["Inside each server: NVLink<br/>900 GB/s per GPU (H100)<br/>2 all-reduces per layer"]:::net -.-> N1
  classDef compute fill:#dbe7ff,stroke:#2f6feb,stroke-width:1px,rx:12,ry:12,color:#0b1f44
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef net fill:#ece2ff,stroke:#8250df,stroke-width:1px,rx:12,ry:12,color:#2a124f
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
  classDef idle fill:#f6f8fa,stroke:#c1c8cf,stroke-width:1px,rx:12,ry:12,color:#8c959f,stroke-dasharray:4 3
  style N1 fill:#f6f8fa,stroke:#d1d9e0,color:#59636e,rx:16,ry:16
  style N2 fill:#f6f8fa,stroke:#d1d9e0,color:#59636e,rx:16,ry:16
  style N3 fill:#f6f8fa,stroke:#d1d9e0,color:#59636e,rx:16,ry:16
```

*The standard multi-node layout: chatty tensor parallelism stays on NVLink inside a server; pipeline (or expert) parallelism crosses the slower network between servers.*

## Code

[`s2a.parallel`](../src/s2a/parallel.py) simulates the splits in NumPy: a Megatron-style tensor-parallel SwiGLU MLP (tested to match the unsplit MLP for 1, 2, 4 and 8 "GPUs" with one all-reduce), pipeline stage assignment and bubble fraction, and expert placement with all-to-all token counts.

```python
from s2a.parallel import split_mlp, tensor_parallel_mlp, pipeline_bubble_fraction

shards = split_mlp(w_gate, w_up, w_down, n=4)
out, all_reduces = tensor_parallel_mlp(x, shards)   # == swiglu(x, ...), 1 all-reduce
pipeline_bubble_fraction(n_stages=4, n_microbatches=32)   # ~0.09
```

Lab notebook: planned.

## Numbers that matter

| Quantity | Value |
|---|---|
| Weights of a 1T-parameter model in 8-bit | ~1 TB, before any KV cache |
| All-reduces per token with TP, 80-layer model | 160 |
| Pipeline idle fraction, 4 stages, 1 request in flight | 75% |
| Pipeline idle fraction, 4 stages, 32 in flight | ~9% |

## Current consensus (as of 2026-12)

- TP within a node over NVLink for latency; PP or EP across nodes; replicas for traffic.
- Large MoE models are served with wide expert parallelism, often combined with [disaggregated](../06-inference/inference.md) prefill and decode.
- Serving engines (vLLM, SGLang, TensorRT-LLM) expose TP, PP and EP as configuration options.

## What changed

- 2026-12: First version, written from study sessions on *Inference Engineering* (Kiely, 2026), with pipeline parallelism added.
- 2026-12: Added why EP suits throughput, hot experts and EPLB replication, interconnect numbers for multi-node, and NVL72.
- 2026-12: Added diagrams.
- 2026-12: Added an architecture diagram and restyled the diagrams.

## Open questions

- How do rack-scale NVLink domains change the TP-versus-PP trade-off for inference?

## Resources

- Shoeybi et al., [*Megatron-LM*](https://arxiv.org/abs/1909.08053) (2019) (P)
- Narayanan et al., [*Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM*](https://arxiv.org/abs/2104.04473) (2021) (P)
- Huang et al., [*GPipe*](https://arxiv.org/abs/1811.06965) (2018) (P)
- Lepikhin et al., [*GShard*](https://arxiv.org/abs/2006.16668) (2020; expert parallelism) (P)
- Hugging Face, [*The Ultra-Scale Playbook*](https://huggingface.co/spaces/nanotron/ultrascale-playbook) (P)
- DeepSeek-AI, [*EPLB: Expert Parallelism Load Balancer*](https://github.com/deepseek-ai/eplb) (P)
- NVIDIA, [*Multi-Node NVLink Tuning Guide: overview*](https://docs.nvidia.com/multi-node-nvlink-systems/multi-node-tuning-guide/overview.html) (GB200 NVL72) (P)
- Philip Kiely, *Inference Engineering* (Baseten Books, 2026), section 5.4 (B, P)

## Check yourself

Try each one before opening the answer.

**1. In four-way tensor parallelism, what does each GPU hold, and what gets communicated?**

<details>
<summary>Answer</summary>

Each GPU holds a slice of every layer's attention and MLP weights (a quarter of each), plus its share of the KV cache. No GPU has a full copy of any layer. The weights stay put; after attention and again after the MLP, the GPUs all-reduce their partial results over NVLink. That's two all-reduces per layer, per forward pass.

</details>

**2. Why does tensor parallelism need much faster links than pipeline parallelism?**

<details>
<summary>Answer</summary>

TP combines partial results twice per layer for every token, so with 80 layers that's 160 synchronisations per forward pass; slow links would eat the time saved by splitting. PP only hands activations from one stage to the next, once per stage boundary.

</details>

**3. You have four GPUs per server across five servers, with slow links between servers. How would you split a huge model?**

<details>
<summary>Answer</summary>

Tensor parallelism inside each server over NVLink, and pipeline parallelism across servers: five pipeline stages, each a four-way TP group. Keep many requests in flight so the pipeline bubble stays small. For an MoE model, expert parallelism across servers is another option.

</details>

**4. With expert parallelism, why can one popular expert slow down every request?**

<details>
<summary>Answer</summary>

The layer can't finish until every GPU has processed its share of tokens, so all GPUs wait for the most loaded one. If the router sends many tokens to experts on one GPU, that GPU becomes the bottleneck for everyone. Fixes: load balancing during training, and replicating hot experts onto other GPUs at serving time (as DeepSeek's EPLB does).

</details>
