---
id: inference.request-lifecycle
title: "Life of a Request: From App to GPU and Back"
layer: 06-inference
pathways: [builder, practitioner]
level: intermediate
prereqs: [inference.fundamentals, inference.kv-cache]
status: evolving
last_reviewed: 2026-12-15
review_every_days: 90
---

# Life of a Request: From App to GPU and Back

## TL;DR

A prompt travels through CPU-only services (app backend, edge, API gateway, router) to one GPU server running an engine like vLLM. There it waits in the engine's **local queue**, is admitted into a **continuously rebuilt batch** when a seat, token budget and KV memory are free, is **prefilled** (in chunks if long), then **decoded** one token per step, with every token streamed straight back. Limits on requests per batch and tokens per step decide who rides along.

> **Try it:** [Continuous batching, step by step](https://ankitrgupta1.github.io/silicon-to-agents/widgets/continuous-batching.html): watch a 30,000-token prompt ride along with 30 other users in 8,000-token chunks, and change the caps.

## Intuition

Picture a bus that never stops, just slows at every corner. At each corner (a step, one pass through the model), passengers who've reached their stop get off, people waiting at the stop get on if there are seats, and everyone aboard moves one token further. A passenger with a huge suitcase (a long prompt) loads it a piece at a time so the bus doesn't stall for everyone else.

## How it works

### 1. The path: which machines your request touches

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart LR
  U["You<br/>type and hit send"]:::neutral --> APP["App backend<br/>the product's own<br/>web servers"]:::neutral
  APP --> EDGE["Edge<br/>e.g. Azure Front Door"]:::net --> GW["API gateway<br/>keys, rate and token limits<br/>e.g. Azure API Management"]:::net
  subgraph K8S["Kubernetes cluster (e.g. AKS)"]
    direction LR
    subgraph CPUP["CPU node pool"]
      RT["Router<br/>picks a model copy:<br/>load + cached prefix<br/>e.g. llm-d, Dynamo"]:::net
    end
    subgraph GPUP["GPU node pool"]
      P1["vLLM pod · node 1<br/>8 GPUs · copy 1"]:::compute
      P2["vLLM pod · node 2<br/>8 GPUs · copy 2"]:::compute
      P3["… more copies"]:::idle
    end
    RT --> P1
    RT -.-> P2
    RT -.-> P3
  end
  GW --> RT
  classDef compute fill:#dbe7ff,stroke:#2f6feb,stroke-width:1px,rx:12,ry:12,color:#0b1f44
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef net fill:#ece2ff,stroke:#8250df,stroke-width:1px,rx:12,ry:12,color:#2a124f
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
  classDef idle fill:#f6f8fa,stroke:#c1c8cf,stroke-width:1px,rx:12,ry:12,color:#8c959f,stroke-dasharray:4 3
  style K8S fill:#f6f8fa,stroke:#d1d9e0,color:#59636e,rx:16,ry:16
  style CPUP fill:#f6f8fa,stroke:#d1d9e0,color:#59636e,rx:16,ry:16
  style GPUP fill:#f6f8fa,stroke:#d1d9e0,color:#59636e,rx:16,ry:16
```

*The whole path. Everything is ordinary CPU software until the last hop, a vLLM pod on a GPU node. Tokens stream back along the same path.*

| Stop | What it does | Runs on | Examples |
|---|---|---|---|
| **App backend** | The product's own servers; builds the prompt and calls the model API | CPU | Any web stack |
| **Edge** | Gets traffic into the cloud quickly and securely | CPU | Azure Front Door, CloudFront |
| **API gateway** | Checks the API key, rate and token limits; counts tokens for billing | CPU | [Azure API Management's `llm-token-limit`](https://learn.microsoft.com/azure/api-management/llm-token-limit-policy), Envoy, Kong |
| **Router** | Picks which copy of the model gets the request, by load and by who already has the prompt's prefix cached | CPU, inside the cluster | [llm-d](https://developers.redhat.com/articles/2026/06/04/intelligent-inference-scheduling-llm-d-red-hat-ai), NVIDIA Dynamo |
| **Engine pod** | Tokenizes, queues, batches, runs the model, streams tokens | GPU node | vLLM, SGLang, TensorRT-LLM |

Azure's gateway can enforce per-key token rates and quotas: over the rate limit callers get HTTP 429, over the quota HTTP 403 ([Microsoft Learn](https://learn.microsoft.com/azure/api-management/llm-token-limit-policy)). A plain round-robin load balancer works badly for LLMs because replicas differ in what they have cached; llm-d adds an endpoint picker that checks which pods already hold the request's prefix and how loaded they are ([Red Hat, 2026](https://developers.redhat.com/articles/2026/06/04/intelligent-inference-scheduling-llm-d-red-hat-ai)). This is the [cache-aware routing](kv-cache.md) idea in practice.

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
sequenceDiagram
  participant A as App backend
  participant G as Gateway
  participant R as Router
  participant V as vLLM pod (CPU side)
  participant GPU as GPUs
  A->>G: request (prompt + settings)
  G->>G: check key, rate and token limits
  G->>R: forward
  R->>R: pick a pod (load, cached prefix)
  R->>V: forward to that pod's port
  V->>V: tokenize, add to the waiting queue
  Note over V: waits until a seat, token budget and KV memory are free
  V->>GPU: prefill (in chunks if the prompt is long)
  GPU-->>V: first token
  V-->>A: stream token 1 (back through router and gateway)
  loop every step, one token each
    V->>GPU: decode step with the whole batch
    GPU-->>V: next token
    V-->>A: stream it
  end
  V-->>A: stop token or length limit: done
  G->>G: count tokens for billing and limits
```

*One request's timeline. The queue lives inside the vLLM pod; the words appear one by one because each token is streamed back as soon as it is made.*

### 2. The hardware: what a "server" is

A GPU like the H100 is just the GPU chip with its HBM next to it on the same package. The **server** around it adds ordinary CPUs, system memory and network cards. An Azure ND H100 v5 VM, for example, has eight H100 80 GB GPUs linked by NVLink, 96 Intel Xeon cores and 1,900 GiB of memory ([Microsoft Learn](https://learn.microsoft.com/azure/virtual-machines/sizes/gpu-accelerated/ndh100v5-series)), with InfiniBand between VMs. The CPUs do real work: HTTP, tokenizing, the scheduler and its queue. The GPUs do the maths. See [GPU architecture](../00-hardware/gpu-architecture.md) and [interconnects](../00-hardware/interconnects.md).

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart LR
  subgraph HOST["Host side"]
    direction TB
    C["CPUs · 96 cores<br/>HTTP, tokenizer,<br/>scheduler and queue"]:::neutral ~~~ RAM["System memory<br/>~1.9 TB"]:::memory ~~~ NIC["8 network cards<br/>InfiniBand to other nodes"]:::net
  end
  subgraph GPUS["8 × H100, linked by NVLink / NVSwitch"]
    direction TB
    G1["H100 + 80 GB HBM"]:::compute ~~~ G2["H100 + 80 GB HBM"]:::compute ~~~ G3["… 4 more …"]:::idle ~~~ G8["H100 + 80 GB HBM"]:::compute
  end
  HOST <== "PCIe" ==> GPUS
  classDef compute fill:#dbe7ff,stroke:#2f6feb,stroke-width:1px,rx:12,ry:12,color:#0b1f44
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef net fill:#ece2ff,stroke:#8250df,stroke-width:1px,rx:12,ry:12,color:#2a124f
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
  classDef idle fill:#f6f8fa,stroke:#c1c8cf,stroke-width:1px,rx:12,ry:12,color:#8c959f,stroke-dasharray:4 3
  style HOST fill:#f6f8fa,stroke:#d1d9e0,color:#59636e,rx:16,ry:16
  style GPUS fill:#f6f8fa,stroke:#d1d9e0,color:#59636e,rx:16,ry:16
```

*Inside one GPU server (e.g. Azure ND H100 v5). The H100 is just the GPU and its HBM; the box around it adds ordinary CPUs, system memory and network cards. (GB200 differs: a Grace CPU sits on the same board as two Blackwell GPUs.)*

### 3. Kubernetes: how model copies are placed

One cluster usually mixes a **CPU node pool** (router, monitoring, small services) and a **GPU node pool** (the model servers). Each GPU server is one **node**. NVIDIA's device plugin advertises the GPUs to Kubernetes as a resource called `nvidia.com/gpu`, which pods request like CPU or memory ([Kubernetes docs](https://kubernetes.io/docs/tasks/manage-gpus/scheduling-gpus/)).

- A **pod** wraps a container (vLLM plus everything it needs). It starts, loads the weights into GPU memory, opens a port and waits. If it crashes, Kubernetes starts a new one.
- **One vLLM pod is one copy of the model.** Usually one pod per 8-GPU node; a small model can run several pods on one node; more capacity means more pods on more nodes.
- **A model too big for one node** runs as a group of pods: a leader that serves the API and headless workers, spread with tensor and pipeline parallelism. [LeaderWorkerSet](https://lws.sigs.k8s.io/docs/examples/leaderworkerset/basic/) is the Kubernetes API for this; it starts the group together and can pin it to nearby nodes.

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart LR
  subgraph ONE["Model fits in one node"]
    direction TB
    S1["Pod spec asks for<br/>nvidia.com/gpu: 8"]:::neutral --> K1["Scheduler finds a node<br/>with 8 free GPUs"]:::net --> V1["vLLM pod starts,<br/>loads weights into HBM,<br/>opens a port"]:::compute
  end
  subgraph MULTI["Model needs 2+ nodes (LeaderWorkerSet)"]
    direction TB
    L["Leader pod<br/>API server, gets requests"]:::compute <== "tensor / pipeline<br/>parallel over InfiniBand" ==> W["Worker pod(s)<br/>headless, no API"]:::compute
  end
  ONE ~~~ MULTI
  classDef compute fill:#dbe7ff,stroke:#2f6feb,stroke-width:1px,rx:12,ry:12,color:#0b1f44
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef net fill:#ece2ff,stroke:#8250df,stroke-width:1px,rx:12,ry:12,color:#2a124f
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
  classDef idle fill:#f6f8fa,stroke:#c1c8cf,stroke-width:1px,rx:12,ry:12,color:#8c959f,stroke-dasharray:4 3
  style ONE fill:#f6f8fa,stroke:#d1d9e0,color:#59636e,rx:16,ry:16
  style MULTI fill:#f6f8fa,stroke:#d1d9e0,color:#59636e,rx:16,ry:16
```

*How a model copy maps onto Kubernetes. Usually one vLLM pod per 8-GPU node; a huge model becomes a leader-worker group started together.*

### 4. Inside the engine: queue, batch, steps

The queue is **local to each engine pod**: vLLM's scheduler runs on the node's CPU and keeps waiting requests in ordinary memory. Each **step** is one pass through the whole model, every layer once, and in that pass every request on board gets exactly one new token (or one prompt chunk). A step takes tens of milliseconds, so a 500-token answer rides along for about 500 steps.

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart LR
  A["1 · Remove finished<br/>requests, free their<br/>KV cache"]:::cache --> B["2 · Running requests<br/>take their share:<br/>1 token each in decode,<br/>next chunk if prefilling"]:::memory
  B --> C{"3 · Seat, token budget<br/>and KV memory left?"}:::net
  C -- "yes" --> D["Admit the next<br/>queued request<br/>(its prefill, or a chunk)"]:::compute --> C
  C -- "no" --> E["4 · One pass through<br/>the model for the<br/>whole batch"]:::compute
  E --> F["5 · Stream each<br/>new token out"]:::neutral --> A
  classDef compute fill:#dbe7ff,stroke:#2f6feb,stroke-width:1px,rx:12,ry:12,color:#0b1f44
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef net fill:#ece2ff,stroke:#8250df,stroke-width:1px,rx:12,ry:12,color:#2a124f
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
  classDef idle fill:#f6f8fa,stroke:#c1c8cf,stroke-width:1px,rx:12,ry:12,color:#8c959f,stroke-dasharray:4 3
```

*The scheduler loop that runs every step (tens of milliseconds). The batch is rebuilt each time, which is what makes batching continuous.*

Three limits decide who gets on:

- **Requests per batch** (vLLM's `max_num_seqs`): the number of seats.
- **Tokens per step** (`max_num_batched_tokens`): the token budget. A decode request uses 1; a prefill uses as many as its prompt (or chunk).
- **KV-cache memory**: the real floor under both. No free blocks, no admission.

vLLM's scheduler config lists both caps and enables chunked prefill by default, with prompts chunked "based on the remaining `max_num_batched_tokens`" ([vLLM docs](https://docs.vllm.ai/api/vllm/config/scheduler.html)). The class defaults are 128 requests and 2,048 tokens, but the engine overrides them depending on hardware and use ([vLLM docs](https://docs.vllm.ai/en/v0.22.0/api/vllm/config/scheduler/)), so check your own logs. The numbers below (32 and 8,000) are just for the example. If a request waits too long, the client or gateway times out; if a gateway's limits are exceeded, it rejects new requests straight away.

**Three ways to batch** (book section 7.2.1):

| Kind | How it works | Downside |
|---|---|---|
| Static | Wait until the batch is full, then run it | Early arrivals wait for latecomers |
| Dynamic | Run when full *or* after a time limit | Still whole-batch at a time |
| **Continuous** | Rebuild the batch every step; finished requests leave, new ones join immediately | Needs a smarter scheduler (vLLM, SGLang, TensorRT-LLM's "in-flight batching") |

### 5. Worked example: your 30,000-token prompt joins a busy batch

Caps: 32 requests, 8,000 tokens per step. Thirty users are already decoding.

| Step | Others' decode | Your prefill chunk | Total | Your progress |
|---|---|---|---|---|
| 1 | 30 | 7,970 | 8,000 | 7,970 / 30,000 |
| 2 | 30 | 7,970 | 8,000 | 15,940 |
| 3 | 30 | 7,970 | 8,000 | 23,910 |
| 4 | 30 | 6,090 | 6,420 (incl. a 300-token newcomer) | 30,000: **first token** |
| 5 onward | everyone, you included | — | ~32 | one token per step each |

Each chunk attends to the KV cache saved by the earlier chunks, so nothing is recomputed. If the whole 30,000 went in one giant step, that step would take far longer and the other 30 users would freeze mid-sentence. With chunks they keep getting a token every step; only your first token starts a little later. A new request arriving during step 3 waits: the token budget is used up, so it joins at step 4. Step through it in the [widget](https://ankitrgupta1.github.io/silicon-to-agents/widgets/continuous-batching.html).

### 6. A Copilot-style request with a file

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart LR
  F["Your file<br/>(e.g. a Word doc)"]:::neutral --> X["App extracts<br/>the text"]:::neutral
  X --> P["One long prompt:<br/>system instructions<br/>+ file text<br/>+ your question<br/>≈ 30,000 tokens"]:::memory
  P --> CH["Chunked prefill<br/>over ~4 steps"]:::compute --> T1["First answer<br/>(slower to start)"]:::neutral
  P -. "same file, new question" .-> PC["Prefix cache hit:<br/>file part already<br/>in the KV cache"]:::cache --> T2["Second answer<br/>starts much faster"]:::neutral
  classDef compute fill:#dbe7ff,stroke:#2f6feb,stroke-width:1px,rx:12,ry:12,color:#0b1f44
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef net fill:#ece2ff,stroke:#8250df,stroke-width:1px,rx:12,ry:12,color:#2a124f
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
  classDef idle fill:#f6f8fa,stroke:#c1c8cf,stroke-width:1px,rx:12,ry:12,color:#8c959f,stroke-dasharray:4 3
```

*Attaching a file: the app turns it into prompt text. The first question pays for prefill; follow-ups reuse the cached prefix.*

The app pulls the text out of the file and builds one prompt: its instructions, the file text, your question. To the model it is just a long prompt, so the first answer waits for chunked prefill. A second question about the same file reuses the cached prefix ([KV cache and prefix caching](kv-cache.md)), so it starts much faster. If the model is a hosted one (Claude in Microsoft Copilot, say), batch sizes and queue rules are set by whoever serves the model and are not published; a customer only sees rate limits and latency.

### 7. The end of the trip

The request finishes at the model's stop token or a length limit. Its seat is freed at the next step; its prefix may stay cached for a while in case you come back. On the way out, the gateway counts input and output tokens for billing and limits.

## Code

[`s2a.serving.simulate_batching`](../src/s2a/serving.py) is a small, readable model of the scheduler loop: seats, token budget, optional KV capacity, chunked prefill and continuous admission. The [widget](https://ankitrgupta1.github.io/silicon-to-agents/widgets/continuous-batching.html) runs the same algorithm in the browser and is checked against it.

```python
from s2a.serving import simulate_batching, session_scenario, first_token_step

steps = simulate_batching(session_scenario(30_000), max_seqs=32, max_tokens=8000)
steps[1]["work"][-1]             # ('you', 'prefill', 7970)
first_token_step(steps, "you")   # 4
```

## Numbers that matter

| What | Value | Source |
|---|---|---|
| GPUs per Azure ND H100 v5 VM | 8 × H100 80 GB, 96 CPU cores, 1,900 GiB RAM | [Microsoft Learn](https://learn.microsoft.com/azure/virtual-machines/sizes/gpu-accelerated/ndh100v5-series) |
| vLLM scheduler class defaults | 128 requests, 2,048 tokens per step (engine may override) | [vLLM docs](https://docs.vllm.ai/en/v0.22.0/api/vllm/config/scheduler/) |
| Steps to prefill 30,000 tokens beside 30 decoders, 8,000-token budget | 4 | `simulate_batching` |
| Gateway responses when limits are hit | 429 (rate), 403 (quota) | [Microsoft Learn](https://learn.microsoft.com/azure/api-management/llm-token-limit-policy) |

## Current consensus (as of 2026-12)

- Self-hosted LLM serving commonly runs vLLM or SGLang pods on Kubernetes GPU node pools, behind an LLM-aware router and an API gateway.
- Continuous batching with chunked prefill is the default in major engines; the batch caps are tuned per model and GPU against latency targets.
- Routing is moving from round-robin to cache- and load-aware (llm-d, Dynamo, the Gateway API Inference Extension).

## What changed

- 2026-12: First version, written from a voice study session tracing a request end to end (a lead-in to book chapter 7), with an interactive continuous-batching widget.

## Open questions

- How should autoscaling read engine signals (queue length, KV usage) rather than CPU load? (Chapter 7.)
- When does a cache-aware router's affinity hurt by overloading the warm replicas?

## Resources

- Philip Kiely, *Inference Engineering* (Baseten Books, 2026), sections 7.1 to 7.2.1 (B, P)
- vLLM, [scheduler configuration](https://docs.vllm.ai/api/vllm/config/scheduler.html) (P)
- Kubernetes, [Schedule GPUs](https://kubernetes.io/docs/tasks/manage-gpus/scheduling-gpus/) (B)
- Kubernetes SIGs, [LeaderWorkerSet examples](https://lws.sigs.k8s.io/docs/examples/leaderworkerset/) (P)
- Microsoft, [AI gateway in Azure API Management](https://learn.microsoft.com/azure/api-management/genai-gateway-capabilities) (B)
- Yu et al., [*Orca*](https://www.usenix.org/conference/osdi22/presentation/yu), which introduced iteration-level (continuous) batching (OSDI 2022) (P)

## Check yourself

Try each one before opening the answer.

**1. Where does a request wait before it reaches the GPU, and what decides when it moves on?**

<details>
<summary>Answer</summary>

In the engine pod's own local queue (vLLM's scheduler, on the node's CPU). It's admitted at the next step where there is a free seat (requests per batch), enough token budget left in that step, and enough free KV-cache memory. If it waits too long the client or gateway times out; if the gateway's limits are exceeded, it's turned away before it ever reaches the queue.

</details>

**2. With a 32-request, 8,000-token cap and 30 users decoding, how many steps until a 30,000-token prompt's first token, and why not do it in one step?**

<details>
<summary>Answer</summary>

Four. Each step the 30 decoders take 30 tokens and the prompt gets the remaining 7,970, so it needs 7,970 × 3 plus a final 6,090. Doing it in one giant step would make that step far slower and freeze everyone else's answers mid-stream; chunking keeps their tokens flowing and only delays the long prompt's first token.

</details>

**3. "The cluster is all GPUs." What's wrong with that picture?**

<details>
<summary>Answer</summary>

Most of the path is CPU: app backend, edge, gateway and router run on ordinary machines, often a CPU node pool in the same cluster. Even a GPU node has big CPUs doing HTTP, tokenizing and scheduling. GPUs do the model maths, nothing else.

</details>

**4. A model needs 16 GPUs but each node has 8. How is one copy deployed on Kubernetes?**

<details>
<summary>Answer</summary>

As a leader-worker group (for example with LeaderWorkerSet): a leader pod on one node serves the API and coordinates, a worker pod on a second node runs headless, and the model is split across all 16 GPUs with tensor and/or pipeline parallelism over InfiniBand. The group is started together, ideally on nearby nodes, and requests go only to the leader.

</details>
