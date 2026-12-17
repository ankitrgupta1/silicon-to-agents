---
id: inference.production
title: "Running Inference in Production: Autoscaling, Cold Starts and Observability"
layer: 06-inference
pathways: [builder, practitioner]
level: intermediate
prereqs: [inference.request-lifecycle, inference.cost-and-product]
status: evolving
last_reviewed: 2026-12-16
review_every_days: 90
---

# Running Inference in Production: Autoscaling, Cold Starts and Observability

## TL;DR

Traffic isn't flat, so you add model replicas when it rises and remove them when it falls. Scale on **engine signals** (queue length, KV-cache usage, latency), not CPU. The catch is the **cold start**: a new replica needs a GPU node, its image and tens to hundreds of gigabytes of weights before it can serve, which can take minutes, so you keep spare capacity, load weights from somewhere close, scale up early and scale down slowly. Then watch a handful of metrics (time to first token, time between tokens, queue, KV usage, errors), spread across regions for latency and resilience, and ship changes with canaries.

> **Try it:** [Autoscaling and cold starts](https://ankitrgupta1.github.io/silicon-to-agents/widgets/autoscaling.html): a day of traffic with a 9 a.m. rush; change the cold start, scale-down delay and minimum replicas and watch the queue and the bill.

## Intuition

Think of a restaurant that can hire waiters on demand, but each new waiter needs ten minutes to put on a uniform and learn the menu. If you only start hiring when the queue is out the door, guests wait ten minutes. If you send waiters home the moment it's quiet, you'll be hiring them back (and waiting again) at the next rush. Good autoscaling is about knowing *when* to hire, *how long* hiring takes and *how long* to wait before sending people home.

## How it works

### Autoscaling (book section 7.2)

The book frames the goal as always having enough capacity to meet latency targets without paying for idle GPUs, and lists five settings to tune: **minimum replicas**, **maximum replicas**, the **autoscaling window** (how long you measure traffic), the **scale-down delay**, and the **concurrency target** (how many requests one replica should handle). It also contrasts two kinds of signal: **traffic** (requests in the system), which can act early, and **utilization** (GPU memory or compute), which lags.

**Why not CPU?** A vLLM pod's GPUs can be flat out while its CPU looks idle, so a CPU-based autoscaler would never add replicas. Use the engine's own metrics: vLLM exposes `vllm:num_requests_waiting`, `vllm:num_requests_running` and KV-cache usage on its `/metrics` endpoint ([vLLM docs](https://docs.vllm.ai/en/latest/usage/metrics.html)).

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart LR
  V["vLLM pods<br/>expose /metrics:<br/>waiting requests,<br/>KV-cache usage, TTFT"]:::compute --> P["Prometheus<br/>scrapes every<br/>few seconds"]:::memory --> K["KEDA<br/>turns a query into<br/>a replica count"]:::net --> H["Kubernetes HPA<br/>scales the<br/>Deployment"]:::net
  H -- "add pods" --> N["New pod<br/>cold start:<br/>node → image →<br/>weights → engine"]:::idle --> V
  H -. "remove pods after<br/>the scale-down delay" .-> V
  classDef compute fill:#dbe7ff,stroke:#2f6feb,stroke-width:1px,rx:12,ry:12,color:#0b1f44
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef net fill:#ece2ff,stroke:#8250df,stroke-width:1px,rx:12,ry:12,color:#2a124f
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
  classDef idle fill:#f6f8fa,stroke:#c1c8cf,stroke-width:1px,rx:12,ry:12,color:#8c959f,stroke-dasharray:4 3
```

*The autoscaling loop. The signal is engine-level (queue length, KV usage, latency), never CPU load: the GPUs can be saturated while the CPU looks idle.*

On Kubernetes this is commonly wired up with [KEDA](https://keda.sh/): it queries Prometheus and drives a standard Horizontal Pod Autoscaler. vLLM's production-stack tutorial, for example, scales on `vllm:num_requests_waiting` ([vLLM production stack](https://docs.vllm.ai/projects/production-stack/en/latest/use_cases/autoscaling-keda.html)), and AWS's EKS guide scales on queue depth with p95 end-to-end latency as a guardrail ([AWS](https://docs.aws.amazon.com/eks/latest/userguide/ml-inference-autoscaling-hpa-keda.html)).

**Scaling down slowly.** Kubernetes' HPA by default scales up immediately but looks back over a 300-second **stabilization window** before scaling down, using the highest recommendation in that window so a brief lull doesn't remove replicas you'll need again ([HPA API reference](https://docs.redhat.com/en/documentation/openshift_container_platform/4.22/html/autoscale_apis/horizontalpodautoscaler-autoscaling-v2)). The trade-off is cost: a longer delay pays for idle replicas between bursts. In the [widget](https://ankitrgupta1.github.io/silicon-to-agents/widgets/autoscaling.html)'s bursty afternoon, a 35-minute delay cuts queueing roughly tenfold versus no delay, for about 29% more replica-hours.

**Scale to zero** (7.2.4) needs fast cold starts and a queue that holds requests until a replica is live. The book sees it as good for development and for traffic with known quiet periods (business hours, nightly batches), and as a sign that a latency-sensitive app with light, unpredictable traffic should probably still use a per-token API.

**Independent component scaling** (7.2.5): in a multi-model pipeline (voice-activity detection, transcription, an LLM), scale each step separately on the right hardware, but keep them in the same cluster, since cross-cluster hops add latency at every step.

### Cold starts (7.2.2)

A new replica isn't useful until four things happen. The book lists them as GPU procurement, image loading, model loading and engine startup.

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart LR
  A["1 · Get a GPU node<br/>minutes if none is free<br/><i>keep warm spares</i>"]:::idle --> B["2 · Pull the image<br/>~10 GB<br/><i>cache it on the node</i>"]:::memory --> C["3 · Load the weights<br/>tens to hundreds of GB<br/><i>usually the slowest;<br/>load from a nearby cache</i>"]:::compute --> D["4 · Start the engine<br/>(and compile)<br/><i>cache compiled engines</i>"]:::net --> E["Ready to serve"]:::cache
  classDef compute fill:#dbe7ff,stroke:#2f6feb,stroke-width:1px,rx:12,ry:12,color:#0b1f44
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef net fill:#ece2ff,stroke:#8250df,stroke-width:1px,rx:12,ry:12,color:#2a124f
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
  classDef idle fill:#f6f8fa,stroke:#c1c8cf,stroke-width:1px,rx:12,ry:12,color:#8c959f,stroke-dasharray:4 3
```

*The four stages of a cold start (book section 7.2.2) and the usual fix for each.*

Loading weights is usually the slowest part for big models: hundreds of gigabytes at whatever bandwidth you have. Pulling from a third-party hub or object storage is slow; the book recommends loading from a cache physically close to the GPUs, in the same datacenter. Engines that compile for the exact hardware (TensorRT-LLM, `torch.compile`) add minutes unless the compiled engine is cached, and a cached engine only runs on the same GPU type, CUDA version and dependencies. Quantized weights load faster simply because they are smaller.

```python
from s2a.production import cold_start_seconds
cold_start_seconds(weights_gb=700, weights_gbps=1.0)["total"]    # ~890 s, weights are 700 of it
cold_start_seconds(weights_gb=700, weights_gbps=10.0)["total"]   # ~260 s from a nearby cache
```

The simplest trick of all: **scale up early.** If traffic always jumps at 9:00, start the extra replicas at 8:45.

### Routing and queueing (7.2.3)

Covered step by step in [Life of a request](request-lifecycle.md): routers pick the best replica for a request (by prefix cache, LoRA adapter or length), load balancers even out the load, and a queue holds the overflow while new replicas start. A priority queue can serve paid users first in a crunch. New replicas should take queued work as soon as they're live.

### Capacity across clouds and regions (7.3)

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart TB
  U1["Users in Europe"]:::neutral --> G
  U2["Users in the US"]:::neutral --> G
  G["Global load balancer<br/>nearest healthy region<br/>with capacity"]:::net
  G --> R1["Region A · cluster<br/>reserved GPUs<br/>+ on-demand for peaks"]:::compute
  G --> R2["Region B · cluster<br/>reserved GPUs<br/>+ spot for batch"]:::compute
  CP["Control plane<br/>deploys models, global scaling"]:::memory -.-> R1
  CP -.-> R2
  R1 <-. "fail over if a region<br/>is down or out of GPUs" .-> R2
  classDef compute fill:#dbe7ff,stroke:#2f6feb,stroke-width:1px,rx:12,ry:12,color:#0b1f44
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef net fill:#ece2ff,stroke:#8250df,stroke-width:1px,rx:12,ry:12,color:#2a124f
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
  classDef idle fill:#f6f8fa,stroke:#c1c8cf,stroke-width:1px,rx:12,ry:12,color:#8c959f,stroke-dasharray:4 3
```

*Multi-region (and multi-cloud) serving: route to the nearest healthy region, fail over when one is down, and pool GPU capacity wherever it exists.*

- **Buying GPUs:** hyperscalers, GPU-focused "neoclouds" and resellers; as **reserved** blocks (cheapest, committed), **on-demand** (flexible, pricier) or **spot** (cheap but can be taken back at short notice). Large deployments blend them: reserved for the base load, on-demand and spot for peaks. See [pricing models](inference-cost.md).
- **Geo-aware routing:** the book's rule of thumb is about 5 ms per time zone one way, so New York to San Francisco is about 15 ms. Keep users near their region, but don't leave requests queued when another region has spare capacity.
- **Reliability:** GPUs fail; the book works out roughly one interruption per 50,000 GPU-hours from Llama 3's training run, while one 8-GPU node for a year is over 70,000 GPU-hours. Cordon bad nodes and recycle pods; run **active-active** (several regions serving live) or **active-passive** (a hot standby). More in [datacenter physics](../00-hardware/datacenter-physics.md).
- **Security and compliance:** protect user data (the easiest win is not storing prompts and outputs if you don't need them), model weights and the infrastructure itself; data-residency rules may require keeping, say, Canadian data in Canada.

### Testing and shipping changes (7.4)

Test with scripted requests, **load tests** and **shadow traffic** (a copy of live traffic sent to the new version). For rollout, **blue-green** (a full second fleet, then switch) is expensive with GPUs; **canary** releases shift a small slice of traffic first and ramp up while watching errors and latency. Make sure the canary has enough warm replicas, or its first users sit in the queue.

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart LR
  S["Build the new<br/>deployment"]:::neutral --> C1["Send ~5% of<br/>live traffic"]:::net --> M{"Healthy?<br/>errors, latency,<br/>quality"}:::memory
  M -- "yes" --> C2["Ramp up:<br/>25% → 50% → 100%"]:::cache
  M -- "no" --> R["Roll back:<br/>all traffic to the<br/>old version"]:::idle
  C2 -.-> M
  classDef compute fill:#dbe7ff,stroke:#2f6feb,stroke-width:1px,rx:12,ry:12,color:#0b1f44
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef net fill:#ece2ff,stroke:#8250df,stroke-width:1px,rx:12,ry:12,color:#2a124f
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
  classDef idle fill:#f6f8fa,stroke:#c1c8cf,stroke-width:1px,rx:12,ry:12,color:#8c959f,stroke-dasharray:4 3
```

*Canary deployment: cheaper than blue-green for GPUs, because you don't need a second full fleet before switching.*

### Observability (7.4.3)

The book's core list: request volume, input and output lengths, response codes (2xx, 4xx, 5xx), latency (time to first token, tokens per second, end-to-end, at p50, p90 and p99), replica count (serving and starting), utilization (CPU, host memory, GPU, GPU memory) and queue depth. Look at them together: a latency spike may come from more requests, or from longer prompts. vLLM publishes these as Prometheus metrics, for example `vllm:time_to_first_token_seconds` and `vllm:e2e_request_latency_seconds` ([vLLM docs](https://docs.vllm.ai/en/latest/usage/metrics.html)); most teams collect them with Prometheus and chart them in Grafana, alongside the rest of the application's monitoring.

### Managed API or your own GPUs

Behind a managed endpoint such as Azure OpenAI is the same shape we traced in [Life of a request](request-lifecycle.md): a gateway checks your key and limits, a router picks a GPU cluster, and an engine queues, batches, prefills and decodes. The difference is who owns it and what you can see. Microsoft runs the stack and doesn't publish its engine or batch settings.

| Option | What you get | Trade-off |
|---|---|---|
| **Pay as you go** (Azure "Standard") | Pay per token on shared capacity; your data stays separate, but the GPUs and batches are shared | Cheapest way to start; Microsoft notes that high, steady volume can see more latency variability ([Microsoft Learn](https://learn.microsoft.com/en-us/training/modules/optimize-spend-performance-azure-openai-service-provisioned-reservations/understand-azure-openai-deployment-models)) |
| **Provisioned throughput (PTUs)** | A fixed amount of capacity set aside for you, with a latency target | Paid whether used or not ([Microsoft Learn](https://learn.microsoft.com/en-us/azure/ai-foundry/openai/concepts/provisioned-throughput)); go over it and you're throttled |
| **Your own GPUs** | Your own cluster running an open model, with full control and full visibility (queue, KV cache, batch sizes) | You build, run and pay for everything, idle time included |

### Setting it up yourself

> **Try it:** [A self-hosted LLM stack, animated](https://ankitrgupta1.github.io/silicon-to-agents/widgets/self-hosted-stack.html): build the stack piece by piece, then watch a request flow in and tokens stream back, metrics flow to the dashboards, and a new pod cold-start under load. Tap any component to see what it does.

The usual recipe on Azure (other clouds have equivalents):

1. **Pick an open model that fits your GPUs**, for example a Llama or Qwen model on one 8× H100 machine.
2. **Create an AKS cluster** with two node pools: a small CPU pool for supporting services and a GPU pool of ND H100 v5 machines.
3. **Make the GPUs visible to Kubernetes.** NVIDIA's GPU Operator installs the drivers, container runtime and device plugin ([Microsoft Learn](https://learn.microsoft.com/azure/aks/nvidia-gpu-operator)); AKS-managed GPU node pools can do this for you instead.
4. **Run vLLM as a Deployment plus a Service** using the `vllm/vllm-openai` image; it downloads the weights on start, and you need startup probes generous enough for that ([vLLM docs](https://docs.vllm.ai/en/stable/deployment/k8s/)). vLLM serves an OpenAI-compatible API, so app code barely changes. It runs on the GPU nodes; everything else goes on the CPU pool.
5. **Add a router** in front of the vLLM pods (llm-d, Dynamo, or vLLM's production stack) for load- and cache-aware routing. See [Life of a request](request-lifecycle.md).
6. **Add Prometheus and Grafana** to collect vLLM's metrics and NVIDIA's DCGM GPU metrics, and import a vLLM dashboard.
7. **Add KEDA** to scale vLLM pods on queue length (see above).
8. **Put a gateway in front** (Azure API Management) for keys, rate and token limits and usage counting.

### What you see on a managed API (Azure OpenAI example)

On a managed service you only get the outside view; the queue and KV cache belong to the provider.

- **Azure Monitor metrics:** Microsoft recommends **Time to Response** (first token, streaming), **Time to Last Byte** (whole response), **Time Between Tokens** and **Normalized Time to First Byte**, plus token counts, requests and the prompt cache match rate. Tokens per second, Time to Response and Time Between Tokens aren't available for Standard deployments ([Microsoft Learn](https://learn.microsoft.com/azure/foundry/openai/monitor-openai-reference)).
- **In each response:** the `usage` block gives prompt, completion and cached token counts; headers such as `x-ratelimit-remaining-requests` and `x-ratelimit-remaining-tokens` show how much of your rate limit is left ([Microsoft Learn](https://learn.microsoft.com/azure/foundry/openai/how-to/quota)).
- **Prompt caching is automatic** for supported models once the first 1,024 tokens of a prompt are identical; `cached_tokens` in the usage block shows hits ([Microsoft Learn](https://learn.microsoft.com/en-us/azure/ai-foundry/openai/how-to/prompt-caching)). Keep long shared content, like a document, at the start of the prompt.
- **No timings in the response.** Time it yourself: with streaming on, record when you sent the request and when the first chunk arrived. That is your real time to first token, network included, which is what users feel.

### Client code (7.5)

The client matters too. A new TLS session costs a few dozen milliseconds, so reuse connections (the OpenAI SDK does this for you). For bulk, latency-insensitive work, use **asynchronous** jobs that return results to a webhook later. Text streams fine over HTTP; live voice and video need two-way connections, **WebSockets** for loosely structured data like audio, or **gRPC** for strict service-to-service schemas.

## Code

[`s2a.production`](../src/s2a/production.py): `desired_replicas` (KEDA-style), `cold_start_seconds`, `expected_failures`, `network_ms`, and a minute-by-minute `simulate_autoscaling` that the [widget](https://ankitrgupta1.github.io/silicon-to-agents/widgets/autoscaling.html) mirrors exactly.

```python
from s2a.production import simulate_autoscaling, summarize, traffic_profile

day = traffic_profile(bursty=True)
for delay in (0, 35):
    run = simulate_autoscaling(day, cold_start_min=8, scale_down_delay_min=delay)
    print(delay, summarize(run[600:1080]))   # 10:00-18:00: queueing vs replica-hours
```

## Numbers that matter

| What | Value | Source |
|---|---|---|
| HPA default scale-down stabilization window | 300 s (scale-up: 0 s) | [HPA API reference](https://docs.redhat.com/en/documentation/openshift_container_platform/4.22/html/autoscale_apis/horizontalpodautoscaler-autoscaling-v2) |
| GPU interruptions | ~1 per 50,000 GPU-hours | Kiely (2026), 7.3.3, from Llama 3 |
| Network latency | ~5 ms per time zone, one way | Kiely (2026), 7.3.2 |
| Bursty day, delay 0 vs 35 min | ~10× less queueing for ~29% more replica-hours | `simulate_autoscaling` |

## Current consensus (as of 2026-12)

- Autoscale LLM servers on engine metrics (queue depth, KV usage, latency), commonly with KEDA or a purpose-built autoscaler, not on CPU.
- Cold starts are dominated by weight loading for big models; teams keep warm capacity and cache images, weights and compiled engines close to the GPUs.
- Canary rollouts over blue-green; multi-region active-active for large services.

## What changed

- 2026-12: Added *Managed API or your own GPUs* (pay as you go vs PTUs vs self-hosting) and *Setting it up yourself*, with an animated self-hosted-stack widget.
- 2026-12: First version, from a voice study session on book chapter 7 (autoscaling, cold starts, observability, multi-region, Azure OpenAI metrics), with the rest of the chapter summarised and an interactive autoscaling widget.

## Open questions

- How far can predictive (schedule- or forecast-based) scaling replace reactive scaling for LLM traffic?
- What is the right autoscaling signal for disaggregated prefill and decode pools?

## Resources

- Philip Kiely, *Inference Engineering* (Baseten Books, 2026), chapter 7 (B, P)
- vLLM, [Production metrics](https://docs.vllm.ai/en/latest/usage/metrics.html) (P)
- vLLM production stack, [Autoscaling with KEDA](https://docs.vllm.ai/projects/production-stack/en/latest/use_cases/autoscaling-keda.html) (P)
- Kubernetes, [Horizontal Pod Autoscaling](https://kubernetes.io/docs/concepts/workloads/autoscaling/horizontal-pod-autoscale/) (B)
- Microsoft, [Use the NVIDIA GPU Operator with AKS](https://learn.microsoft.com/azure/aks/nvidia-gpu-operator) (P)
- vLLM, [Using Kubernetes](https://docs.vllm.ai/en/stable/deployment/k8s/) (P)
- Microsoft, [Azure OpenAI monitoring data reference](https://learn.microsoft.com/azure/foundry/openai/monitor-openai-reference) (P)

## Check yourself

Try each one before opening the answer.

**1. Why is CPU usage a bad signal for autoscaling a vLLM pod, and what would you use instead?**

<details>
<summary>Answer</summary>

The model's work happens on the GPUs; the CPU only handles HTTP, tokenizing and scheduling. The GPUs can be saturated, with a growing queue, while CPU usage stays low, so a CPU-based autoscaler would never add replicas. Use engine signals instead: requests waiting (`vllm:num_requests_waiting`), KV-cache usage, or latency such as p95 time to first token.

</details>

**2. What usually dominates a big model's cold start, and name two ways to shrink it.**

<details>
<summary>Answer</summary>

Loading the weights: tens to hundreds of gigabytes. Load them from a cache in the same datacenter rather than a remote hub or bucket, use quantized (smaller) weights, keep warm spare nodes, and scale up ahead of known peaks so the cold start happens before users arrive.

</details>

**3. Traffic comes in 10-minute spikes every 40 minutes. Why might a short scale-down delay make users wait more, and what does a longer one cost?**

<details>
<summary>Answer</summary>

With a short delay, the autoscaler removes replicas in the quiet gap between spikes, so each new spike has to wait for fresh replicas to cold-start, and requests queue every time. A delay longer than the gap keeps replicas warm through it, so spikes are served immediately, but you pay for those replicas while they sit idle between spikes.

</details>

**4. On Azure OpenAI, how do you get your real time to first token?**

<details>
<summary>Answer</summary>

Azure Monitor's Time to Response metric gives the service-side view (not for Standard deployments). For what users actually feel, time it in your own client: stream the response and measure from sending the request to receiving the first chunk, which includes the network. Each response also gives token counts in `usage` and rate-limit headroom in the `x-ratelimit-*` headers, but no timings.

</details>

**5. On Azure OpenAI pay as you go, are you sharing GPUs with other customers? What changes with PTUs, and with your own GPUs?**

<details>
<summary>Answer</summary>

Yes: with pay as you go (Standard), your requests are batched on Microsoft's shared capacity. Your data stays separate, but busy periods can slow you down, and rate limits apply. PTUs reserve a fixed slice of capacity for you, so latency is steadier, but you pay for it whether you use it or not. With your own GPUs you run the whole stack yourself (AKS, GPU Operator, vLLM, router, Prometheus, KEDA, gateway): full control and visibility, and all the operating work and idle cost.

</details>
