---
id: hardware.datacenter-physics
title: "Datacenter Physics: Power, Cooling and Reliability"
layer: 00-hardware
pathways: [practitioner]
level: intro
prereqs: [hardware.gpu-architecture]
status: evolving
last_reviewed: 2026-12-14
review_every_days: 90
---

# Datacenter Physics: Power, Cooling and Reliability

## TL;DR

Power is now often a bigger limit on AI than chips. A GB200 NVL72 rack draws about 120–140 kW, several times what data-centre racks were built for, so it needs liquid cooling, and large campuses need hundreds of megawatts delivered to one spot. Operators are signing long-term grid contracts, building on-site gas generation, and backing nuclear restarts and new reactors. Because power is the constraint, efficiency is increasingly measured in tokens per watt. And at this scale hardware fails often (Meta saw an unexpected interruption about every three hours on 16,384 GPUs), so deployments are designed around failure.

## Intuition

A single modern AI rack uses about as much electricity as a hundred homes, in a cabinet the size of a fridge. Almost all of that power turns into heat that has to be carried away. The country as a whole may have enough electricity; the problem is getting a city's worth of it to one site, quickly.

## How it works

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart TB
  subgraph SRC["Power sources"]
    direction LR
    GR["Grid<br/>long-term contracts"]:::neutral
    GAS["On-site gas<br/>turbines · fuel cells"]:::memory
    NUC["Nuclear<br/>restarts · SMRs"]:::net
    REN["Solar · wind<br/>batteries"]:::cache
    GR ~~~ GAS ~~~ NUC ~~~ REN
  end
  SRC --> FAC["Substation → facility<br/>PUE = total power ÷ IT power"]:::neutral
  FAC --> RACK["<b>GB200 NVL72 rack · ~120–140 kW</b><br/>about a hundred homes' worth"]:::compute
  RACK -- "nearly all of it becomes heat" --> CP["Cold plates on every CPU and GPU"]:::cache
  CP --> CDU["Rack manifolds → liquid-to-liquid heat exchanger"]:::cache
  CDU --> OUT["Facility cooling · towers, dry coolers, chillers"]:::neutral
  classDef compute fill:#dbe7ff,stroke:#2f6feb,stroke-width:1px,rx:12,ry:12,color:#0b1f44
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef net fill:#ece2ff,stroke:#8250df,stroke-width:1px,rx:12,ry:12,color:#2a124f
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
  classDef idle fill:#f6f8fa,stroke:#c1c8cf,stroke-width:1px,rx:12,ry:12,color:#59636e,stroke-dasharray:4 3
  style SRC fill:#f6f8fa,stroke:#d1d9e0,color:#59636e,rx:16,ry:16
```

*From power plant to heat rejection. A modern AI rack draws as much as a hundred homes, and nearly all of it leaves as heat through a liquid loop.*

### Racks got much hotter

Typical data-centre racks draw around 20 kW, H100-based racks over 40 kW, and GB200 and GB300 NVL72 racks 120–140 kW ([Tom's Hardware](https://www.tomshardware.com/uk/tech-industry/artificial-intelligence/nvidia-aims-to-solve-ais-water-consumption-problems-with-direct-to-chip-cooling-claims-300x-improvement-with-closed-loop-systems)). A DGX B200 server alone is rated at about 14.3 kW ([NVIDIA](https://www.nvidia.com/en-us/data-center/dgx-b200/)).

### Liquid cooling

Air can't carry that much heat away. In an NVL72, liquid runs up and down the rack through manifolds and through cold plates attached to every CPU and GPU ([NVIDIA DGX GB200 guide](https://docs.nvidia.com/dgx/dgxgb200-user-guide/hardware.html)); rack-level liquid-to-liquid heat exchangers pass the heat to the building's cooling system. Liquid cooling also lets chips run harder within the same power.

### Getting the power

- **Grid contracts.** Most power still comes from the grid, under long-term deals, but large new connections can take years because local lines and substations weren't built for gigawatt loads.
- **On-site gas.** To avoid the wait, some build their own generation, fed by pipeline gas. Texas permitted SpaceX's Starbase computing site in November 2026 for 35 gas turbines and about 750 MW ([Blockspace](https://blockspace.media/insight/spacex-bloom-energy-fuel-cells/)), and SpaceX has also filed for about 4.3 GW of Bloom Energy fuel cells there, which convert natural gas to electricity without burning it ([Bloomberg Tax](https://news.bloombergtax.com/texas-brief/spacex-to-use-bloom-energy-systems-at-huge-texas-data-center-1)).
- **Nuclear.** Microsoft signed a 20-year agreement with Constellation to restart Three Mile Island Unit 1 (renamed the Crane Clean Energy Center); AWS contracted 960 MW from Talen's Susquehanna plant ([EIA](https://www.eia.gov/todayinenergy/detail.php?id=63304)) and later expanded it to 1.9 GW ([Trellis](https://trellis.net/article/amazon-google-meta-and-microsoft-go-nuclear/)); Google signed with Kairos Power for small modular reactors due between 2030 and 2035 ([Fortune](https://fortune.com/2024/11/21/tech-nuclear-energy-google-microsoft-amazon-ai/)).
- **Solar, wind and batteries.** Cheap and quick to build, but they need storage or backup for round-the-clock loads.

So: grid deals now, gas as the quick fix, nuclear as the long-term bet.

### Efficiency: tokens per watt

When power, not chips, is the constraint, the useful measure is tokens per second per watt (tokens per joule), or tokens per megawatt for a whole site. Lower precision (FP8, FP4) does more work per unit of energy, which is part of why it matters. Vendors now market this directly: NVIDIA claims up to 10× more tokens per megawatt for Vera Rubin NVL72 than GB200 NVL72 on one reasoning-model benchmark ([NVIDIA](https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/)); treat such vendor figures as best cases.

**PUE** (power usage effectiveness) is total facility power divided by IT power; the difference is cooling and power conversion. A site's power budget divided by PUE and rack power sets how many racks it can run.

### Reliability at scale

Failure rates add up with the number of parts. During a 54-day Llama 3 pre-training snapshot on 16,384 H100s, Meta recorded 466 job interruptions, 419 of them unexpected; about 78% of the unexpected ones were attributed to confirmed or suspected hardware issues ([Llama 3 paper](https://arxiv.org/abs/2407.21783)). That is one unexpected interruption roughly every three hours. Faulty GPUs (including NVLink) caused 30.1% and HBM3 memory 17.2% ([Tom's Hardware](https://www.tomshardware.com/tech-industry/artificial-intelligence/faulty-nvidia-h100-gpus-and-hbm3-memory-caused-half-of-the-failures-during-llama-3-training-one-failure-every-three-hours-for-metas-16384-gpu-training-cluster)), and Meta still kept effective training time above 90%.

Big deployments therefore assume failure and design for it:

1. **Spare capacity:** keep extra GPUs or servers ready to swap in.
2. **Health checks:** continuously test for memory errors, overheating and slow links, and pull bad hardware before it causes trouble.
3. **Checkpoints (training):** save progress regularly so a crash loses minutes, not days. Young's rule of thumb puts the best interval near √(2 × checkpoint cost × mean time between interruptions).
4. **Redundancy (inference):** run several replicas across servers and regions, below full load, so the survivors can absorb a failed one.
5. **Small blast radius:** a failure in one big multi-node group can stall the whole group, so keep failure domains small.

**A worked example.** A model is served on 10 servers of 8 GPUs, one tensor-parallel replica each. One GPU on server 4 starts throwing memory errors; since all 8 GPUs work on every token, the whole server stalls.

```mermaid
%%{init: {'sequence': {'wrap': true, 'width': 118, 'actorMargin': 14}}}%%
sequenceDiagram
  autonumber
  participant H as Health checks
  participant LB as Load balancer
  participant S4 as Server 4 (bad GPU)
  participant S as Servers 1–3, 5–10
  participant SP as Spare server
  S4->>H: memory errors reported
  H->>LB: mark server 4 unhealthy
  LB-->>S4: stop sending new requests
  LB->>S: retry in-flight requests (KV cache lost, prefill again)
  Note over S,SP: run at ~80% normally, so servers 1–3 and 5–10 absorb the extra load
  H->>SP: start spare, load weights (minutes)
  SP->>LB: healthy, add to pool
  Note over S4: sent for repair
```

*One GPU fails in a 10-server deployment. Users mid-reply see a short pause while their request is retried elsewhere; everyone else notices nothing.*

Requests that fail with a server error are generally not billed, and a retry handled behind the scenes is billed once. Grey areas: if your own app retries, that's a new billable request, and a lost prefix cache can mean the retry is charged at the full input rate. Rules differ by provider.

## Code

[`s2a.power`](../src/s2a/power.py): rack power from GPU count and overhead, racks a facility can support given PUE, and tokens per joule and kWh per million tokens.

```python
from s2a.power import rack_kw, racks_supported

rack_kw(72, 1200)                   # ~121 kW, close to an NVL72's rating
racks_supported(100, 120, pue=1.2)  # ~694 such racks in a 100 MW site
racks_supported(100, 20, pue=1.2)   # vs ~4,166 old 20 kW racks
```

[`s2a.reliability`](../src/s2a/reliability.py): interruption rates from cluster size, safe utilization for failover headroom, and checkpoint trade-offs.

```python
from s2a.reliability import hours_between, max_safe_utilization

hours_between(16_384, 419 / 54 / 16_384)   # ~3.1 hours, as in Llama 3 training
max_safe_utilization(10)                   # 0.9: ten replicas can absorb one failure
```

## Numbers that matter

| Thing | Power | Source (checked 2026-12) |
|---|---|---|
| Typical older rack | ~20 kW | [Tom's Hardware](https://www.tomshardware.com/uk/tech-industry/artificial-intelligence/nvidia-aims-to-solve-ais-water-consumption-problems-with-direct-to-chip-cooling-claims-300x-improvement-with-closed-loop-systems) |
| DGX B200 server | ~14.3 kW | [NVIDIA](https://www.nvidia.com/en-us/data-center/dgx-b200/) |
| GB200 / GB300 NVL72 rack | 120–140 kW | [Tom's Hardware](https://www.tomshardware.com/uk/tech-industry/artificial-intelligence/nvidia-aims-to-solve-ais-water-consumption-problems-with-direct-to-chip-cooling-claims-300x-improvement-with-closed-loop-systems) |
| SpaceX Starbase gas turbines (permitted) | ~750 MW | [Blockspace](https://blockspace.media/insight/spacex-bloom-energy-fuel-cells/) |

## Current consensus (as of 2026-12)

- New frontier deployments are liquid-cooled and power-limited.
- On-site generation and nuclear agreements are now normal parts of data-centre planning.
- Tokens per watt is becoming a headline metric alongside raw throughput.

## What changed

- 2026-12: First version, written from study sessions filling a gap in *Inference Engineering* (Kiely, 2026). Cost per token is covered in [Inference cost](../06-inference/inference-cost.md).
- 2026-12: Added *Reliability at scale*: failure rates, how deployments plan for failure, a failover walkthrough and billing notes.

## Open questions

- How fast can grid upgrades and new generation keep up with planned AI campuses?

## Resources

- U.S. EIA, [*Data centers and nuclear power purchase agreements*](https://www.eia.gov/todayinenergy/detail.php?id=63304) (2024) (P)
- NVIDIA, [*DGX GB200 user guide: hardware*](https://docs.nvidia.com/dgx/dgxgb200-user-guide/hardware.html) (P)
- Llama Team, [*The Llama 3 Herd of Models*](https://arxiv.org/abs/2407.21783) (2024), section 3.3.4 on reliability (P)
- NVIDIA, [*Blackwell platform and liquid cooling*](https://blogs.nvidia.com/blog/blackwell-platform-water-efficiency-liquid-cooling-data-centers/) (B)

## Check yourself

Try each one before opening the answer.

**1. Why do NVL72-class racks need liquid cooling?**

<details>
<summary>Answer</summary>

They draw about 120–140 kW, several times the ~20 kW older racks were designed for, and nearly all of it becomes heat. Air can't remove that much from such a small space, so cold plates on every chip carry the heat into a liquid loop.

</details>

**2. If a country generates plenty of electricity, why is power still a bottleneck?**

<details>
<summary>Answer</summary>

The problem is delivery to one location: a single campus can need hundreds of megawatts to a gigawatt, and local lines and substations weren't built for that. Upgrades take years, so operators build on-site generation, sit next to power plants, or choose places with spare capacity.

</details>

**3. Why does tokens per watt matter more now?**

<details>
<summary>Answer</summary>

When a site's power budget is the binding limit, more tokens per watt means more output from the same power. That favours efficient hardware and lower precision, and it is how operators compare systems within a fixed power envelope.

</details>

**4. One GPU fails on one of ten servers serving a model. What happens to users mid-reply, and why were the servers running at ~80%?**

<details>
<summary>Answer</summary>

Health checks mark the server unhealthy and the load balancer stops sending it work. Users mid-reply lose their KV cache, so their requests are retried on other servers, which prefill again and carry on; they see a short pause. The other servers ran below full load precisely so they'd have headroom to absorb the failed server's traffic while a spare is brought up.

</details>
