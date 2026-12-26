---
id: hardware.interconnects
title: "Interconnects: NVLink, InfiniBand and Ethernet"
layer: 00-hardware
pathways: [practitioner]
level: intermediate
prereqs: [hardware.gpu-architecture, distributed.parallelism]
status: evolving
last_reviewed: 2026-12-26
review_every_days: 120
---

# Interconnects: NVLink, InfiniBand and Ethernet

## TL;DR

GPUs talk over three levels of link: NVLink inside a server, NVLink stretched across a rack on NVL72 systems, and a network (InfiniBand or Ethernet) between servers that is roughly 20 times slower per GPU. Both networks use **RDMA**, so a network card can write straight into another machine's GPU memory without the CPU. InfiniBand is lossless by design; AI Ethernet (RoCE, Spectrum-X, Ultra Ethernet) now matches its speed. The rule for splitting a model: the slower the link, the less chatty the split you put across it.

## Intuition

Inside a server, GPUs share a private motorway (NVLink). Between servers they use the public road network, which is much narrower. You arrange work so that the constant back-and-forth happens on the motorway and only occasional hand-offs use the roads.

## How it works

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart TB
  subgraph L1["1 · Inside a server"]
    direction LR
    a1["GPU"]:::compute <== "NVLink via NVSwitch<br/>900 GB/s per GPU (Hopper)" ==> a2["GPU"]:::compute
  end
  subgraph L2["2 · Across a rack (NVL72)"]
    direction LR
    b1["72 GPUs"]:::compute <== "NVLink switch trays<br/>1.8 TB/s per GPU (Blackwell)" ==> b2["one NVLink domain"]:::net
  end
  subgraph L3["3 · Between servers and racks"]
    direction LR
    c1["Server A"]:::neutral <-- "InfiniBand or Ethernet (RoCE)<br/>~400–800 Gb/s per GPU = 50–100 GB/s" --> c2["Server B"]:::neutral
  end
  L1 ~~~ L2 ~~~ L3
  classDef compute fill:#dbe7ff,stroke:#2f6feb,stroke-width:1px,rx:12,ry:12,color:#0b1f44
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef net fill:#ece2ff,stroke:#8250df,stroke-width:1px,rx:12,ry:12,color:#2a124f
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
  classDef idle fill:#f6f8fa,stroke:#c1c8cf,stroke-width:1px,rx:12,ry:12,color:#8c959f,stroke-dasharray:4 3
  style L1 fill:#f6f8fa,stroke:#d1d9e0,color:#59636e,rx:16,ry:16
  style L2 fill:#f6f8fa,stroke:#d1d9e0,color:#59636e,rx:16,ry:16
  style L3 fill:#f6f8fa,stroke:#d1d9e0,color:#59636e,rx:16,ry:16
```

*The three levels of interconnect. Each step outward is slower, so the chattiest communication stays innermost.*

### NVLink and NVSwitch

Inside an 8-GPU server, every GPU plugs into NVSwitch chips that act like a central exchange, so any GPU reaches any other at full speed: 900 GB/s per GPU on Hopper ([NVIDIA H200](https://www.nvidia.com/en-us/data-center/h200/)) and 1.8 TB/s on Blackwell ([NVIDIA](https://docs.nvidia.com/multi-node-nvlink-systems/multi-node-tuning-guide/overview.html)). On a GB200 NVL72 the same fabric spans 72 GPUs in one rack.

### Between servers: the network

Each GPU typically gets its own network card at 400 Gb/s (about 50 GB/s) or 800 Gb/s, against 900 GB/s or more over NVLink.

**InfiniBand** is a network standard built for supercomputers. NVIDIA completed its $7 billion acquisition of Mellanox, the main maker of InfiniBand gear, on 27 April 2020 ([NVIDIA](https://nvidianews.nvidia.com/news/nvidia-completes-acquisition-of-mellanox-creating-major-force-driving-next-gen-data-centers)); the standard itself is open, but in practice InfiniBand today is bought from NVIDIA. Two features make it fast and predictable:

1. **Credit-based flow control.** The receiver tells the sender how much buffer space it has (credits), and the sender never sends more than that, so buffers never overflow and nothing is dropped. InfiniBand uses this at the link level to prevent packet loss from receiver buffer overflow ([IEEE 802.1 tutorial](https://grouper.ieee.org/groups/802/1/files/public/docs2014/new-dcb-crupnicoff-ibcreditstutorial-0314.pdf)).

![Animated, two panels. Top, InfiniBand: the receiver has room for 4 packets and grants 4 credits; the sender sends 4 and waits with no credits left; the receiver passes 2 packets on to GPU memory and returns 2 credits; the sender sends packets 5 and 6; all 6 arrive and nothing is dropped. Bottom, a lossy link without credits: the sender sends all 6 at once, the receiver's 4 slots fill, and the last 2 are dropped as they arrive and must be resent after a timeout](images/credit-flow.svg)

*InfiniBand's credit-based flow control: the receiver grants credits for the space it has, and the sender never sends more than that. Without credits, a burst overflows the buffer and the extra packets are lost (`s2a.interconnect.credit_flow` and `drop_tail`).*

2. **RDMA (remote direct memory access).** Normally incoming data goes to the CPU's operating system, which works out who it is for and copies it into place. With RDMA, the receiver registers a region of memory once and shares its address and an access key; each message then says "write this at address X", and the network card puts it there with no CPU work and no extra copies. **GPUDirect RDMA** does this straight into GPU memory.

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart TB
  subgraph N["Normal networking"]
    direction LR
    n1["Network card"]:::neutral --> n2["CPU and OS<br/>work out who it's for"]:::memory --> n3["Copy into<br/>a buffer"]:::memory --> n4["Copy to the<br/>destination"]:::memory
  end
  subgraph R["RDMA / GPUDirect RDMA"]
    direction LR
    r0["Set up once:<br/>register GPU memory,<br/>share address + key"]:::neutral -.-> r1["Network card"]:::net == "writes straight to<br/>address X in GPU memory" ==> r2[("GPU memory")]:::compute
  end
  N ~~~ R
  classDef compute fill:#dbe7ff,stroke:#2f6feb,stroke-width:1px,rx:12,ry:12,color:#0b1f44
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef net fill:#ece2ff,stroke:#8250df,stroke-width:1px,rx:12,ry:12,color:#2a124f
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
  classDef idle fill:#f6f8fa,stroke:#c1c8cf,stroke-width:1px,rx:12,ry:12,color:#8c959f,stroke-dasharray:4 3
  style N fill:#f6f8fa,stroke:#d1d9e0,color:#59636e,rx:16,ry:16
  style R fill:#f6f8fa,stroke:#d1d9e0,color:#59636e,rx:16,ry:16
```

*Why RDMA is fast: the CPU sets things up once, then the network card places each message directly in the receiving GPU's memory, with no CPU work and no extra copies.*

### Why RDMA isn't used everywhere

- **Trust:** it lets another machine write into your memory, which is fine between your own servers, not across the internet.
- **Setup cost:** memory must be registered and pinned ahead of time; worthwhile for big repeated transfers, not millions of short connections.
- **Network behaviour:** it works best when packets aren't dropped.
- **Software:** ordinary programs are written for normal sockets.

So it is used where it pays off: AI clusters, supercomputers, and storage inside data centres. Azure reported around 70% of its traffic was RDMA in 2023, mostly storage ([NSDI 2023](https://www.usenix.org/conference/nsdi23/presentation/bai)), and about 85% by November 2025 ([Microsoft](https://techcommunity.microsoft.com/blog/azurenetworkingblog/-/4468417)).

### Ethernet for AI

Modern Ethernet runs at the same 400–800 Gb/s and does RDMA through **RoCE** (RDMA over Converged Ethernet). The historical gap was behaviour under load: ordinary Ethernet drops packets when busy. AI Ethernet adds congestion signals before buffers overflow and spreads traffic across paths. NVIDIA sells Spectrum-X; the Ultra Ethernet Consortium released its open UEC 1.0 specification on 11 June 2025 ([Linux Foundation](https://www.linuxfoundation.org/press/uec-launches-spec-1.0)).

It works at very large scale: Meta chose RoCEv2 for most of its AI training capacity ([Meta, SIGCOMM 2024](https://engineering.fb.com/2024/08/05/data-center-engineering/roce-network-distributed-ai-training-at-scale/)), and in 2026 described MetaRoCE, a new RDMA transport that treats Ethernet as lossy rather than relying on pause frames to make it lossless ([Meta](https://engineering.fb.com/2026/08/24/networking-traffic/metaroce-rdma-transport-ai-ethernet/)). InfiniBand still tends to need less tuning; Ethernet is cheaper and has many suppliers.

### Why it matters for inference

| Communication | How chatty | Where it can go |
|---|---|---|
| Tensor parallelism (2 all-reduces per layer, every token) | Very | Inside a server or NVL72 rack only |
| Expert parallelism (all-to-all per MoE layer) | Heavy | Best network you have, ideally one NVLink domain |
| Pipeline parallelism (one hand-off per stage) | Light | Across servers |
| Disaggregation (ship a KV cache per request) | Bursty | Across servers; slow links delay the first token |

## Code

[`s2a.interconnect`](../src/s2a/interconnect.py): transfer and ring all-reduce times per link, tensor-parallel communication per step, and a toy comparison of credit-based (lossless) versus drop-tail (lossy) links.

```python
from s2a.interconnect import LINKS, transfer_seconds, tp_comm_seconds_per_step, credit_flow, drop_tail

transfer_seconds(2**30, LINKS["nic_400g"])                  # ~21 ms to ship a 1 GiB KV cache
tp_comm_seconds_per_step(8192, 80, 64, 8, LINKS["nic_400g"]) # ~18x slower than over NVLink
credit_flow(100, buffer=8, drain_per_tick=4)                # (25 ticks, 0 dropped)
drop_tail(100, buffer=8, drain_per_tick=4, send_per_tick=10)  # packets dropped
```

## Numbers that matter

| Link | Per-GPU bandwidth | Source (checked 2026-12) |
|---|---|---|
| NVLink, Hopper | 900 GB/s | [NVIDIA](https://www.nvidia.com/en-us/data-center/h200/) |
| NVLink, Blackwell / NVL72 | 1.8 TB/s | [NVIDIA](https://docs.nvidia.com/multi-node-nvlink-systems/multi-node-tuning-guide/overview.html) |
| 400 Gb/s network card | ~50 GB/s | [NVIDIA DGX B200](https://www.nvidia.com/en-us/data-center/dgx-b200/) |

## Current consensus (as of 2026-12)

- Scale-up (NVLink domains) keeps growing so that heavy communication never leaves one fabric.
- Scale-out networks are moving toward Ethernet, with RDMA transports designed to tolerate loss.

## What changed

- 2026-12-26: the credit-flow diagram is now animated, with a lossy link below it for contrast (`s2a.diagrams`).
- 2026-12: First version, written from study sessions filling a gap in *Inference Engineering* (Kiely, 2026).

## Open questions

- Will lossy-tolerant RDMA transports (MetaRoCE, Ultra Ethernet) make InfiniBand a niche for AI clusters?

## Resources

- Gangidi et al., [*RDMA over Ethernet for Distributed AI Training at Meta Scale*](https://engineering.fb.com/wp-content/uploads/2024/08/sigcomm24-final246.pdf) (SIGCOMM 2024) (P)
- Bai et al., [*Empowering Azure Storage with RDMA*](https://www.usenix.org/conference/nsdi23/presentation/bai) (NSDI 2023) (P)
- Ultra Ethernet Consortium, [*UEC Specification 1.0*](https://www.linuxfoundation.org/press/uec-launches-spec-1.0) (2025) (P)

## Check yourself

Try each one before opening the answer.

**1. How does InfiniBand avoid dropping packets?**

<details>
<summary>Answer</summary>

Credit-based flow control. The receiver grants credits equal to the buffer space it has, and the sender never sends more than its credits allow; as the receiver drains packets it returns credits. Since nothing is sent without room, buffers never overflow and nothing is dropped, so timing stays steady.

</details>

**2. What does RDMA remove from the data path, and why isn't it used for ordinary internet traffic?**

<details>
<summary>Answer</summary>

It removes the CPU and operating system: memory is registered once, and the network card writes each message straight to the stated address, with no extra copies. It isn't used on the internet because it lets another machine write into your memory (a trust problem), needs setup per memory region, works best on networks that don't drop packets, and ordinary software is written for normal sockets.

</details>

**3. Why does tensor parallelism stay inside a server while pipeline parallelism can cross servers?**

<details>
<summary>Answer</summary>

Tensor parallelism all-reduces partial results twice per layer for every token, so a link ~20x slower would dominate the step time. Pipeline parallelism only hands activations from one stage to the next, once per stage boundary, which the slower network handles fine. The slower the link, the less chatty the split you put across it.

</details>
