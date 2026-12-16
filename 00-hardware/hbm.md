---
id: hardware.hbm
title: High Bandwidth Memory (HBM)
layer: 00-hardware
pathways: [practitioner]
level: intermediate
prereqs: [hardware.gpu-architecture]
status: evolving
last_reviewed: 2026-12-09
review_every_days: 120
---

# High Bandwidth Memory (HBM)

## TL;DR

HBM is the GPU's main memory, where weights and KV caches live. It is fast because it is **wide**, not because each wire is fast: stacks of DRAM dies sit millimetres from the GPU on a silicon interposer, connected by 1,024 data wires per stack (2,048 with HBM4) running at moderate speed. It is scarce and expensive because only three companies make it, stacking is hard, and the advanced packaging it needs is a bottleneck.

## Intuition

Ordinary memory is a warehouse across town reached by a narrow road. HBM is a tall warehouse built right next door with a thousand doors opening into the kitchen. *Tall* because several memory dies are stacked; *next door* because the stack sits beside the GPU; *a thousand doors* because the connection is extremely wide.

## How it works

### How it's built

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart TB
  subgraph TOP["Side view of a GPU package"]
    direction LR
    subgraph ST["HBM stack"]
      direction TB
      d3["DRAM die"]:::memory
      d2["DRAM die · 8–16 in all"]:::memory
      d1["Base logic die"]:::neutral
      d3 --- d2 --- d1
    end
    GPU["GPU die<br/>SMs + memory controllers"]:::compute
    ST2["more HBM stacks<br/>(6 on an H200)"]:::memory
  end
  IP["<b>Silicon interposer</b> · very fine wiring<br/>1,024 data wires per stack (HBM3E) · 2,048 (HBM4)<br/>stack and GPU only millimetres apart"]:::net
  SUB["Package substrate → circuit board"]:::neutral
  ST ~~~ GPU ~~~ ST2
  TOP == "TSVs carry data down each stack;<br/>the interposer links stacks to the GPU" ==> IP
  IP --- SUB
  classDef compute fill:#dbe7ff,stroke:#2f6feb,stroke-width:1px,rx:12,ry:12,color:#0b1f44
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef net fill:#ece2ff,stroke:#8250df,stroke-width:1px,rx:12,ry:12,color:#2a124f
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
  classDef idle fill:#f6f8fa,stroke:#c1c8cf,stroke-width:1px,rx:12,ry:12,color:#8c959f,stroke-dasharray:4 3
  style TOP fill:#f6f8fa,stroke:#d1d9e0,color:#59636e,rx:16,ry:16
  style ST fill:#f6f8fa,stroke:#d1d9e0,color:#59636e,rx:16,ry:16
```

*How HBM is built: thin DRAM dies stacked and wired vertically through the silicon, sitting millimetres from the GPU on an interposer that carries an extremely wide bus.*

1. **Stacked dies.** 8 to 16 thin DRAM dies sit on a base logic die; HBM4 allows 4-high to 16-high stacks of up to 64 GB ([JEDEC JESD270-4 via All About Circuits](https://www.allaboutcircuits.com/news/jedec-officially-releases-hbm4-memory-standard)).
2. **Through-silicon vias (TSVs).** Tiny vertical holes through each die carry data up and down the stack.
3. **Interposer.** The stack and GPU sit side by side on a thin slice of silicon with wiring far finer than a circuit board. That is the only way to fit thousands of wires between two chips, and it is why HBM needs advanced packaging. JEDEC's newer SPHBM4 uses a narrower 512-bit interface so stacks can mount on cheaper organic substrates ([Tom's Hardware](https://www.tomshardware.com/pc-components/dram/jedec-releases-new-sphbm4-standard-to-slash-ai-memory-costs-narrow-512-bit-interface-enables-dropping-expensive-interposers-for-organic-substrates)).
4. **Many controllers.** The GPU has many memory controllers working independent channels at once, like many checkout lanes open; HBM4 doubles channels per stack from 16 to 32.

### Where the bandwidth comes from

Peak bandwidth is just **number of data wires × bits per second per wire ÷ 8**. The H200's six HBM3E stacks run at about 6.25 Gb/s per pin for 4.8 TB/s ([Tom's Hardware](https://www.tomshardware.com/news/nvidia-h200-gpu-announced)):

$$
6 \times 1{,}024 \text{ pins} \times 6.25 \text{ Gb/s} \div 8 \approx 4.8 \text{ TB/s}
$$

HBM4 doubles the width to 2,048 bits per stack and allows up to 8 Gb/s per pin, about 2 TB/s per stack.

**What sets the speed of one wire.** Each wire sends bits as voltage changes, timed by a clock. *Double data rate* sends a bit on both the rising and falling edge of the clock. Short, clean wires let the voltage flip quickly and still be read correctly. Faster wires come from better transmitter and receiver circuits (including equalization, which cleans up a blurred signal) and from **multi-level signalling**: GDDR6X uses four voltage levels (PAM4, 2 bits per symbol) and GDDR7 uses three (PAM3, 3 bits per 2 symbols), reaching up to 48 Gb/s per pin and 192 GB/s per device ([Tom's Hardware](https://www.tomshardware.com/pc-components/gpus/gddr7-graphics-memory-standard-published-by-jedec-next-gen-graphics-cards-to-get-up-to-192-gbs-of-bandwidth-per-device)).

### Wide and moderate beats narrow and fast

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart LR
  subgraph G["GDDR7 · narrow and fast"]
    direction TB
    g1["32 pins per device"]:::neutral --> g2["up to 48 Gb/s per pin<br/>PAM3: 3 levels"]:::compute --> g3["192 GB/s per device"]:::neutral
  end
  subgraph H["HBM · wide and moderate"]
    direction TB
    h1["1,024 pins per stack<br/>× 6 stacks (H200)"]:::neutral --> h2["~6.25 Gb/s per pin<br/>simple signalling"]:::memory --> h3["4.8 TB/s per GPU"]:::neutral
  end
  G ~~~ H
  classDef compute fill:#dbe7ff,stroke:#2f6feb,stroke-width:1px,rx:12,ry:12,color:#0b1f44
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef net fill:#ece2ff,stroke:#8250df,stroke-width:1px,rx:12,ry:12,color:#2a124f
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
  classDef idle fill:#f6f8fa,stroke:#c1c8cf,stroke-width:1px,rx:12,ry:12,color:#8c959f,stroke-dasharray:4 3
  style G fill:#f6f8fa,stroke:#d1d9e0,color:#59636e,rx:16,ry:16
  style H fill:#f6f8fa,stroke:#d1d9e0,color:#59636e,rx:16,ry:16
```

*Two routes to bandwidth. HBM keeps each wire slow and cool and adds thousands of them; graphics memory pushes a few wires very fast.*

Each HBM wire is *slower* than a gaming card's GDDR wire. Pushing a wire faster costs much more energy per bit and makes noise harder to manage: fine for a few hundred wires, not for thousands. So HBM keeps each wire moderate and adds lanes: a motorway with thousands of lanes at moderate speed moves more traffic than a few very fast lanes, and uses less power doing it.

### Peak versus achieved

The headline figure is the peak with every lane busy. Well-tuned kernels typically reach a large fraction of it; scattered small reads, DRAM refresh and row switching, and not issuing requests fast enough all leave lanes idle. Much of kernel tuning is closing the gap between peak and achieved bandwidth.

### Why HBM is scarce and expensive

- **Three suppliers.** SK hynix, Samsung and Micron make essentially all of it (all three helped write the HBM4 standard).
- **Yield.** A dozen thinned, drilled dies are stacked; one bad layer can waste the stack.
- **Packaging.** Joining HBM to the GPU on an interposer uses advanced packaging with limited capacity.
- **Demand.** Every AI accelerator needs several stacks, so HBM is one of the most expensive parts of a GPU and often limits how many get built.

### What's next: High Bandwidth Flash

SanDisk and SK hynix published the first High Bandwidth Flash (HBF) spec in August 2026: stacked NAND flash beside the processor, up to 512 GB per stack in grades of roughly 0.4–3.0 TB/s ([TechRadar](https://www.techradar.com/pro/sk-hynix-and-sandisk-reveal-first-specs-for-high-bandwidth-flash-but-dont-get-too-excited-you-probably-wont-be-able-to-buy-it-anytime-soon)). Flash keeps data without power and is far denser than DRAM, but has higher latency, so it targets huge read-mostly data such as model weights rather than replacing HBM. SanDisk has taped out its first HBF die, with samples planned for 2027 and mass production in 2028 ([TrendForce](https://www.trendforce.com/news/2026/08/14/news-sandisk-reportedly-tapes-out-first-hbf-product-targets-2027-samples-and-2028-production/)). Western Digital, by contrast, makes hard drives, and SanDisk (spun off from it) makes flash; neither makes DRAM.

## Code

[`s2a.hbm`](../src/s2a/hbm.py): peak bandwidth from pins and per-pin rate, HBM stacks, pins needed for a target bandwidth, and symbol rates for NRZ, PAM3 and PAM4. The tests reproduce the H200, HBM4 and GDDR7 figures above.

```python
from s2a.hbm import hbm_bandwidth, pins_needed

hbm_bandwidth(6, 1024, 6.25)   # 4.8e12 bytes/s: H200
hbm_bandwidth(1, 2048, 8)      # ~2e12: one HBM4 stack
pins_needed(4.8e12, 48)        # 800 pins at GDDR7 speed
pins_needed(4.8e12, 6.25)      # 6,144 pins at HBM speed
```

Lab notebook: planned.

## Numbers that matter

| Memory | Width | Per-pin rate | Bandwidth |
|---|---|---|---|
| HBM3E stack (H200) | 1,024 bits | ~6.25 Gb/s | ~0.8 TB/s per stack, 4.8 TB/s for six |
| HBM4 stack (JEDEC) | 2,048 bits | up to 8 Gb/s | up to ~2 TB/s per stack |
| GDDR7 device (JEDEC) | 32 bits | up to 48 Gb/s | up to 192 GB/s per device |

## Current consensus (as of 2026-12)

- HBM supply and advanced-packaging capacity are among the main limits on accelerator output.
- HBM4 is arriving with Rubin-generation GPUs; cheaper variants (SPHBM4) and flash-based tiers (HBF) are aimed at capacity and cost rather than peak speed.

## What changed

- 2026-12: First version, written from study sessions on *Inference Engineering* (Kiely, 2026), which covers HBM only briefly.

## Open questions

- Will flash-based tiers like HBF change how inference systems place weights versus KV cache?

## Resources

- JEDEC, *JESD270-4 HBM4* (summary: [All About Circuits](https://www.allaboutcircuits.com/news/jedec-officially-releases-hbm4-memory-standard)) (P)
- JEDEC, *JESD239 GDDR7* (summary: [Tom's Hardware](https://www.tomshardware.com/pc-components/gpus/gddr7-graphics-memory-standard-published-by-jedec-next-gen-graphics-cards-to-get-up-to-192-gbs-of-bandwidth-per-device)) (P)
- [*Sandisk Tapes Out Its First HBF Memory Die*](https://www.storagereview.com/news/sandisk-tapes-out-its-first-hbf-memory-die-targets-2027-for-inference-product-samples) (StorageReview, 2026) (B)

## Check yourself

Try each one before opening the answer.

**1. Where does HBM's bandwidth come from: faster wires or more wires?**

<details>
<summary>Answer</summary>

More wires. Each HBM stack has 1,024 data pins (2,048 for HBM4) at a moderate per-pin rate, and a GPU has several stacks, so thousands of wires transfer in parallel. Each wire is actually slower than a GDDR wire. Fitting that many wires is only possible because the stack sits millimetres from the GPU on a silicon interposer.

</details>

**2. Why not just make HBM's wires as fast as GDDR7's?**

<details>
<summary>Answer</summary>

Faster signalling costs much more energy per bit and makes noise harder to control. That's acceptable for a few hundred wires on a graphics card, but across thousands of HBM wires the power and heat would be prohibitive. Adding lanes at moderate speed gives more bandwidth for less power.

</details>

**3. Give two reasons HBM is scarce.**

<details>
<summary>Answer</summary>

Only three companies make it (SK hynix, Samsung, Micron); stacking many thinned dies is hard and one bad die can waste a stack; joining it to the GPU needs advanced interposer packaging with limited capacity; and every AI accelerator needs several stacks, so demand is enormous.

</details>
