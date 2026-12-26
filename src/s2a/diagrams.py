"""Specs for the animated diagrams on the site, drawn with :mod:`s2a.flowsvg`.

Each function returns a :class:`~s2a.flowsvg.Diagram`; ``TARGETS`` says where its SVG lives.
Rebuild them all with::

    python -m s2a.diagrams

The timings are for teaching, not measurements: they show the order of events and which
parts are busy, not real durations.
"""

from __future__ import annotations

import sys
from pathlib import Path

from s2a.flowsvg import Diagram

GPUS = 4
STAGE_LAYERS = ["layers 1–20", "layers 21–40", "layers 41–60", "layers 61–80"]
HEADS = ["heads 1–8", "heads 9–16", "heads 17–24", "heads 25–32"]
COLORS = ["req", "net", "warn", "tok"]


def _xs(n=GPUS, w=100, gap=18, left=13):
    return [left + i * (w + gap) for i in range(n)]


# ----------------------------------------------------------------------------- request path

def request_path() -> Diagram:
    d = Diagram(480, 714, loop=22.6,
                title="The life of a request, packet by packet",
                desc=("Your prompt travels from you through the app backend, the edge and the API gateway, which checks "
                      "keys and limits, to a router inside a Kubernetes cluster. The router skips the busy model copy "
                      "and picks the one with room and your prefix cached. That vLLM pod tokenizes and queues the "
                      "prompt, its GPUs run prefill, and the pod turns the first token back into text and streams it up "
                      "the same path. Then each decode step sends one more token back, until a stop token; the gateway "
                      "counts the tokens for billing."))
    X, W = 70, 340
    d.box("you", X, 14, W, 70, "You", "", top=True)
    d.box("app", X, 108, W, 50, "App backend", "the product's own servers")
    d.box("edge", X, 182, W, 50, "Edge", "e.g. Azure Front Door", kind="net")
    d.box("gw", X, 256, W, 50, "API gateway", "keys, rate and token limits", kind="net")
    d.group(14, 330, 452, 316, "Kubernetes cluster (e.g. AKS)")
    d.box("router", X, 356, W, 66, "Router (CPU node)", "picks a copy: load + cached prefix", kind="net",
          sub2="e.g. llm-d, NVIDIA Dynamo")
    d.box("pod1", 30, 456, 200, 56, "vLLM pod · copy 1", "tokenize · queue · batch", kind="compute")
    d.box("pod2", 250, 456, 200, 56, "vLLM pod · copy 2", "busy · no cached prefix", kind="memory")
    d.box("gpu1", 30, 570, 200, 56, "Its node's 8 GPUs", "prefill, then decode", kind="compute")
    d.box("gpu2", 250, 570, 200, 56, "8 GPUs", "full with other requests", kind="memory")

    d.edge("you", "app", step=1, both=True)
    d.edge("app", "edge", step=2, both=True)
    d.edge("edge", "gw", step=3, both=True)
    d.edge("gw", "router", step=4, both=True)
    d.edge("router", "pod1", step=5, both=True, sa=("bottom", 60 / W), sb="top")
    d.edge("router", "pod2", dashed=True, sa=("bottom", 280 / W), sb="top")
    d.edge("pod1", "gpu1", step=6, both=True)
    d.edge("pod2", "gpu2", dashed=True)
    # step 7: tokens come back up the same hops, so 1–6 are two-way and 7 sits beside them
    d.reveal('<text class="s m" x="256" y="101">↑ 7: tokens come back up</text>', 12.2)   # after the prompt has passed

    d.packet("you", "gw", t=0.4, dur=1.8, label="prompt", via_boxes=("app", "edge"))
    d.caption(0.3, 2.6, "Your prompt goes out through the app and the edge")
    d.glow("gw", 2.2, 2.2)
    d.caption(2.6, 4.8, "Gateway: checks your key, rate and token limits")
    d.packet("gw", "router", t=4.6, dur=0.5, label="prompt")
    d.glow("router", 5.1, 1.9)
    d.glow("pod2", 5.5, 1.5, color="memory")
    d.caption(4.8, 7.4, "Router: skips the busy copy, picks the one with your prefix")
    d.packet("router", "pod1", t=7.2, dur=0.5, label="prompt")
    d.glow("pod1", 7.7, 1.9)
    d.badge("pod1", 7.8, 1.8, "queued", color="warn", dx=-8, dy=70)
    d.caption(7.4, 9.8, "Pod: tokenizes it and queues it until memory is free")
    d.packet("pod1", "gpu1", t=9.7, dur=0.5, label="prefill")
    d.glow("gpu1", 10.2, 1.8)
    d.caption(9.8, 12.2, "GPUs: prefill reads the whole prompt in one pass")

    words = ["Here's", "your", "discharge", "summary:", "the", "patient…"]
    up = ("pod1", "router", "gw", "edge", "app")
    arrive = []
    for i in range(len(words)):
        t = 12.2 if i == 0 else 14.6 + (i - 1) * 0.7
        dur = 1.9 if i == 0 else 1.4
        if i:
            d.glow("gpu1", t - 0.3, 0.35)
        d.packet("gpu1", "you", t=t, dur=dur, color="tok", via_boxes=up)
        arrive.append(t + dur)
    d.badge("pod1", 12.4, 1.8, "detokenize", color="tok", dx=-112, dy=70)
    d.caption(12.2, 14.6, "7: the pod streams the first token back up")
    d.badge("you", arrive[0], 2.0, "time to first token", color="tok", dx=-6, dy=-2)
    d.badge("you", arrive[1], 2.2, "time between tokens", color="tok", dx=-6, dy=-2)
    d.caption(14.6, 18.8, "Decode: one pass per token for the whole batch")
    d.words(X + 18, 62, list(zip(words, arrive)))
    d.glow("gw", 19.0, 1.4)
    d.caption(18.8, 21.6, "Stop token: done. The gateway counts the tokens")

    d.still("1–6: out through the gateway; the router skips the busy copy;")
    d.still("the GPUs prefill. 7: tokens stream back up, one per decode step.")
    return d


# ----------------------------------------------------------------------------- tensor parallelism

def tensor_parallel() -> Diagram:
    d = Diagram(480, 344, loop=13.0,
                title="Tensor parallelism: one request on all four GPUs, every layer",
                desc=("Request A's input is copied to four GPUs. Each holds a quarter of every layer: GPU 0 runs "
                      "attention heads 1 to 8, GPU 1 heads 9 to 16, and so on, all on the same layer at the same time. "
                      "Each sends its partial result through the NVLink switch (NVSwitch) and gets back the full sum (an "
                      "all-reduce); then "
                      "each runs a quarter of the MLP and a second all-reduce finishes the layer on every GPU. The same "
                      "four GPUs then start layer 2: 80 layers means 160 all-reduces per token."))
    xs = _xs()
    d.box("x", 160, 12, 160, 40, "Request A", "", kind="neutral")
    for i, x in enumerate(xs):
        d.box(f"g{i}", x, 92, 100, 96, f"GPU {i}", HEADS[i], kind="compute", sub2="¼ of the MLP", top=True)
    d.box("ar", 13, 222, 454, 52, "NVSwitch: all-reduce", "each GPU sends its part, gets back the sum", kind="net")
    for i, x in enumerate(xs):
        gx = x + 50
        d.edge("x", f"g{i}", sa="bottom", sb="top", via=[(240, 72), (gx, 72)])
        d.edge(f"g{i}", "ar", sa="bottom", sb=("top", (gx - 13) / 454), both=True)

    def chips(t, dur):
        for i, x in enumerate(xs):
            d.reveal(f'<rect x="{x + 37}" y="160" width="26" height="22" rx="7" fill="var(--pk-req)"/>'
                     f'<text class="pk" x="{x + 50}" y="175.5" text-anchor="middle">A</text>', t, dur)
            d.glow(f"g{i}", t, dur)

    for i in range(GPUS):
        d.packet("x", f"g{i}", t=0.3, dur=0.6, color="req")
    chips(0.9, 2.5)
    d.caption(0.0, 3.4, "One request, all four GPUs, same layer: 8 heads each", y=302)
    for rnd, start in enumerate((3.4, 7.8)):
        for i in range(GPUS):
            d.packet(f"g{i}", "ar", t=start, dur=0.45, color="net")
        d.glow("ar", start + 0.45, 1.05)
        for i in range(GPUS):
            d.packet("ar", f"g{i}", t=start + 1.5, dur=0.45, label="sum" if i == 3 else "", color="net")
    d.caption(3.4, 6.0, "All-reduce 1: GPUs swap partials; each gets the full sum", y=302)
    chips(5.4, 2.4)
    d.caption(6.0, 8.5, "Then each runs its quarter of the MLP", y=302)
    d.caption(8.5, 11.0, "All-reduce 2: the layer is finished on every GPU", y=302)
    chips(9.9, 1.6)
    d.caption(11.0, 12.8, "Layers 2–80 the same, then the next token restarts", y=302)
    chips(11.6, 1.2)                           # layer 2 starts right away: no idle tail
    d.ticker(467, 36, [(0.0, 11.3, "layer 1 of 80"), (11.3, 13.0, "layers 2 … 80")], anchor="end")
    d.text(467, 36, "each of 80 layers", "t rm", anchor="end")
    d.still("One request is spread over all four GPUs, on every layer.")
    d.still("2 all-reduces per layer: 160 per token for 80 layers (NVSwitch).")
    return d


# ----------------------------------------------------------------------------- pipeline parallelism

def pipeline_parallel() -> Diagram:
    stage, work = 1.0, 0.85                    # a request spends 0.85 s computing, 0.15 s handing off
    crowd0, crowd_n = 10.0, 9
    names = "BCDEFGHIJ"
    loop = crowd0 + (crowd_n - 1) * stage + 0.3 + GPUS * stage + 0.35 + 0.6
    d = Diagram(480, 300, loop=round(loop, 1),
                title="Pipeline parallelism: a relay of layer groups",
                desc=("Four GPUs each hold a quarter of the layers, in order: layers 1 to 20, 21 to 40, 41 to 60 and 61 "
                      "to 80. A single request, A, is handed from GPU to GPU while the other three wait, and its next "
                      "token goes through all four stages again: with one request in flight, 75% of the GPU time is "
                      "idle (the bubble). Then requests B to J follow one after another, so every GPU is busy, each "
                      "on a different request, with a short hand-off per stage."))
    xs = _xs()
    d.box("req", 24, 12, 120, 40, "Requests", "", kind="neutral")
    d.box("out", 336, 12, 120, 40, "Tokens", "", kind="neutral")
    for i, x in enumerate(xs):
        d.box(f"p{i}", x, 84, 100, 84, f"GPU {i}", STAGE_LAYERS[i].replace("layers ", "layers\u00a0"), kind="compute",
              top=True)
    d.edge("req", "p0", sa=("bottom", 0.36), sb="top")
    for i in range(GPUS - 1):
        d.edge(f"p{i}", f"p{i + 1}", sa="right", sb="left")
    d.edge(f"p{GPUS - 1}", "out", sa="top", sb=("bottom", 0.53))
    d.edge(f"p{GPUS - 1}", "p0", sa="bottom", sb="bottom", via=[(xs[-1] + 50, 192), (xs[0] + 50, 192)], dashed=True)
    d.text(240, 210, "next token: through all four stages again", "m s", anchor="middle")

    occupied = []                              # (gpu, enter, leave) for the busy meter

    def run(name, color, t_enter, loop_back=False):
        """One pass of a request through the four stages, starting when it enters GPU 0."""
        for i, x in enumerate(xs):
            tin = t_enter + i * stage
            occupied.append((i, tin, tin + stage))
            d.reveal(f'<rect x="{x + 37}" y="136" width="26" height="22" rx="7" fill="var(--pk-{color})"/>'
                     f'<text class="pk" x="{x + 50}" y="151.5" text-anchor="middle">{name}</text>', tin, work)
            d.glow(f"p{i}", tin, work)
            if i < GPUS - 1:
                d.packet(f"p{i}", f"p{i + 1}", t=tin + work, dur=stage - work, color=color)
        t_out = t_enter + (GPUS - 1) * stage + work
        d.packet(f"p{GPUS - 1}", "out", t=t_out, dur=0.35, color=color)
        if loop_back:
            d.packet(f"p{GPUS - 1}", "p0", t=t_out, dur=stage - work + 0.35, label=name, color=color)
        return t_out

    d.packet("req", "p0", t=0.4, dur=0.3, label="A", color="req")
    t = run("A", "req", 0.7, loop_back=True)
    run("A", "req", t + stage - work + 0.35)
    for k, name in enumerate(names):
        start = crowd0 + k * stage
        color = COLORS[(k + 1) % len(COLORS)]
        d.packet("req", "p0", t=start, dur=0.3, label=name if k < 3 else "", color=color)
        run(name, color, start + 0.3)

    # busy meter: how many GPUs hold a request, in steps of constant value
    edges = sorted({0.0, loop} | {a for _, a, _ in occupied} | {b for _, _, b in occupied})
    spans = []
    for a, b in zip(edges, edges[1:]):
        mid = (a + b) / 2
        n = len({g for g, s0, s1 in occupied if s0 <= mid < s1})
        if spans and spans[-1][2] == n:
            spans[-1][1] = b
        else:
            spans.append([a, b, n])
    d.ticker(24, 240, [(a, b, f"GPUs busy: {n} of 4") for a, b, n in spans])
    d.caption(0.3, 4.9, "One request alone: only one GPU busy at a time", y=276)
    d.caption(4.9, 9.6, "Its next token goes through all four again: 75% idle", y=276)
    d.caption(9.6, 13.3, "Many requests in flight, each one stage behind the next", y=276)
    d.caption(13.3, 16.3, "Every GPU busy, each on a different request", y=276)
    d.caption(16.3, 19.3, "One short hand-off per stage: slower links are fine", y=276)
    d.caption(19.3, loop - 0.2, "No new requests: the pipeline drains", y=276)
    d.still("Each GPU holds a group of whole layers; requests are handed along.")
    d.still("1 request in flight: 75% idle (the bubble); 32 in flight: ≈9%.")
    return d



# ----------------------------------------------------------------------------- expert parallelism

def expert_parallel() -> Diagram:
    """Tokens travel to the GPUs holding their experts and back; the layer waits for the busiest GPU.
    Which GPU gets which token comes from s2a.parallel (round-robin placement of 256 experts on 8 GPUs)."""
    import numpy as np
    from s2a.parallel import place_experts, tokens_per_gpu

    placement = place_experts(256, 8)            # GPU g holds experts g, g+8, g+16, ...
    owner = {e: g for g, ex in enumerate(placement) for e in ex}
    names = "ABCD"
    rounds = [                                   # each token's top-2 experts
        ("balanced", {"A": [0, 9], "B": [17, 2], "C": [10, 3], "D": [24, 11]}),
        ("hot", {"A": [0, 9], "B": [8, 2], "C": [16, 3], "D": [0, 10]}),
    ]
    loads = [tokens_per_gpu(np.array(list(r.values())), placement)[:GPUS] for _, r in rounds]
    assert loads == [[2, 2, 2, 2], [4, 1, 2, 1]]
    # EPLB: copies of the busy experts 0 and 8 sit on GPUs 3 and 1, so D's and B's jobs move there
    eplb = {"A": [0, 1], "B": [1, 2], "C": [0, 3], "D": [3, 2]}

    d = Diagram(480, 470, loop=17.7,
                title="Expert parallelism: tokens travel to their experts",
                desc=("A mixture-of-experts layer with 256 experts spread over 8 GPUs (4 shown), 32 whole experts on "
                      "each. The router picks two experts per token; an all-to-all sends each token to the GPUs that "
                      "hold its experts, and a second all-to-all brings the results back to be combined. When the "
                      "jobs are spread evenly, all GPUs finish together. When popular experts sit on one GPU, it gets "
                      "four jobs and the others wait for it, because the layer ends only when the busiest GPU does. "
                      "A load balancer such as EPLB copies busy experts onto quieter GPUs to even it out."))
    xs = _xs()
    d.box("rt", 90, 12, 300, 56, "Router (runs on every GPU)", "each token picks its top-2 experts", kind="net")
    for g, x in enumerate(xs):
        ex = ", ".join(str(e) for e in placement[g][:3])
        d.box(f"g{g}", x, 134, 100, 100, f"GPU {g}", f"{ex} …", kind="compute", top=True)
    d.text(232, 88, "all-to-all: send out", "s m", anchor="end")
    d.text(467, 88, "4 of 8 GPUs, 32 experts each", "s m", anchor="end")
    d.box("cb", 13, 312, 454, 50, "All-to-all back to each token's GPU", "combine: weighted sum of its 2 experts", kind="neutral")
    for g, x in enumerate(xs):
        d.edge("rt", f"g{g}", sa="bottom", sb="top")
        d.edge(f"g{g}", "cb", sa="bottom", sb=("top", (x + 50 - 13) / 454))
    colour = dict(zip(names, COLORS))
    job = 0.7                                     # seconds per token-expert job, for teaching

    def run(t0, gpus_of):
        """gpus_of: token -> [gpu, gpu]. Returns the time the layer finishes."""
        queues = {g: [] for g in range(GPUS)}
        for k, tok in enumerate(names):          # one token at a time, so you see each split in two
            for g in gpus_of[tok]:
                d.packet("rt", f"g{g}", t=t0 + 0.3 * k, dur=0.6, color=colour[tok])
                queues[g].append(tok)
        t0 += 0.9
        start = t0 + 0.7
        end = start + job * max(len(q) for q in queues.values())
        for g, q in queues.items():
            x = xs[g]
            for i, tok in enumerate(q):
                d.reveal(f'<rect x="{x + 8 + i * 22}" y="{134 + 66}" width="18" height="22" rx="6" fill="var(--pk-{colour[tok]})"/>'
                         f'<text class="pk" x="{x + 17 + i * 22}" y="{134 + 81.5}" text-anchor="middle">{tok}</text>',
                         t0 + 0.6, start + job * (i + 1) - (t0 + 0.6))
            done = start + job * len(q)
            d.glow(f"g{g}", start, done - start)
            if end - done > 0.5:
                d.badge(f"g{g}", done, end - done, "waiting", color="warn", dx=-8, dy=86)
            for tok in q:
                d.packet(f"g{g}", "cb", t=done, dur=0.6, color=colour[tok])
        d.glow("cb", end + 0.6, 0.9)
        return end

    gpus = [{tok: [owner[e] for e in ex] for tok, ex in r.items()} for _, r in rounds]
    e1 = run(0.3, gpus[0])
    d.caption(0.0, 2.2, "Each token goes to the 2 GPUs holding its experts", y=400)
    d.caption(2.2, e1 + 1.6, "Even spread: 2 jobs each, the layer ends together", y=400)
    t2 = e1 + 1.9
    e2 = run(t2, gpus[1])
    d.caption(t2 - 0.2, t2 + 1.6, "Popular experts all on GPU 0: it gets 4 jobs", y=400)
    d.caption(t2 + 1.6, e2 + 1.6, "The rest wait: the layer ends when GPU 0 does", y=400)
    t3 = e2 + 1.9
    # EPLB: copy expert 0 to GPU 3 and expert 8 to GPU 1, then run the same tokens again
    for g, x in enumerate(xs):                   # anchors in the empty chip row, so copies don't cover the labels
        d.box(f"row{g}", x + 10, 200, 80, 22, "", "", kind="hidden")
    d.packet("row0", "row3", t=t3, dur=1.0, label="copy E0", color="warn", via_boxes=("row1", "row2"))
    d.packet("row0", "row1", t=t3 + 0.15, dur=0.5, label="copy E8", color="warn")
    for g, tag in ((3, "+E0"), (1, "+E8")):
        d.reveal(f'<text class="s" x="{xs[g] + 50}" y="{134 + 57}" text-anchor="middle" style="font-weight:700">'
                 f'{tag} copy</text>', t3 + 1.0, d.loop - t3 - 1.2)
    e3 = run(t3 + 1.3, eplb)
    d.caption(t3 - 0.2, t3 + 1.6, "EPLB copies busy experts 0 and 8 to GPUs 3 and 1", y=400)
    d.caption(t3 + 1.6, e3 + 1.6, "Same tokens, 2 jobs per GPU again", y=400)
    d.ticker(24, 430, [(0, t2 - 0.3, f"busiest GPU: {max(loads[0])} jobs"),
                       (t2 - 0.3, t3 - 0.3, f"busiest GPU: {max(loads[1])} jobs, so 2× slower"),
                       (t3 - 0.3, d.loop, "busiest GPU: 2 jobs")], cls="s")
    assert abs(d.loop - (e3 + 1.9)) < 0.15, e3 + 1.9
    d.still("1. Even spread: 2 jobs per GPU; the layer ends together.")
    d.still("2. Popular experts on GPU 0: 4 jobs there, layer 2× slower.")
    d.still("3. EPLB copies busy experts to quieter GPUs: 2 each again.")
    return d


# ----------------------------------------------------------------------------- one MoE layer

def moe_layer() -> Diagram:
    """One token through one MoE layer, twice: layer 1 and layer 2 pick different experts.
    The mixing weights come from s2a.moe.top_k_route."""
    import numpy as np
    from s2a.moe import top_k_route

    logits = np.array([[0.2, 1.5, 0.1, 1.1, -0.3, 0.4],     # layer 1
                       [1.6, 0.0, 0.9, 0.2, 0.3, -0.1]])    # layer 2
    idx, w = top_k_route(logits, k=2)
    picks = [[(int(e), round(float(p), 2)) for e, p in zip(i, ww)] for i, ww in zip(idx, w)]
    assert picks == [[(1, 0.6), (3, 0.4)], [(0, 0.67), (2, 0.33)]]

    d = Diagram(480, 528, loop=14.4,
                title="Inside one MoE layer: the router picks 2 experts per token",
                desc=("A token's hidden state goes through attention, which every token shares. The router gives each "
                      "of the experts a score and keeps the top two: in layer 1, expert 2 with weight 0.6 and expert 4 "
                      "with weight 0.4. Only those two run, plus a shared expert that some models always use; the "
                      "other experts do no work for this token but are still stored. Their outputs are added with the "
                      "weights. In layer 2 the same token is routed afresh and picks experts 1 and 3."))
    cx = 188
    d.box("tok", cx - 100, 12, 200, 40, "Token “sky”", "", kind="neutral")
    d.box("att", cx - 130, 78, 260, 44, "Attention", "shared by every token", kind="compute")
    d.box("rt", cx - 130, 150, 260, 50, "Router", "a score for every expert", kind="net")
    ex_x = [12 + i * 60 for i in range(6)]
    for i, x in enumerate(ex_x):
        d.box(f"e{i}", x, 240, 52, 64, f"E{i + 1}", "", kind="idle", top=True)
    d.box("sh", 380, 240, 88, 64, "Shared", "always on", kind="cache", top=True)
    d.box("sum", cx - 90, 346, 180, 44, "Σ weighted + shared", "", kind="neutral")
    d.box("nx", cx - 100, 416, 200, 40, "Next layer", "", kind="neutral")
    d.edge("tok", "att")
    d.edge("att", "rt")
    for i in range(6):
        d.edge("rt", f"e{i}", sa="bottom", sb="top")
        d.edge(f"e{i}", "sum", sa="bottom", sb="top")
    d.edge("att", "sh", sa="right", sb="top", via=[(424, 100)])
    d.edge("sh", "sum", sa="bottom", sb="right", via=[(424, 368)])
    d.edge("sum", "nx")

    def layer(t0, n, chosen, scores):
        d.ticker(cx + 108, 37, [(t0, t0 + 6.9, f"layer {n}")], cls="s")
        d.packet("tok", "att", t=t0, dur=0.45, color="req")
        d.glow("att", t0 + 0.45, 0.9)
        d.packet("att", "rt", t=t0 + 1.35, dur=0.4, color="req")
        d.glow("rt", t0 + 1.75, 1.1)
        for i, sc in enumerate(scores):              # the router's raw score for every expert
            d.reveal(f'<text class="s" x="{ex_x[i] + 26}" y="{240 + 48}" text-anchor="middle">{sc:g}</text>',
                     t0 + 1.9, 1.45)
        for e, wt in chosen:
            x = ex_x[e]
            d.packet("rt", f"e{e}", t=t0 + 2.85, dur=0.5, color="req")
            d.glow(f"e{e}", t0 + 3.35, 1.3, color="compute")
            d.reveal(f'<rect x="{x + 6}" y="{240 + 32}" width="40" height="22" rx="7" fill="var(--pk-req)"/>'
                     f'<text class="pk" x="{x + 26}" y="{240 + 47.5}" text-anchor="middle">{wt:.2f}'.rstrip("0") + '</text>',
                     t0 + 3.35, 2.6)
            d.packet(f"e{e}", "sum", t=t0 + 4.65, dur=0.5, color="req")
        d.packet("att", "sh", t=t0 + 1.35, dur=0.9, color="tok")
        d.glow("sh", t0 + 3.35, 1.3)
        d.packet("sh", "sum", t=t0 + 4.65, dur=0.5, color="tok")
        d.glow("sum", t0 + 5.15, 0.8)
        d.packet("sum", "nx", t=t0 + 5.95, dur=0.4, color="req")

    (a1, w1), (b1, w2) = picks[0]
    layer(0.3, 1, picks[0], logits[0])
    d.caption(0.2, 1.75, "Every token goes through the same attention", y=490)
    d.caption(1.75, 3.35, "Router: a score per expert; softmax over the top 2", y=490)
    d.caption(3.35, 5.9, f"Only E{a1 + 1} ({w1}), E{b1 + 1} ({w2}) and the shared expert run", y=490)
    d.caption(5.9, 7.2, "The other four stay idle; the outputs are added", y=490)
    (a2, _), (b2, _) = picks[1]
    layer(7.2, 2, picks[1], logits[1])
    d.caption(7.2, 10.5, "Next layer: the same token is routed afresh", y=490)
    d.caption(10.5, 14.1, f"This time E{a2 + 1} and E{b2 + 1}. Every expert is still stored", y=490)
    d.still("1. Attention, then the router: softmax over its top 2 scores.")
    d.still(f"2. E{a1 + 1} ({w1}), E{b1 + 1} ({w2}) and the shared expert run; the rest idle.")
    d.still(f"3. Each layer routes afresh: layer 2 picks E{a2 + 1} and E{b2 + 1}.")
    return d


# ----------------------------------------------------------------------------- disaggregation

def disaggregation() -> Diagram:
    """Conditional disaggregation: who prefills where, the KV hand-off, and the planner resizing pools.
    Routing decisions come from s2a.disagg.route; layout names from s2a.disagg.xpyd."""
    from s2a.disagg import route, xpyd

    reqs = [("long prompt", 8000, 0, "req"), ("short prompt", 300, 0, "warn"), ("cached prompt", 6000, 5800, "net")]
    where = [route(n, c) for _, n, c, _ in reqs]
    assert where == ["remote", "local", "local"]
    before, after = xpyd(5, 3), xpyd(4, 4)

    d = Diagram(480, 566, loop=19.2,
                title="Disaggregated serving: prefill and decode on separate GPUs",
                desc=("A router sends a long prompt with nothing cached to the prefill pool, which builds its KV cache "
                      "and first token and ships both GPU to GPU (with NIXL) to the decode pool, which streams the rest "
                      "of the reply in big batches. A short prompt, or one whose prefix is already cached, goes straight "
                      "to the decode pool, which prefills it itself, since shipping a cache isn't free. When prompts get "
                      "shorter, the planner moves an engine from prefill to decode: 5P3D becomes 4P4D."))
    d.box("in", 140, 12, 200, 40, "New requests", "", kind="neutral")
    d.box("rt", 60, 78, 360, 56, "Router", "prefill elsewhere only if long and uncached", kind="net")
    d.box("pre", 14, 170, 214, 170, "Prefill pool", "compute-bound", kind="neutral", top=True)
    d.box("dec", 252, 170, 214, 170, "Decode pool", "memory-bound, big batches", kind="neutral", top=True)
    slots = [(0, 0), (1, 0), (2, 0), (0, 1), (1, 1)]
    for i, (c, r) in enumerate(slots):
        d.box(f"p{i}", 24 + c * 68, 226 + r * 50, 58, 40, f"P{i + 1}", "", kind="compute")
    for i, (c, r) in enumerate(slots[:3]):
        d.box(f"d{i}", 262 + c * 68, 226 + r * 50, 58, 40, f"D{i + 1}", "", kind="memory")
    d.box("slot", 262, 276, 58, 40, "", "", kind="hidden")
    d.box("out", 252, 412, 214, 40, "Streamed reply", "", kind="neutral")
    d.box("pl", 14, 412, 214, 56, "Planner", "resizes the pools", kind="cache")
    d.edge("in", "rt")
    d.edge("rt", "pre", sa=("bottom", (132 - 60) / 360), sb=("top", (132 - 14) / 214))
    d.edge("rt", "dec", sa=("bottom", (348 - 60) / 360), sb=("top", (348 - 252) / 214))
    d.edge("pre", "dec", sa="bottom", sb=("bottom", (305 - 252) / 214), via=[(121, 374), (305, 374)])
    d.edge("dec", "out", sa=("bottom", 0.75), sb=("top", 0.75))
    d.edge("pl", "pre", sa=("top", 0.2), sb=("bottom", 0.2), dashed=True)
    d.text(124, 157, "long, uncached", "s m", anchor="end")
    d.text(356, 157, "short or cached", "s m")
    d.text(213, 401, "KV cache + first token (NIXL)", "s m", anchor="middle")

    def stream(t, n=4):
        for k in range(n):
            d.packet("dec", "out", t=t + k * 0.45, dur=0.4, color="tok")

    # 1. long, uncached: prefill pool, then the KV hand-off
    def name(lab, col, t):
        d.badge("in", t, 1.6, lab, color=col, dx=12 + 10 + 7.2 * len(lab), dy=20)

    lab, _, _, col = reqs[0]
    name(lab, col, 0.1)
    d.packet("in", "rt", t=0.3, dur=0.45, color=col)
    d.glow("rt", 0.75, 0.9)
    d.packet("rt", "pre", t=1.65, dur=0.45, color=col)
    d.glow("p2", 2.1, 1.6)
    d.badge("p2", 2.2, 1.4, "prefill", color=col, dx=0, dy=64)
    d.packet("pre", "dec", t=3.7, dur=1.2, label="KV + token 1", color="net")
    d.glow("d0", 4.9, 2.4)
    stream(5.0)
    d.caption(0.2, 1.65, "A long prompt with nothing cached…", y=500)
    d.caption(1.65, 3.7, "…is prefilled in the prefill pool", y=500)
    d.caption(3.7, 5.0, "Its KV cache and first token go GPU to GPU", y=500)
    d.caption(5.0, 7.0, "The decode pool streams the rest of the reply", y=500)
    # 2 and 3. short, or mostly cached: straight to decode, which prefills it itself
    for (lab, _, _, col), t0, eng, busy in ((reqs[1], 7.2, "d1", 1.2), (reqs[2], 10.0, "d2", 1.8)):
        name(lab, col, t0 if eng == "d2" else t0 - 0.2)
        d.packet("in", "rt", t=t0, dur=0.45, color=col)
        d.glow("rt", t0 + 0.45, 0.7)
        d.packet("rt", "dec", t=t0 + 1.15, dur=0.45, color=col)
        d.glow(eng, t0 + 1.6, busy)
        stream(t0 + 1.9, 3)
    d.badge("d1", 8.85, 1.0, "prefills here", color="warn", dx=20, dy=64)
    d.badge("d2", 11.7, 1.2, "prefix cached", color="net", dx=0, dy=64)
    d.caption(7.0, 10.0, "A short prompt goes straight to decode: no copy", y=500)
    d.caption(10.0, 12.9, "So does one whose prefix is already cached", y=500)
    # 4. the planner resizes the pools
    d.glow("pl", 12.9, 1.4)
    d.packet("pl", "pre", t=13.1, dur=0.5, color="tok")       # the planner acts on the pools
    d.reveal('<rect x="262" y="276" width="58" height="40" rx="11" fill="var(--fl-idle)" stroke="var(--st-idle)" stroke-dasharray="4 3"/>',
             13.6, 1.4)
    d.packet("p4", "slot", t=14.0, dur=1.0, label="engine", color="warn")
    d.reveal('<rect x="92" y="276" width="58" height="40" rx="11" fill="var(--fl-idle)" stroke="var(--st-idle)" stroke-dasharray="4 3"/>',
             14.0, d.loop - 14.0 - 0.1)
    d.reveal('<rect x="262" y="276" width="58" height="40" rx="11" fill="var(--fl-memory)" stroke="var(--st-memory)"/>'
             '<text class="t" x="291" y="301" text-anchor="middle">D4</text>', 15.0, d.loop - 15.0 - 0.1)
    end = d.loop - 0.25                        # counts reset with the boxes, not after them
    d.ticker(24, 330, [(0, 14.0, "5 engines"), (14.0, end, "4 engines")], cls="s")
    d.ticker(262, 330, [(0, 15.0, "3 engines"), (15.0, end, "4 engines")], cls="s")
    d.ticker(240, 534, [(0, 15.0, f"layout: {before}"), (15.0, end, f"layout: {after}")], cls="s", anchor="middle")
    d.caption(12.9, 14.0, "Prompts got shorter: the planner sees it", y=500)
    d.caption(14.0, d.loop - 0.2, f"It moves an engine to decode: {before} → {after}", y=500)
    d.still("1. Long, uncached: prefill pool, then KV copied to decode.")
    d.still("2. Short or cached: straight to decode, which prefills it.")
    d.still(f"3. The planner resizes the pools: {before} → {after}.")
    return d


# ----------------------------------------------------------------------------- prefill, then decode

def prefill_decode() -> Diagram:
    """Prefill pushes the whole prompt through in one pass; decode makes one token per pass,
    each pass reading all the weights and the KV cache and adding one entry."""
    from s2a.roofline import linear_layer_intensity

    prompt = ["Why", "is", "the", "sky", "blue", "?"]
    reply = ["Air", "scatters", "blue", "light", "most", "…"]
    # maths per byte of weights ≈ tokens per pass: a 4,096-token prompt is compute-bound, decode is not
    assert round(linear_layer_intensity(1, 4096, 4096)) == 1
    assert linear_layer_intensity(4096, 4096, 4096) > 295          # an H100's ~295 FLOPs per byte

    d = Diagram(480, 484, loop=13.0,
                title="Prefill, then decode",
                desc=("A six-token prompt goes through the model in one pass (prefill): every layer sees all six "
                      "tokens at once, the weights are read once for all of them, and the KV cache fills with six "
                      "entries. The first reply token comes out at the end of prefill, the time to first token. Then "
                      "decode makes one token per pass: the new token goes back in, the pass reads all the weights "
                      "and the whole KV cache, adds one entry, and produces the next token. One weight read for six "
                      "tokens keeps the GPU's maths busy; one weight read per token leaves it waiting on memory."))
    d.box("in", 140, 12, 200, 40, "Prompt", "", kind="neutral")
    d.box("tk", 140, 76, 200, 44, "Tokenizer", "text → 6 tokens", kind="neutral")
    d.box("w", 14, 150, 104, 84, "Weights", "all layers", kind="memory", top=True)
    d.box("m", 140, 150, 200, 84, "Model", "every layer, one pass", kind="compute", top=True)
    d.box("kv", 362, 150, 104, 84, "KV cache", "", kind="cache", top=True)
    d.box("out", 140, 274, 200, 40, "Reply", "", kind="neutral")
    d.edge("in", "tk")
    d.edge("tk", "m")
    d.edge("w", "m", sa="right", sb="left")
    d.edge("m", "kv", sa="right", sb="left", both=True)
    d.edge("m", "out")
    d.edge("out", "m", sa="left", sb=("left", 0.85), via=[(128, 294), (128, 221)], dashed=True)

    def cell(i, t):                              # one KV entry: 6 per row, built as tokens pass
        x, y = 368 + (i % 6) * 16, 190 + (i // 6) * 18
        d.reveal(f'<rect x="{x}" y="{y}" width="12" height="13" rx="3" fill="var(--pk-tok)"/>', t, d.loop - t - 0.25)

    # prefill
    d.packet("in", "tk", t=0.3, dur=0.45, color="req")
    d.glow("tk", 0.75, 0.7)
    for i in range(len(prompt)):
        d.packet("tk", "m", t=1.45 + 0.07 * i, dur=0.45, color="req")
    d.packet("w", "m", t=1.45, dur=0.5, label="weights", color="warn")
    d.glow("m", 1.95, 1.3)
    for i in range(len(prompt)):
        cell(i, 2.05 + 0.15 * i)
    t = 3.3
    d.packet("m", "out", t=t, dur=0.45, label="token 1", color="req")
    d.badge("out", t + 0.45, 1.8, "time to 1st token", color="req", dx=136, dy=26)
    words = [(reply[0], t + 0.45)]
    # decode: one token per pass
    step = 1.55
    for s in range(1, len(reply)):
        t0 = 4.2 + (s - 1) * step
        d.packet("out", "m", t=t0, dur=0.45, color="req")
        d.packet("w", "m", t=t0 + 0.05, dur=0.45, color="warn")
        d.packet("kv", "m", t=t0 + 0.05, dur=0.45, color="tok")
        d.glow("m", t0 + 0.5, 0.5)
        d.packet("m", "kv", t=t0 + 1.0, dur=0.3, color="tok")
        cell(len(prompt) + s - 1, t0 + 1.3)
        d.packet("m", "out", t=t0 + 1.0, dur=0.4, color="req")
        words.append((reply[s], t0 + 1.4))
    d.words(140, 346, [(w, 0.0) for w in ["Reply:"]] + words, cls="t")
    end = 4.2 + (len(reply) - 1) * step
    d.ticker(240, 226, [(1.45, 3.3, f"prefill: {len(prompt)} tokens"), (4.2, end, "decode: 1 token")],
             cls="s", anchor="middle")
    d.ticker(24, 384, [(1.45, 4.2, f"1 weight read for all {len(prompt)} tokens (real prompts: thousands)"),
                       (4.2, end + 0.4, "1 weight read per token: decode waits on memory")], cls="s")
    d.caption(0.0, 1.45, "The prompt is split into tokens", y=420)
    d.caption(1.45, 3.3, "Prefill: all 6 tokens go through every layer at once", y=420)
    d.caption(3.3, 4.2, "The KV cache is full; the first token comes out", y=420)
    d.caption(4.2, 7.3, "Decode: the new token goes back in…", y=420)
    d.caption(7.3, end + 0.4, "…each pass reads all weights and the cache, adds 1", y=420)
    assert end + 0.4 <= d.loop - 0.2
    d.still("1. Prefill: the whole prompt in one pass builds the KV cache.")
    d.still("2. Decode: one token per pass, each reading all the weights")
    d.still("   and the whole KV cache, then adding one entry.")
    return d


# ----------------------------------------------------------------------------- batching

def batching() -> Diagram:
    """One weight read serves every user in the batch; users join and leave between steps.
    Step times are the memory floor from s2a.roofline (an 8B model in BF16 on one H100)."""
    from s2a.roofline import H100_SXM_BF16 as GPU, decode_step_lower_bound, max_tokens_per_second

    W, KV = 16e9, 0.5e9                          # 8B parameters × 2 bytes; one user's KV cache (~4k tokens)
    one_ms = decode_step_lower_bound(W, KV, GPU) * 1e3
    four_ms = decode_step_lower_bound(W, 4 * KV, GPU) * 1e3
    one_tps, four_tps = max_tokens_per_second(W, KV, 1, GPU), max_tokens_per_second(W, 4 * KV, 4, GPU)
    assert round(one_ms, 1) == 4.9 and round(four_ms, 1) == 5.4

    d = Diagram(480, 468, loop=14.4,
                title="Batching: one weight read serves every user",
                desc=(f"Each decode step reads all of the model's weights once (16 GB for an 8B model in BF16) and "
                      f"each user's own KV cache. With one user, a step takes about {one_ms:.1f} ms on an H100 and "
                      f"makes one token: about {one_tps:.0f} tokens a second. With four users the weights are still "
                      f"read once, the step takes about {four_ms:.1f} ms, and it makes four tokens: about "
                      f"{four_tps:.0f} a second in total. With continuous batching a user who finishes leaves and a "
                      f"waiting user joins at the next step. These are memory-floor estimates; real steps are slower."))
    ys = [104, 156, 208, 260]
    for i, y in enumerate(ys):
        d.box(f"u{i}", 14, y, 116, 44, f"User {i + 1}", "own KV cache", kind="neutral")
    d.box("u4", 14, 320, 116, 44, "User 5", "waiting", kind="idle")
    d.box("st", 182, 166, 140, 84, "Decode step", "", kind="compute", top=True)
    d.box("w", 362, 166, 104, 84, "Weights", "16 GB", kind="memory", top=True)
    d.text(240, 70, "one decode step on one GPU", "s m", anchor="middle")
    d.edge("w", "st", sa="left", sb="right")
    for i in range(4):
        d.edge(f"u{i}", "st", sa="right", sb=("left", 0.2 + 0.2 * i), both=True)
    d.edge("u4", "st", sa="right", sb=("bottom", 0.3), dashed=True)

    def step(t0, users, label_first=False):
        d.packet("w", "st", t=t0, dur=0.45, label="weights" if label_first else "", color="warn")
        for u in users:
            d.packet(f"u{u}", "st", t=t0, dur=0.45, color="req")
        d.glow("st", t0 + 0.45, 0.5)
        for u in users:
            d.packet("st", f"u{u}", t=t0 + 0.95, dur=0.4, color="tok")

    T = 1.5
    for s in range(3):
        step(0.3 + s * T, [0], label_first=(s == 0))
    t2 = 0.3 + 3 * T + 0.3
    for i in (1, 2, 3):                          # not in the batch yet
        d.reveal(f'<rect x="14" y="{ys[i]}" width="116" height="44" rx="11" fill="var(--fl-idle)" stroke="var(--st-idle)" '
                 f'stroke-dasharray="4 3" opacity=".85"/>', 0.0, t2 - 0.3)
    for s in range(3):
        step(t2 + s * T, [0, 1, 2, 3], label_first=(s == 0))
    t3 = t2 + 3 * T
    d.badge("u1", t3 - 0.1, 1.5, "done", color="tok", dx=-6, dy=-6)
    d.reveal('<rect x="14" y="156" width="116" height="44" rx="11" fill="var(--fl-idle)" stroke="var(--st-idle)" '
             'stroke-dasharray="4 3" opacity=".85"/>', t3 + 0.2, d.loop - t3 - 0.4)
    d.packet("u4", "st", t=t3 + 0.3, dur=0.5, label="joins", color="req")
    for s in range(2):
        step(t3 + 0.9 + s * T, [0, 2, 3, 4])
    end = t3 + 0.9 + 2 * T
    d.ticker(252, 238, [(0, t2 - 0.2, "batch of 1"), (t2 - 0.2, t3, "batch of 4"), (t3, d.loop, "batch of 4")],
             cls="s", anchor="middle")
    d.ticker(24, 400, [(0, t2 - 0.2, f"1 user: {one_ms:.1f} ms a step, ≈{one_tps:.0f} tokens/s"),
                       (t2 - 0.2, d.loop, f"4 users: {four_ms:.1f} ms a step, ≈{four_tps:.0f} tokens/s")], cls="s")
    d.text(467, 400, "memory floor, H100", "s m", anchor="end")
    d.caption(0.0, t2 - 0.2, "One user: every step reads all 16 GB for 1 token", y=436)
    d.caption(t2 - 0.2, t2 + 2.6, "Four users: the same weight read makes 4 tokens", y=436)
    d.caption(t2 + 2.6, t3, "Each step is a little slower: 4 caches to read", y=436)
    d.caption(t3, end + 0.3, "User 2 is done; user 5 joins at the next step", y=436)
    assert end + 0.3 <= d.loop
    d.still(f"1 user: {one_ms:.1f} ms a step, ≈{one_tps:.0f} tokens/s. 4 users share")
    d.still(f"one weight read: {four_ms:.1f} ms a step, ≈{four_tps:.0f} tokens/s (memory floor).")
    d.still("Users join and leave between steps (continuous batching).")
    return d


# ----------------------------------------------------------------------------- speculative decoding

def speculative() -> Diagram:
    """Two rounds: guesses checked in one big-model pass, kept up to the first mismatch.
    Which tokens are kept comes from s2a.speculative.greedy_verify."""
    from s2a.speculative import greedy_verify

    rounds = [(["the", "mat", "and", "purred"], ["the", "mat", "while", "it", "slept"]),
              (["it", "was", "fast", "asleep"], ["it", "was", "fast", "asleep", "."])]
    kept = [greedy_verify(g, p) for g, p in rounds]
    assert kept == [["the", "mat", "while"], ["it", "was", "fast", "asleep", "."]]

    d = Diagram(480, 420, loop=15.6,
                title="Speculative decoding: guess cheaply, check in one pass",
                desc=("Text so far: The cat sat on. A small guesser proposes four next tokens: the mat and purred. "
                      "The big model checks all four in one pass, one read of its weights, and gives its own pick at "
                      "every position: the mat while it slept. Comparing left to right, the and mat match, and does "
                      "not, so the engine keeps the mat, adds the big model's while, and drops the rest: three tokens "
                      "from one pass. In the second round all four guesses match, so the pass also yields a fifth, "
                      "bonus token. Plain decoding gives one token per pass."))
    d.box("g", 14, 44, 190, 52, "Guesser", "small draft model or heads", kind="net")
    d.box("b", 276, 44, 190, 52, "Big model", "checks all guesses at once", kind="compute")
    d.edge("g", "b", sa="right", sb="left")
    d.box("e", 14, 254, 452, 48, "Engine", "compare left to right; stop at the first mismatch", kind="neutral")
    cols = [104 + i * 73 for i in range(5)]
    d.text(14, 140, "guesses", "s m")
    d.text(14, 184, "big model", "s m")
    d.text(14, 228, "kept", "s m")
    d.text(466, 112, "green: guess kept · amber: big model's own", "s m", anchor="end")
    for c in cols:
        for y in (120, 164, 208):
            d.raw(f'<rect x="{c}" y="{y}" width="67" height="28" rx="8" fill="none" stroke="var(--st-idle)" stroke-dasharray="3 3"/>')

    def chip(i, y, word, t, dur, fill, cls="pk"):
        c = cols[i]
        d.reveal(f'<rect x="{c}" y="{y}" width="67" height="28" rx="8" fill="var(--{fill})"/>'
                 f'<text class="{cls}" x="{c + 33.5}" y="{y + 18.5}" text-anchor="middle">{word}</text>', t, dur)

    plain = ["The", "cat", "sat", "on"]
    line = [(w, 0.0) for w in plain]
    t0, R = 0.3, 7.4
    for r, ((guess, preds), keep) in enumerate(zip(rounds, kept)):
        t = t0 + r * R
        hold = R - 0.5
        d.glow("g", t, 0.9)
        for i, w in enumerate(guess):
            chip(i, 120, w, t + 0.3 + 0.15 * i, hold - 0.3 - 0.15 * i, "pk-net")
        d.packet("g", "b", t=t + 1.0, dur=0.6, color="net")
        d.glow("b", t + 1.6, 1.0)
        d.badge("b", t + 1.7, 1.4, "1 pass = 1 weight read", color="req", dx=0, dy=-8)
        for i, w in enumerate(preds):
            chip(i, 164, w, t + 2.6, hold - 2.6, "pk-req")
        d.glow("e", t + 3.2, 2.0)
        for i, w in enumerate(keep):
            ok = i < len(guess) and guess[i] == w
            colour = "pk-tok" if (ok or i == len(guess)) else "pk-warn"
            chip(i, 208, w, t + 3.3 + 0.45 * i, hold - 3.3 - 0.45 * i, colour)
            if w == ".":                              # no space before the full stop
                line[-1] = (line[-1][0] + ".", line[-1][1])
            else:
                line.append((w, t + 5.4))
        if len(keep) <= len(guess):                 # the guesses after the mismatch are dropped
            for i in range(len(keep), len(guess)):
                d.reveal(f'<line x1="{cols[i] + 6}" y1="134" x2="{cols[i] + 61}" y2="134" stroke="var(--pk-bad)" stroke-width="2.5"/>',
                         t + 3.3 + 0.45 * len(keep), hold - 3.3 - 0.45 * len(keep))
    d.words(14, 24, line, cls="t")
    n1, n2 = len(kept[0]), len(kept[1])
    d.ticker(24, 336, [(t0 + 3.3, t0 + R, f"{n1} tokens from 1 big-model pass (plain decoding: 1)"),
                       (t0 + R + 3.3, d.loop, f"{n2} tokens from 1 pass: all 4 kept, plus a bonus")], cls="s")
    c = [(0.0, 1.3, "A cheap guesser proposes the next 4 tokens"),
         (1.3, 2.9, "The big model checks all 4 in one pass"),
         (2.9, 4.1, "…giving its own pick at every position"),
         (4.1, 7.4, "Keep matches until the first miss; use its pick there"),
         (7.4, 10.3, "Next round: the guesses start after “while”"),
         (10.3, 15.3, "All 4 match: keep them, plus the bonus 5th token")]
    for a, b, s in c:
        d.caption(a, b, s, y=372)
    d.still("Guesses are checked in one big-model pass and kept up to the first")
    d.still(f"mismatch: {n1} tokens, then {n2} (all 4 + a bonus), instead of 1 a pass.")
    return d

TARGETS = {
    "06-inference/images/request-path.svg": request_path,
    "02-distributed/images/tensor-parallel.svg": tensor_parallel,
    "02-distributed/images/pipeline-parallel.svg": pipeline_parallel,
    "02-distributed/images/expert-parallel.svg": expert_parallel,
    "04-architectures/images/moe-layer.svg": moe_layer,
    "06-inference/images/disaggregation.svg": disaggregation,
    "06-inference/images/prefill-decode.svg": prefill_decode,
    "06-inference/images/batching.svg": batching,
    "06-inference/images/speculative-decoding.svg": speculative,
}


def build(root: str | Path = ".") -> list[Path]:
    """Write every diagram in ``TARGETS`` under ``root``; return the paths."""
    out = []
    for rel, make in TARGETS.items():
        p = Path(root) / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(make().render())
        out.append(p)
    return out


if __name__ == "__main__":  # pragma: no cover
    for p in build(sys.argv[1] if len(sys.argv) > 1 else "."):
        print("wrote", p)
