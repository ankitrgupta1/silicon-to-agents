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

from s2a.diagrams_apps import TARGETS as APPS
from s2a.diagrams_foundations import TARGETS as FOUNDATIONS
from s2a.diagrams_prereqs import TARGETS as PREREQS
from s2a.flowsvg import Diagram, _esc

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
    each pass reading all the weights and the KV cache and adding one entry per layer."""
    from s2a.roofline import linear_layer_intensity

    prompt = ["Why", "is", "the", "sky", "blue", "?"]
    reply = ["Air", "scatters", "blue", "light", "most", "…"]
    # maths per byte of weights ≈ tokens per pass: a 4,096-token prompt is compute-bound, decode is not
    assert round(linear_layer_intensity(1, 4096, 4096)) == 1
    assert linear_layer_intensity(4096, 4096, 4096) > 295          # an H100's ~295 FLOPs per byte

    d = Diagram(480, 496, loop=13.6,
                title="Prefill, then decode",
                desc=("A six-token prompt goes through the model in one pass (prefill): every layer sees all six "
                      "tokens at once, the weights are read once for all of them, and each layer's row of the KV "
                      "cache fills with six entries, layer after layer. The first reply token comes out at the end "
                      "of prefill, the time to first token. Then decode makes one token per pass: the new token goes "
                      "back in, the pass reads all the weights and the whole KV cache, adds one entry to each layer's "
                      "row, and produces the next token. One weight read for a whole prompt keeps the GPU's maths "
                      "busy; one weight read per token leaves it waiting on memory."))
    d.box("in", 140, 12, 200, 40, "Prompt", "", kind="neutral")
    d.box("tk", 140, 76, 200, 44, "Tokenizer", "text → 6 tokens", kind="neutral")
    d.box("w", 14, 150, 104, 84, "Weights", "all layers", kind="memory", top=True)
    d.box("m", 140, 150, 200, 84, "Model", "every layer, one pass", kind="compute", top=True)
    d.box("kv", 362, 150, 104, 84, "KV cache", "", kind="cache", top=True)
    d.text(414, 250, "a row per layer", "s m", anchor="middle")
    d.box("out", 140, 274, 200, 40, "Reply", "", kind="neutral")
    d.edge("in", "tk")
    d.edge("tk", "m")
    d.edge("w", "m", sa="right", sb="left")
    d.edge("m", "kv", sa="right", sb="left", both=True)
    d.edge("m", "out")
    d.edge("out", "m", sa="left", sb=("left", 0.85), via=[(128, 294), (128, 221)], dashed=True)

    def cell(layer, i):
        x, y = 368 + i * 9, 180 + layer * 15
        return f'<rect x="{x}" y="{y}" width="7" height="11" rx="2" fill="var(--pk-tok)"/>'

    def cells(layer, idx, t):
        d.reveal("".join(cell(layer, i) for i in idx), t, d.loop - t - 0.25)

    # prefill: all 6 tokens in one pass, the cache filling one layer (row) at a time
    d.packet("in", "tk", t=0.3, dur=0.45, color="req")
    d.glow("tk", 0.75, 0.7)
    d.packet("tk", "m", t=1.45, dur=0.45, color="req")
    d.packet("w", "m", t=1.45, dur=0.5, color="warn")
    d.glow("m", 1.95, 1.4)
    d.reveal("".join(f'<rect x="{153 + i * 30}" y="{150 + 48}" width="26" height="14" rx="4" fill="var(--pk-req)"/>'
                     for i in range(6)), 1.95, 1.4)
    for layer in range(3):
        cells(layer, range(6), 2.15 + 0.35 * layer)
    t = 3.35
    d.packet("m", "out", t=t, dur=0.45, label="token 1", color="req")
    d.badge("out", t + 0.45, 2.0, "time to 1st token", color="req", dx=136, dy=26)
    words = [(reply[0], t + 0.45)]
    # decode: one token per pass
    step, start = 1.5, 5.3
    for s in range(1, len(reply)):
        t0 = start + (s - 1) * step
        d.packet("out", "m", t=t0, dur=0.5, color="req")
        d.packet("w", "m", t=t0 + 0.05, dur=0.45, color="warn")
        d.packet("kv", "m", t=t0 + 0.05, dur=0.45, color="tok")
        d.glow("m", t0 + 0.5, 0.5)
        d.packet("m", "kv", t=t0 + 1.0, dur=0.3, color="tok")
        cells(0, [6 + s - 1], t0 + 1.3)
        cells(1, [6 + s - 1], t0 + 1.3)
        cells(2, [6 + s - 1], t0 + 1.3)
        d.packet("m", "out", t=t0 + 1.0, dur=0.4, color="req")
        words.append((reply[s], t0 + 1.4))
    d.words(140, 346, [("Reply:", 0.0)] + words, cls="t")
    end = start + (len(reply) - 1) * step
    d.ticker(240, 226, [(1.95, 3.35, "prefill: 6 tokens at once"), (start, end, "decode: 1 token")],
             cls="s", anchor="middle")
    d.ticker(24, 384, [(1.45, start, "1 weight read for all 6 tokens (real prompts: thousands)"),
                       (start, end + 0.4, "1 weight read per token: decode waits on memory")], cls="s")
    d.caption(0.0, 1.45, "The prompt is split into tokens", y=420)
    d.caption(1.45, 3.35, "Prefill: all 6 tokens go through every layer at once", y=420)
    d.caption(3.35, start, "The KV cache is filled; the first token comes out", y=420)
    d.caption(start, start + 3.0, "Decode: the new token goes back in…", y=420)
    d.caption(start + 3.0, end + 0.4, "…each pass reads all weights and the cache, adds 1", y=420)
    assert end + 0.4 <= d.loop - 0.2
    # the still shows the cache after prefill plus five decode steps
    d.still_draw("".join(cell(L, i) for L in range(3) for i in range(11)))
    d.still("1. Prefill: the whole prompt in one pass fills the KV cache.")
    d.still("2. Decode: one token per pass, each reading all the weights")
    d.still("   and the whole KV cache, then adding one entry per layer.")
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

    d = Diagram(480, 452, loop=15.2,
                title="Batching: one weight read serves every user",
                desc=(f"Each decode step reads all of the model's weights once (16 GB for an 8B model in BF16) and "
                      f"each user's own KV cache, which stays in GPU memory; only tokens move. With one user, a step "
                      f"takes about {one_ms:.1f} ms on an H100 and makes one token: about {one_tps:.0f} tokens a "
                      f"second. With four users the weights are still read once, the step takes about "
                      f"{four_ms:.1f} ms, and it makes four tokens: about {four_tps:.0f} a second in total. With "
                      f"continuous batching a user who finishes leaves and a waiting user joins at the next step. "
                      f"These are memory-floor estimates; real steps are slower."))
    ys = [70, 122, 174, 226]
    for i, y in enumerate(ys):
        d.box(f"u{i}", 14, y, 116, 44, f"User {i + 1}", "next token", kind="neutral")
    d.box("u4", 14, 290, 116, 44, "User 5", "waiting", kind="idle")
    d.box("st", 182, 132, 140, 84, "Decode step", "", kind="compute", top=True)
    d.box("w", 362, 132, 104, 84, "Weights", "16 GB", kind="memory", top=True)
    d.text(240, 36, "One GPU: weights and every user's KV cache", "s m", anchor="middle")
    d.text(240, 54, "stay in its memory; only tokens move", "s m", anchor="middle")
    d.edge("w", "st", sa="left", sb="right")
    for i in range(4):
        d.edge(f"u{i}", "st", sa="right", sb=("left", 0.2 + 0.2 * i), both=True)
    d.edge("u4", "st", sa="right", sb=("bottom", 0.3), dashed=True)

    def idle(i, t0, t1, label, sub):
        y = ys[i] if i < 4 else 290
        d.show(f'<rect x="14" y="{y}" width="116" height="44" rx="11" fill="var(--fl-idle)" stroke="var(--st-idle)" '
               f'stroke-dasharray="4 3"/><text class="t m" x="72" y="{y + 19}" text-anchor="middle">{label}</text>'
               f'<text class="s m" x="72" y="{y + 36}" text-anchor="middle">{sub}</text>', t0, t1)

    def step(t0, users, glow):
        d.packet("w", "st", t=t0, dur=0.45, color="warn")
        for u in users:
            d.packet(f"u{u}", "st", t=t0, dur=0.45, color="req")
        d.glow("st", t0 + 0.45, glow)
        for u in users:
            d.packet("st", f"u{u}", t=t0 + 0.45 + glow, dur=0.4, color="tok")

    T1, g1 = 1.5, 0.5                            # on screen, a batch-of-4 step is ~10% longer (5.4 vs 4.9 ms)
    T4, g4 = 1.5 * four_ms / one_ms, 0.5 * four_ms / one_ms
    for s in range(3):
        step(0.3 + s * T1, [0], g1)
    t2 = 0.3 + 3 * T1 + 0.3
    for i in (1, 2, 3):                          # not in the batch yet: idle from the very first frame
        idle(i, 0.0, t2 - 0.3, f"User {i + 1}", "not in batch")
    for s in range(3):
        step(t2 + s * T4, [0, 1, 2, 3], g4)
    t3 = t2 + 3 * T4
    idle(1, t3 + 0.2, d.loop, "User 2", "finished")
    d.packet("u4", "st", t=t3 + 0.3, dur=0.5, color="req")
    d.show('<rect x="14" y="290" width="116" height="44" rx="11" fill="var(--fl-neutral)" stroke="var(--st-neutral)"/>'
           '<text class="t" x="72" y="309" text-anchor="middle">User 5</text>'
           '<text class="s m" x="72" y="326" text-anchor="middle">next token</text>', t3 + 0.8, d.loop)
    for s in range(2):
        step(t3 + 0.9 + s * T4, [0, 2, 3, 4], g4)
    end = t3 + 0.9 + 2 * T4
    d.ticker(252, 204, [(0, t2 - 0.2, "batch of 1"), (t2 - 0.2, d.loop, "batch of 4")], cls="s", anchor="middle")
    d.ticker(24, 372, [(0, t2 - 0.2, f"1 user: {one_ms:.1f} ms a step, ≈{one_tps:.0f} tokens/s"),
                       (t2 - 0.2, d.loop, f"4 users: {four_ms:.1f} ms a step, ≈{four_tps:.0f} tokens/s")], cls="s")
    d.text(467, 372, "memory floor, H100", "s m", anchor="end")
    d.caption(0.0, t2 - 0.2, "One user: every step reads all 16 GB for 1 token", y=410)
    d.caption(t2 - 0.2, t2 + 2.6, "Four users: the same weight read makes 4 tokens", y=410)
    d.caption(t2 + 2.6, t3, "Each step is a little slower: 4 caches to read", y=410)
    d.caption(t3, end + 0.3, "User 2 is done; user 5 joins at the next step", y=410)
    assert end + 0.3 <= d.loop, end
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

    d = Diagram(480, 430, loop=17.0,
                title="Speculative decoding: guess cheaply, check in one pass",
                desc=("Text so far: The cat sat on. A small guesser proposes four next tokens: the mat and purred. "
                      "The big model checks all four in one pass, one read of its weights, and gives its own pick at "
                      "every position: the, mat, then while where the guess said and. The engine keeps the mat, adds "
                      "the big model's while, and drops and and purred; the big model's later picks are ignored, since "
                      "they assumed and. Three tokens from one pass. In the second round all four guesses match, so "
                      "the pass also yields a fifth, bonus token from the big model. Plain decoding gives one token "
                      "per pass."))
    d.box("g", 14, 44, 190, 52, "Guesser", "draft model or heads", kind="net")
    d.box("b", 276, 44, 190, 52, "Big model", "checks all at once", kind="compute")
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

    def chip_svg(i, y, word, fill, cls="pk", outline=False):
        c = cols[i]
        ring = (f'<rect x="{c - 2}" y="{y - 2}" width="71" height="32" rx="9" fill="none" stroke="var(--pk-bad)" '
                f'stroke-width="2.5"/>' if outline else "")
        return (f'<rect x="{c}" y="{y}" width="67" height="28" rx="8" fill="var(--{fill})"/>{ring}'
                f'<text class="{cls}" x="{c + 33.5}" y="{y + 18.5}" text-anchor="middle">{word}</text>')

    def strike(i):
        return f'<line x1="{cols[i] + 6}" y1="134" x2="{cols[i] + 61}" y2="134" stroke="var(--pk-bad)" stroke-width="2.5"/>'

    def round_svgs(guess, preds, keep):
        """(guess chips, pick chips, kept chips, marks after checking) for one round, as SVG fragments."""
        miss = len(keep) - 1 if len(keep) <= len(guess) else None
        g = [chip_svg(i, 120, w, "pk-net") for i, w in enumerate(guess)]
        p = [chip_svg(i, 164, w, "fl-idle" if miss is not None and i > miss else "pk-req",
                      cls="s m" if miss is not None and i > miss else "pk") for i, w in enumerate(preds)]
        k = [chip_svg(i, 208, w, "pk-tok" if i < len(guess) and guess[i] == w else "pk-warn") for i, w in enumerate(keep)]
        marks = []
        if miss is not None:
            marks = [chip_svg(miss, 120, guess[miss], "pk-net", outline=True),
                     f'<text class="t" x="{cols[miss] + 33.5}" y="{161}" text-anchor="middle" style="fill:var(--pk-bad)">≠</text>']
            marks += [strike(i) for i in range(miss, len(guess))]
        return g, p, k, marks, miss

    plain = ["The", "cat", "sat", "on"]
    line = [(w, 0.0) for w in plain]
    t0 = 0.3
    timing = [1.25, 1.0]                         # round 1 slower, so every caption gets 2 s or more
    starts = [t0, t0 + 7.4 * timing[0] + 0.2]
    ticks = []
    for r, ((guess, preds), keep) in enumerate(zip(rounds, kept)):
        f, t = timing[r], starts[r]
        R = 7.4 * f
        hold = R - 0.4
        g, p, k, marks, miss = round_svgs(guess, preds, keep)
        d.glow("g", t, 0.9 * f)
        for i, frag in enumerate(g):
            d.reveal(frag, t + 0.3 + 0.15 * i, hold - 0.3 - 0.15 * i)
        d.packet("g", "b", t=t + 1.0 * f, dur=0.6, color="net")
        d.glow("b", t + 1.6 * f, 1.0 * f)
        d.badge("b", t + 1.7 * f, 1.4 * f, "1 pass = 1 weight read", color="req", dx=0, dy=-8)
        for i, frag in enumerate(p):
            d.reveal(frag, t + 2.6 * f, hold - 2.6 * f)
        d.glow("e", t + 3.2 * f, 2.0 * f)
        ks = t + 3.3 * f
        for i, frag in enumerate(k):
            d.reveal(frag, ks + 0.45 * f * i, hold - (ks - t) - 0.45 * f * i)
        if marks:
            m = ks + 0.45 * f * miss
            d.reveal("".join(marks), m, hold - (m - t))
        for w in keep:
            if w == ".":                              # no space before the full stop
                line[-1] = (line[-1][0] + ".", line[-1][1])
            else:
                line.append((w, t + 5.4 * f))
        ticks.append((ks + 0.45 * f * len(keep), t + R))
    d.words(14, 24, line, cls="t", still_upto=len(plain) + len(kept[0]))
    n1, n2 = len(kept[0]), len(kept[1])
    d.ticker(24, 336, [(ticks[0][0], ticks[0][1], f"{n1} tokens from 1 big-model pass (plain decoding: 1)"),
                       (ticks[1][0], d.loop, f"{n2} tokens from 1 pass: all 4 kept, plus a bonus")], cls="s")
    s1, s2 = starts
    for a, b, txt in [(0.0, s1 + 1.6 * timing[0], "A cheap guesser proposes the next 4 tokens"),
                      (s1 + 1.6 * timing[0], s1 + 4.1 * timing[0], "The big model checks all 4 in one pass"),
                      (s1 + 4.1 * timing[0], s2, "Keep matches up to the first miss; use its pick there"),
                      (s2, s2 + 3.3, "Next round: the guesses start after “while”"),
                      (s2 + 3.3, d.loop - 0.3, "All 4 match: keep them, plus a bonus 5th token")]:
        assert b - a >= 2.0, (txt, b - a)
        d.caption(a, b, txt, y=372)
    # the still shows round 1 after checking
    g, p, k, marks, _ = round_svgs(*rounds[0], kept[0])
    d.still_draw("".join(g + p + k + marks))
    d.still("Round 1: “the mat” match, “and” doesn't: the big model's")
    d.still(f"“while” is used. {n1} tokens from one pass; all 4 matching gives {n2}.")
    return d


# ----------------------------------------------------------------------------- InfiniBand credits

def credit_flow() -> Diagram:
    """Credit-based flow control vs a lossy link: same 6 packets, a receiver with room for 4.
    Outcomes come from s2a.interconnect.credit_flow and drop_tail."""
    from s2a.interconnect import credit_flow as lossless, drop_tail

    N, ROOM, DRAIN = 6, 4, 2
    assert lossless(N, ROOM, DRAIN) == (3, 0)
    dropped = drop_tail(N, ROOM, DRAIN, send_per_tick=N)
    assert dropped == 2

    d = Diagram(480, 524, loop=19.0,
                title="InfiniBand credits: never send without room",
                desc=("Top: a credit-based link. The receiver has room for 4 packets and grants 4 credits. The "
                      "sender sends 4 and then has none left, so it waits. The receiver passes 2 packets on to GPU "
                      "memory and returns 2 credits, so the sender sends packets 5 and 6. Nothing is ever dropped. "
                      "Bottom: a lossy link with no credits. The sender sends all 6 at once; the receiver's 4 slots "
                      "fill, and the last 2 packets are dropped as they arrive. They are only resent after a "
                      "timeout, which is slow."))
    d.group(8, 26, 464, 212, "InfiniBand: credit-based flow control")
    d.group(8, 252, 464, 196, "Without credits (a lossy link)")

    def panel(p, y):
        d.box(f"s{p}", 24, y, 120, 84, "Sender", "", kind="net", top=True)
        d.box(f"r{p}", 300, y, 156, 84, "Receiver", f"room for {ROOM}", kind="compute", top=True)
        for i in range(ROOM):
            d.raw(f'<rect x="{312 + i * 35}" y="{y + 50}" width="30" height="24" rx="6" fill="none" '
                  f'stroke="var(--st-idle)" stroke-dasharray="3 3"/>')
        d.box(f"gpu{p}", 300, y + 110, 156, 40, "GPU memory", "", kind="memory")
        d.edge(f"r{p}", f"gpu{p}")
        d.edge(f"s{p}", f"r{p}", sa=("right", 0.35), sb=("left", 0.35))
    panel(1, 58)
    panel(2, 282)
    link2 = 282 + 0.35 * 84
    d.box("bin", 176, 392, 100, 40, "Dropped", "", kind="bad")      # overflow is refused at the receiver's door
    d.raw(f'<path class="edge dash" d="M285 {link2:.1f} L285 412 L280 412" stroke-dasharray="4 3"/>')
    d.edge("r1", "s1", sa=("left", 0.8), sb=("right", 0.8), dashed=True)
    d.text(222, 154, "credits", "s m", anchor="middle")

    def slot(p, i, t0, t1, n):
        y = 58 if p == 1 else 282
        d.reveal(f'<rect x="{312 + i * 35}" y="{y + 50}" width="30" height="24" rx="6" fill="var(--pk-req)"/>'
                 f'<text class="pk" x="{327 + i * 35}" y="{y + 66.5}" text-anchor="middle">{n}</text>', t0, t1 - t0)

    # top: credits
    d.packet("r1", "s1", t=0.3, dur=0.6, label=f"{ROOM} credits", color="tok")
    credits, c, t = [(0.0, 0.9, "credits: 0")], ROOM, 0.9
    arrive = {}
    for k in range(ROOM):                         # spend one credit per packet
        ts = 2.2 + 0.25 * k
        credits.append((t, ts, f"credits: {c}"))
        c -= 1; t = ts
        d.packet("s1", "r1", t=ts, dur=0.6, color="req")
        arrive[k + 1] = (k, ts + 0.6)
    credits.append((t, 5.5, "credits: 0"))
    d.badge("s1", 3.3, 2.1, "no credits: wait", color="warn", dx=0, dy=96)
    for k in range(2):                            # 2 move on, 2 credits come back
        d.packet("r1", "gpu1", t=4.4 + 0.2 * k, dur=0.4, color="req")
    d.packet("r1", "s1", t=4.9, dur=0.6, label="+2", color="tok")
    credits += [(5.5, 5.8, "credits: 2"), (5.8, 6.05, "credits: 1"), (6.05, 8.5, "credits: 0")]
    for k, n in enumerate((5, 6)):
        d.packet("s1", "r1", t=5.8 + 0.25 * k, dur=0.6, color="req")
        arrive[n] = (k, 6.4 + 0.25 * k)
    for k in range(2):
        d.packet("r1", "gpu1", t=7.4 + 0.2 * k, dur=0.4, color="req")
        d.packet("r1", "gpu1", t=8.4 + 0.2 * k, dur=0.4, color="req")
    d.packet("r1", "s1", t=7.9, dur=0.6, label="+2", color="tok")
    d.packet("r1", "s1", t=8.9, dur=0.6, label="+2", color="tok")
    credits += [(8.5, 9.5, "credits: 2"), (9.5, d.loop, "credits: 4")]
    leave = {1: 4.4, 2: 4.6, 3: 7.4, 4: 7.6, 5: 8.4, 6: 8.6}
    for n, (i, ta) in arrive.items():
        slot(1, i, ta, leave[n], n)
    d.ticker(84, 132, credits, cls="s", anchor="middle")
    d.show(f'<text class="s" x="24" y="226">{N} delivered · 0 dropped</text>', 9.0, d.loop)
    # bottom: no credits; the extra packets are dropped at the receiver's door
    t2 = 12.2
    for k in range(N):
        ts = t2 + 0.12 * k
        if k < ROOM:
            d.packet("s2", "r2", t=ts, dur=0.6, color="req")
            slot(2, k, ts + 0.6, t2 + 2.0 + 0.2 * (k // 2) * 5 + 0.2 * (k % 2), k + 1)
        else:
            d.packet("", "", t=ts, dur=0.6, color="req", pts=[(144, link2), (285, link2)])
            d.packet("", "", t=ts + 0.6, dur=0.5, color="bad", pts=[(285, link2), (285, 412), (278, 412)])
    for k in range(ROOM):
        d.packet("r2", "gpu2", t=t2 + 2.0 + 0.2 * (k // 2) * 5 + 0.2 * (k % 2), dur=0.4, color="req")
    d.badge("r2", t2 + 0.9, 1.1, "full!", color="bad", dx=0, dy=-8)
    d.badge("bin", t2 + 1.4, d.loop - t2 - 1.7, f"{dropped} lost: resent later", color="bad", dx=-106, dy=20)
    d.caption(0.0, 2.2, "The receiver has room for 4, so it grants 4 credits", y=474)
    d.caption(2.2, 4.4, "4 packets use up all 4 credits: the sender waits", y=474)
    d.caption(4.4, 7.2, "2 packets move on: 2 credits come back, 2 more go", y=474)
    d.caption(7.2, 9.6, "The receiver keeps draining; the credits flow back", y=474)
    d.caption(9.6, t2, f"All {N} delivered, none dropped: no overflow", y=474)
    d.caption(t2, t2 + 2.4, f"No credits: the sender blasts all {N} at once", y=474)
    d.caption(t2 + 2.4, d.loop - 0.3, f"Room for {ROOM}: {dropped} are dropped on arrival, resent later", y=474)
    d.still_draw(f'<text class="s" x="24" y="226">{N} delivered · 0 dropped</text>'
                 + "".join(f'<rect x="{312 + i * 35}" y="{282 + 50}" width="30" height="24" rx="6" fill="var(--pk-req)"/>'
                           for i in range(ROOM))
                 + f'<text class="s" x="166" y="417" text-anchor="end" style="fill:var(--pk-bad);font-weight:700">{dropped} dropped</text>')
    d.still(f"Credits: the sender only sends into free room, so all {N} arrive.")
    d.still(f"No credits: {N} sent at once into room for {ROOM}, so {dropped} are dropped.")
    return d


# ----------------------------------------------------------------------------- kernel fusion

def kernel_fusion() -> Diagram:
    """×2 then ×3 as two kernels (4 memory trips) or one fused kernel (2 trips).
    Trip counts from s2a.fusion.run_unfused/run_fused; bytes from elementwise_chain_bytes."""
    import numpy as np
    from s2a.fusion import elementwise_chain_bytes, run_fused, run_unfused
    from s2a.roofline import H100_SXM_BF16 as GPU

    x = np.arange(8.0)
    ops = [lambda v: v * 2, lambda v: v * 3]
    y1, moved1 = run_unfused(x, ops)
    y2, moved2 = run_fused(x, ops)
    assert np.array_equal(y1, y2) and (moved1 // x.size, moved2 // x.size) == (4, 2)
    n = 1_000_000_000                                   # a billion BF16 values
    gb = [elementwise_chain_bytes(n, 2, fused=f) / 1e9 for f in (False, True)]
    ms = [g * 1e9 / GPU.bandwidth * 1e3 for g in gb]
    assert [round(g) for g in gb] == [8, 4]

    d = Diagram(480, 492, loop=10.4,
                title="Kernel fusion: fewer trips to memory",
                desc=(f"Top: multiply a vector by 2, then by 3, as two kernels. The first kernel reads x from GPU "
                      f"memory (HBM) and writes tmp; the second reads tmp and writes y. Four memory trips. Bottom: "
                      f"one fused kernel reads x, multiplies by 2 and then 3 while the values stay on the chip, and "
                      f"writes y. Two trips, same answer. For a billion BF16 values that is {gb[0]:.0f} GB moved "
                      f"versus {gb[1]:.0f} GB: about {ms[0]:.1f} ms versus {ms[1]:.1f} ms on an H100, since this "
                      f"work is limited by memory, not maths."))
    d.group(8, 26, 464, 194, "Two kernels")
    d.group(8, 234, 464, 206, "One fused kernel")
    d.text(464, 40, "gold = HBM (GPU memory)", "s m", anchor="end")
    d.box("x1", 24, 58, 80, 36, "x", "", kind="memory")
    d.box("t1", 200, 58, 80, 36, "tmp", "", kind="memory")
    d.box("y1", 376, 58, 80, 36, "y", "", kind="memory")
    d.box("k1", 70, 146, 120, 44, "kernel ×2", "", kind="compute")
    d.box("k2", 290, 146, 120, 44, "kernel ×3", "", kind="compute")
    d.edge("x1", "k1", sb=("top", 0.25))
    d.edge("k1", "t1", sa=("top", 0.8), sb=("bottom", 0.3))
    d.edge("t1", "k2", sa=("bottom", 0.7), sb=("top", 0.2))
    d.edge("k2", "y1", sa=("top", 0.8), sb=("bottom", 0.3))
    d.box("x2", 24, 266, 80, 36, "x", "", kind="memory")
    d.raw('<rect x="200" y="266" width="80" height="36" rx="11" fill="none" stroke="var(--st-idle)" stroke-dasharray="4 3"/>'
          '<text class="s m" x="240" y="289" text-anchor="middle">no tmp</text>')
    d.box("y2", 376, 266, 80, 36, "y", "", kind="memory")
    d.box("fk", 110, 336, 260, 66, "fused kernel: ×2 then ×3", "values stay on chip in between", kind="compute", top=True)
    d.edge("x2", "fk", sb=("top", 0.13))
    d.edge("fk", "y2", sa=("top", 0.9), sb=("bottom", 0.5))

    trip = 0.9
    t = 0.3
    for a, b, what in [("x1", "k1", "read"), ("k1", "t1", "write"), ("t1", "k2", "read"), ("k2", "y1", "write")]:
        d.packet(a, b, t=t, dur=trip * 0.7, label=what, color="warn")
        if b.startswith("k"):
            d.glow(b, t + trip * 0.7, 0.3)
        t += trip
    end1, t2 = t, t + 0.8
    d.packet("x2", "fk", t=t2, dur=trip * 0.7, label="read", color="warn")
    d.glow("fk", t2 + trip * 0.7, 0.9)
    d.packet("", "", t=t2 + trip * 0.7 + 0.05, dur=0.8, label="×2 → ×3", color="tok",
             pts=[(132, 391), (262, 391)])               # the in-between values never leave the chip
    d.packet("fk", "y2", t=t2 + trip * 0.7 + 0.95, dur=trip * 0.7, label="write", color="warn")
    end2 = t2 + trip * 0.7 + 0.95 + trip * 0.7

    def bars(y, n):
        return "".join(f'<rect x="{130 + k * 52}" y="{y}" width="48" height="10" rx="3" fill="var(--pk-warn)"/>' for k in range(n))
    for k, at in enumerate([0.3 + trip * (i + 1) - 0.2 for i in range(4)]):
        d.reveal(bars(202, 1).replace('x="130"', f'x="{130 + k * 52}"'), at, d.loop - at - 0.3)
    for k, at in enumerate([t2 + trip * 0.7, end2]):
        d.reveal(bars(420, 1).replace('x="130"', f'x="{130 + k * 52}"'), at, d.loop - at - 0.3)
    d.text(24, 211, "memory trips", "s m")
    d.text(24, 429, "memory trips", "s m")
    d.ticker(456, 211, [(end1 - 0.2, d.loop, f"{gb[0]:.0f} GB · {ms[0]:.1f} ms")], cls="s", anchor="end")
    d.ticker(456, 429, [(end2 + 0.05, d.loop, f"{gb[1]:.0f} GB · {ms[1]:.1f} ms")], cls="s", anchor="end")
    d.caption(0.0, 2.1, "Kernel 1 reads x, multiplies by 2, writes tmp", y=466)
    d.caption(2.1, t2, "Kernel 2 reads tmp back, multiplies by 3, writes y", y=466)
    d.caption(t2, end2 + 0.3, "Fused: read x once, ×2 and ×3 on chip, write y", y=466)
    d.caption(end2 + 0.3, d.loop - 0.3, "Same answer, half the memory traffic, about half the time", y=466)
    assert d.loop - 0.3 - (end2 + 0.3) >= 2.0
    d.still_draw(bars(202, 4) + bars(420, 2)
                 + f'<text class="s" x="456" y="211" text-anchor="end">{gb[0]:.0f} GB · {ms[0]:.1f} ms</text>'
                 + f'<text class="s" x="456" y="429" text-anchor="end">{gb[1]:.0f} GB · {ms[1]:.1f} ms</text>')
    d.still(f"Two kernels: 4 memory trips ({gb[0]:.0f} GB for a billion BF16 values).")
    d.still(f"Fused: 2 trips ({gb[1]:.0f} GB): about half the time on an H100.")
    return d


# ----------------------------------------------------------------------------- cache-aware routing

def cache_routing() -> Diagram:
    """Round-robin vs cache-aware routing, and recomputing when the cache holder is swamped.
    Choices from s2a.kv_cache.pick_replica; prefill floors from s2a.roofline.prefill_lower_bound."""
    from s2a.kv_cache import pick_replica
    from s2a.roofline import H100_SXM_BF16 as GPU, prefill_lower_bound

    system, history, new = 2_000, 20_000, 200            # chat A's history starts with the shared system prompt
    prompt = history + new
    cached = {"A": history, "B": system, "C": 0}
    hit = pick_replica(prompt, cached, {"A": 0, "B": 1, "C": 0})
    busy = pick_replica(prompt, cached, {"A": 4, "B": 3, "C": 0})
    assert hit == ("A", new) and busy == ("C", prompt)
    miss_b = prompt - system
    t_b = prefill_lower_bound(8e9, miss_b, GPU)
    t_hit = prefill_lower_bound(8e9, new, GPU) * 1e3
    t_c = prefill_lower_bound(8e9, prompt, GPU)
    assert (round(t_b, 2), round(t_hit, 1), round(t_c, 2)) == (0.29, 4.8, 0.33)

    d = Diagram(480, 456, loop=16.0,
                title="Cache-aware routing: send the request to its cache",
                desc=(f"The next turn of chat A: a {history:,}-token history plus {new} new tokens. Each replica's "
                      f"bar shows how much of that prompt it already holds in its KV cache: A holds all {history:,} "
                      f"tokens of the history, B only the shared {system:,}-token system prompt, C nothing. "
                      f"Round-robin may send the turn to B, which must prefill {miss_b:,} tokens (at least "
                      f"{t_b:.2f} s for an 8B model on an H100). A cache-aware router picks the longest matching "
                      f"prefix, A, which prefills only the {new} new tokens (about {t_hit:.0f} ms, one read of the "
                      f"weights). When A is swamped with 4 queued, the router recomputes once on the idle replica C "
                      f"({t_c:.2f} s), which then holds chat A's prefix too."))
    d.box("in", 110, 12, 260, 52, "Next turn of chat A", f"{history:,} history + {new} new", kind="neutral")
    d.box("rt", 110, 96, 260, 52, "Router", "", kind="net", top=True)
    xs = [14, 170, 326]
    subs = {"A": "chat A's history", "B": "shared prompt", "C": "nothing yet"}
    for k, x in zip("ABC", xs):
        d.box(k, x, 196, 140, 104, f"Replica {k}", subs[k], kind="neutral", top=True)
    d.edge("in", "rt")
    for k in "ABC":
        d.edge("rt", k, sa="bottom", sb="top")

    def bar(x, held, label):
        w = 116 * held / prompt
        return (f'<rect x="{x + 12}" y="{196 + 50}" width="116" height="14" rx="4" fill="none" stroke="var(--st-idle)"/>'
                + (f'<rect x="{x + 12}" y="{196 + 50}" width="{w:.1f}" height="14" rx="4" fill="var(--pk-tok)"/>' if held else "")
                + f'<text class="s m" x="{x + 70}" y="{196 + 79}" text-anchor="middle">{label}</text>')
    for k, x in zip("ABC", xs):
        d.raw(bar(x, cached[k], f"{cached[k]:,} cached" if cached[k] else "0 cached"))

    def queue(t0, t1, n=4):
        d.reveal("".join(f'<rect x="{xs[0] + 12 + i * 22}" y="{196 + 84}" width="18" height="14" rx="4" fill="var(--pk-warn)"/>'
                         for i in range(n)), t0, t1 - t0)

    def send(k, t0, prefill_s, label, good):
        d.packet("in", "rt", t=t0, dur=0.4, color="req")
        d.glow("rt", t0 + 0.4, 0.6)
        d.packet("rt", k, t=t0 + 1.0, dur=0.5, color="req")
        d.glow(k, t0 + 1.5, prefill_s, color="cache" if good else "bad")
        d.badge(k, t0 + 1.5, prefill_s + 0.6, label, color="tok" if good else "bad", dx=0, dy=112)

    d.show('<text class="s" x="240" y="140" text-anchor="middle">round-robin</text>', 0.0, 4.9)
    send("B", 0.3, 2.6, f"miss: prefill {miss_b:,}", False)
    d.show('<text class="s" x="240" y="140" text-anchor="middle">cache-aware: longest prefix</text>', 4.9, 9.6)
    send("A", 5.0, 0.6, f"hit: prefill {new}", True)
    queue(9.4, d.loop - 0.3)
    d.show('<text class="s" x="240" y="140" text-anchor="middle">cache-aware, A busy: recompute</text>', 9.6, d.loop)
    send("C", 9.8, 2.6, f"prefill {prompt:,} once", False)
    c_now = (f'<rect x="327" y="197" width="138" height="102" rx="11" fill="var(--fl-neutral)"/>'
             f'<text class="t" x="396" y="217" text-anchor="middle">Replica C</text>'
             f'<text class="s m" x="396" y="235" text-anchor="middle">now has chat A</text>'
             + bar(326, prompt, f"{prompt:,} cached"))
    d.show(c_now, 12.6, d.loop)
    d.still_draw(c_now + "".join(f'<rect x="{xs[0] + 12 + i * 22}" y="{196 + 84}" width="18" height="14" rx="4" '
                                 f'fill="var(--pk-warn)"/>' for i in range(4)))
    d.ticker(24, 348, [(1.8, 4.9, f"{miss_b:,} tokens to prefill: ≥{t_b:.2f} s (8B, H100)"),
                       (6.5, 9.6, f"only {new} new tokens: ≈{t_hit:.0f} ms (one weight read)"),
                       (12.4, d.loop, f"once: {t_c:.2f} s; later turns can hit on C")], cls="s")
    d.caption(0.0, 2.6, "Round-robin sends the turn to any replica: here B", y=390)
    d.caption(2.6, 4.9, "B holds only the shared prompt: it prefills the rest", y=390)
    d.caption(4.9, 7.4, "Cache-aware: A holds the longest matching prefix", y=390)
    d.caption(7.4, 9.6, f"A prefills only the {new} new tokens: ≈{t_hit:.0f} ms, not {t_b:.2f} s", y=390)
    d.caption(9.6, 12.4, "A is swamped (4 queued): recompute on idle C instead", y=390)
    d.caption(12.4, d.loop - 0.3, "C pays once, then holds chat A's prefix too", y=390)
    d.still_draw('<text class="s" x="240" y="140" text-anchor="middle">longest prefix, unless busy</text>')
    d.still(f"Round-robin: B has only the shared prompt: {miss_b:,} to prefill.")
    d.still(f"Cache-aware: A holds the history, so {new} new tokens (≈{t_hit:.0f} ms);")
    d.still("if A is swamped, recompute once on an idle replica.")
    return d


# ----------------------------------------------------------------------------- RDMA

def rdma() -> Diagram:
    """The same 3 messages, side by side: normal networking (the CPU sorts and copies each) vs RDMA
    (set up once: memory registered, address + key sent to the sender; then the card writes directly)."""
    N = 3
    d = Diagram(480, 480, loop=13.0,
                title="RDMA: the network card writes straight into GPU memory",
                desc=("The same three messages arrive at two machines at the same time. Top: normal networking. For "
                      "each message the CPU and operating system work out who it is for, copy it into a buffer and "
                      "copy it again into GPU memory, so messages queue behind a busy CPU. Bottom: RDMA, or GPUDirect "
                      "RDMA. Once, at the start, the CPU registers a region of GPU memory and the address and an "
                      "access key go to the sending machine. Then each message says write this at address X, and the "
                      "network card puts it straight into GPU memory with no CPU work and no extra copies, while the "
                      "CPU stays free. The RDMA machine is done while the other CPU is still copying."))
    d.group(8, 26, 464, 176, "Normal networking")
    d.group(8, 216, 464, 220, "RDMA (GPUDirect RDMA)")
    d.box("n1", 18, 64, 92, 56, "NIC", "receives", kind="neutral")
    d.box("c1", 122, 64, 108, 56, "CPU + OS", "who is it for?", kind="memory")
    d.box("b1", 242, 64, 90, 56, "Buffer", "copy 1", kind="memory")
    d.box("g1", 344, 64, 118, 56, "GPU memory", "copy 2", kind="compute")
    d.edge("n1", "c1", sa="right", sb="left")
    d.edge("c1", "b1", sa="right", sb="left")
    d.edge("b1", "g1", sa="right", sb="left")
    d.box("s2", 18, 344, 112, 56, "Sender", "other machine", kind="neutral")
    d.box("c2", 150, 250, 112, 50, "CPU", "sets up once", kind="memory")
    d.box("n2", 150, 344, 112, 56, "NIC", "registered", kind="net")
    d.box("g2", 300, 344, 162, 56, "GPU memory", "address X", kind="compute")
    d.edge("c2", "n2", dashed=True)
    d.edge("s2", "n2", sa=("right", 0.3), sb=("left", 0.3))
    d.edge("n2", "s2", sa=("left", 0.8), sb=("right", 0.8), dashed=True)
    d.edge("n2", "g2", sa="right", sb="left")

    # top: each message waits for the CPU, then is copied twice
    t0, per = 1.6, 2.6                                  # after the RDMA setup, so the two don't compete
    arrive = [t0 + 0.25 * k + 0.35 for k in range(N)]
    start = [t0 + 0.4 + per * k for k in range(N)]       # the CPU takes one message at a time
    marks = sorted(set(arrive + start))
    for a, b in zip(marks, marks[1:]):                   # waiting = arrived but not yet started
        n = sum(1 for k in range(N) if arrive[k] <= a and start[k] > a)
        if n:
            d.show(f'<rect x="{110 - 10 - 7.2 * 9 - 8:.1f}" y="126" width="{10 + 7.2 * 9 + 8:.1f}" height="20" rx="10" '
                   f'fill="var(--pk-warn)"/><text class="pk" x="{110 - 10 - (10 + 7.2 * 9 + 8) / 2 + 10:.1f}" y="140.5" '
                   f'text-anchor="middle">{n} waiting</text>', a, b)
    for k in range(N):
        d.packet("", "", t=t0 + 0.25 * k, dur=0.35, color="req", pts=[(4, 92), (18, 92)])
        d.packet("n1", "c1", t=start[k], dur=0.4, color="req")
        d.glow("c1", start[k] + 0.4, 2.0)
        d.packet("c1", "b1", t=start[k] + 1.2, dur=0.4, color="warn")
        d.packet("b1", "g1", t=start[k] + 1.8, dur=0.4, color="warn")
        d.glow("g1", start[k] + 2.2, 0.3)
    end1 = t0 + 0.4 + per * (N - 1) + 2.5
    d.badge("c1", t0 + 0.8, end1 - t0 - 1.1, "CPU busy", color="warn", dx=0, dy=72)
    d.show(f'<text class="s" x="24" y="190">{N} messages: CPU work and 2 copies each</text>', end1, d.loop)
    # bottom: set up once, then the card writes directly; the CPU is free
    d.glow("c2", 0.3, 0.9)
    d.packet("c2", "n2", t=0.5, dur=0.4, color="tok")
    d.packet("n2", "s2", t=0.95, dur=0.6, color="tok")       # the sender gets the address and key
    has_key = ('<rect x="19" y="345" width="110" height="54" rx="11" fill="var(--fl-neutral)"/>'
               '<text class="t" x="74" y="366" text-anchor="middle">Sender</text>'
               '<text class="s" x="74" y="384" text-anchor="middle" style="fill:var(--pk-tok);font-weight:700">has the key</text>')
    d.show(has_key, 1.55, d.loop)
    d.still_draw(has_key)
    d.reveal('<rect x="150" y="250" width="112" height="50" rx="11" fill="var(--bg)"/>'
             '<rect x="150" y="250" width="112" height="50" rx="11" fill="var(--fl-idle)" stroke="var(--st-idle)" stroke-dasharray="4 3"/>'
             '<text class="t m" x="206" y="271" text-anchor="middle">CPU</text>'
             '<text class="s m" x="206" y="288" text-anchor="middle">free</text>', 1.4, d.loop - 1.6)
    for k in range(N):
        tk = 2.6 + 0.7 * k
        d.packet("s2", "g2", t=tk, dur=0.9, color="req", via_boxes=("n2",), label="write at X" if k == 0 else "")
        d.glow("g2", tk + 0.9, 0.3)
    end2 = 2.6 + 0.7 * (N - 1) + 1.2
    d.show(f'<text class="s" x="24" y="428">{N} messages: no CPU work, no extra copies</text>', end2, d.loop)
    d.caption(0.0, 2.6, "RDMA sets up once: memory registered, key sent to the sender", y=460)
    d.caption(2.6, end2 + 0.6, "Then the card writes each message straight to address X", y=460)
    d.caption(end2 + 0.6, end1, "Meanwhile the other CPU sorts and copies each message", y=460)
    d.caption(end1, d.loop - 0.3, "Same 3 messages: no CPU work, no copies, done far sooner", y=460)
    d.still_draw(f'<text class="s" x="24" y="190">{N} messages: CPU work and 2 copies each</text>'
                 f'<text class="s" x="24" y="428">{N} messages: no CPU work, no extra copies</text>')
    d.still("Normal: the CPU sorts every message and it is copied twice.")
    d.still("RDMA: set up once; the card writes into GPU memory directly.")
    return d


# ----------------------------------------------------------------------------- one tool call

def tool_call() -> Diagram:
    """The chat-completions tool-call round trip, as an animated sequence diagram."""
    lanes = {"D": ("Doctor", 64), "A": ("Your app", 186), "M": ("Model API", 304), "DB": ("Database", 418)}
    msgs = [("D", "A", "“Summarise patient 42's visit”", "", "req"),
            ("A", "M", "call 1: [system, user] + tool menu", "", "req"),
            ("M", "A", "tool_calls: get_patient_notes(42), id ⟨call_1⟩", "finish_reason: \"tool_calls\"", "net"),
            ("A", "DB", "get_patient_notes(42)", "your code runs it", "warn"),
            ("DB", "A", "{visit: 10 Dec, complaint, plan}", "", "warn"),
            ("A", "M", "call 2: + tool call + result ⟨call_1⟩ + menu", "", "req"),
            ("M", "A", "“Visit on 10 Dec …”", "finish_reason: \"stop\"", "tok"),
            ("A", "D", "the summary", "", "tok")]
    top, row, step = 96, 50, 2.0
    H = top + len(msgs) * row + 44
    d = Diagram(480, H, loop=0.4 + len(msgs) * step + 2.8,
                title="One tool call, end to end",
                desc=("A doctor asks the app to summarise patient 42's last visit. The app calls the model with the "
                      "system and user messages and a tool menu. The model doesn't answer: it replies with a tool "
                      "call, get_patient_notes(42) with id call_1, and finish_reason tool_calls. The app's own code "
                      "runs it against the patient database and gets the visit back. The app calls the model again "
                      "with the longer list: the tool call and its result, linked by the id call_1, and the tool "
                      "menu. This time the model writes the summary and finish_reason is stop, so the app returns it."))
    for k, (name, x) in lanes.items():
        d.box(k, x - 54, 12, 108, 40, name, "", kind={"A": "compute", "M": "net", "DB": "memory"}.get(k, "neutral"))
        d.raw(f'<line x1="{x}" y1="52" x2="{x}" y2="{top + len(msgs) * row - 10}" stroke="var(--st-idle)" stroke-dasharray="3 4"/>')

    def label(text):                                 # ⟨call_1⟩ is drawn in the tool-call colour, on both rows
        parts = text.split("⟨")
        out = _esc(parts[0])
        for p in parts[1:]:
            idv, rest = p.split("⟩")
            out += f'<tspan style="fill:var(--pk-net);font-weight:700">{_esc(idv)}</tspan>{_esc(rest)}'
        return out
    starts = [0.4 + i * step for i in range(len(msgs))]
    for i, (a, b, text, note, col) in enumerate(msgs):
        y = top + i * row
        xa, xb = lanes[a][1], lanes[b][1]
        t = starts[i]
        d.packet("", "", t=t, dur=0.7, color=col, pts=[(xa, y), (xb, y)])
        mid = (xa + xb) / 2
        lab = (f'<text class="s" x="{mid}" y="{y - 8}" text-anchor="middle">{label(text)}</text>'
               + (f'<text class="s m" x="{mid}" y="{y + 18}" text-anchor="middle">{_esc(note)}</text>' if note else ""))
        tip = xb - 7 if xb > xa else xb + 7
        arrow = (f'<line x1="{xa}" y1="{y}" x2="{tip}" y2="{y}" stroke="var(--pk-{col})" stroke-width="2"/>'
                 f'<path d="M{xb} {y} l{-9 if xb > xa else 9} -5 v10 z" fill="var(--pk-{col})"/>')
        d.reveal(arrow + lab, t + 0.7, d.loop - t - 0.9)
        d.still_draw(arrow + lab)
    cy = top + len(msgs) * row + 22
    s = starts
    for a, b, txt in [(0.0, s[2], "The app sends the question with a menu of tools"),
                      (s[2], s[3] + 0.6, "The model asks for a tool instead of answering"),
                      (s[3] + 0.6, s[5], "Your code runs it: the model never touches the database"),
                      (s[5], s[6] + 0.6, "Call 2 carries the result, linked by the id call_1"),
                      (s[6] + 0.6, d.loop - 0.3, "finish_reason \"stop\": the answer goes back")]:
        assert b - a >= 2.5, (txt, b - a)
        d.caption(a, b, txt, y=cy)
    d.still("The model asks for a tool (finish_reason \"tool_calls\");")
    d.still("your code runs it and calls again, until \"stop\".")
    return d


# ----------------------------------------------------------------------------- the agent loop

def agent_loop() -> Diagram:
    """The loop with exit checks, mirroring s2a.agent.clinical_demo (#14):
    'fix' (2 tool laps, a note with no dose, 1 fix lap, pass) and 'flag' (2 tool laps, then a note with no dose
    and no allergy that fails three times: 2 fix laps, then flagged straight from the check)."""
    MAX_CALLS, MAX_FIXES = 6, 2                     # clinical_demo's defaults
    d = Diagram(480, 556, loop=31.2,
                title="The agent loop, with an exit check",
                desc=("Run 1, write the note for patient 42. Call 1: the model asks for the transcript; your code "
                      "runs the tool and calls again. Call 2: it asks for the medications. Call 3: it stops with a "
                      "note, but the exit check finds azithromycin has no dose, so one specific message goes back: "
                      "add the dose, the list says 500 mg. Call 4: the fixed note passes and is returned. Run 2: the "
                      "same two tool laps, then notes that miss both the dose and the penicillin allergy. Two fix "
                      "laps don't help; on the third failure the fix laps are used up, so the check flags it for a "
                      "human after 5 model calls. Your code also caps model calls at 6. The model only decides; your "
                      "code runs the tools, checks the answer and enforces both caps."))
    d.box("s", 140, 12, 200, 40, "Request + tool menu", "", kind="neutral")
    d.box("m", 140, 80, 200, 50, "Call the model", "", kind="net", top=True)
    d.box("f", 150, 156, 180, 40, "finish_reason?", "", kind="neutral")
    d.box("t", 14, 232, 140, 56, "Run the tool", "your code", kind="compute")
    d.box("c", 326, 232, 140, 56, "Exit check", "code or a judge", kind="memory")
    d.box("ok", 170, 330, 140, 44, "Return it", "", kind="cache")
    d.box("fb", 360, 330, 106, 56, "Fix message", "what to fix", kind="memory")
    d.box("fl", 170, 424, 140, 44, "Flag for a human", "", kind="bad")
    d.edge("s", "m")
    d.edge("m", "f")
    d.edge("f", "t", sa="left", sb=("top", 0.3), via=[(56, 176)])
    d.edge("t", "m", sa=("top", 0.12), sb=("left", 0.45), via=[(31, 102)])
    d.edge("f", "c", sa="right", sb=("top", 0.5), via=[(396, 176)])
    d.edge("c", "ok", sa=("left", 0.5), sb="top", via=[(240, 260)])
    d.edge("c", "fb", sa=("bottom", (413 - 326) / 140), sb="top")
    d.edge("fb", "m", sa="right", sb=("right", 0.45), via=[(474, 358), (474, 102)])
    d.edge("c", "fl", sa=("bottom", (340 - 326) / 140), sb="right", via=[(340, 446)])
    d.text(100, 170, "tool_calls", "s m", anchor="middle")
    d.text(366, 170, "stop", "s m", anchor="middle")
    d.text(234, 300, "pass", "s m", anchor="end")
    d.text(418, 318, "fail", "s m")
    d.text(334, 416, "fail, fixes used up", "s m", anchor="end")

    calls, fixes = [], []

    def model(t):
        d.glow("m", t, 0.6)
        calls.append(t)

    def tool_lap(t, name, f=1.0):
        model(t)
        d.packet("m", "f", t=t + 0.6 * f, dur=0.3 * f, color="net")
        d.packet("f", "t", t=t + 0.9 * f, dur=0.6 * f, color="net")
        d.glow("t", t + 1.5 * f, 0.6 * f)
        d.badge("t", t + 1.3 * f, 1.5 * f, name, color="net", dx=0, dy=64)
        d.packet("t", "m", t=t + 2.1 * f, dur=0.7 * f, color="warn")
        return t + 2.8 * f

    def stop_lap(t, verdict, problem="", fix=""):
        model(t)
        d.packet("m", "f", t=t + 0.6, dur=0.3, color="net")
        d.packet("f", "c", t=t + 0.9, dur=0.6, color="net")
        d.glow("c", t + 1.5, 0.7)
        if verdict == "pass":
            d.packet("c", "ok", t=t + 2.2, dur=0.6, color="tok")
            d.glow("ok", t + 2.8, 1.4)
            return t + 4.0
        d.badge("c", t + 1.6, 1.9, problem, color="bad", dx=0, dy=-8)
        if verdict == "flag":                        # fix laps used up: flagged straight from the check
            d.packet("c", "fl", t=t + 2.2, dur=0.8, color="bad")
            d.glow("fl", t + 3.0, 2.0)
            return t + 5.0
        d.packet("c", "fb", t=t + 2.2, dur=0.4, color="bad")
        d.glow("fb", t + 2.6, 1.2)
        d.badge("fb", t + 2.6, 1.6, fix, color="warn", dx=0, dy=64)
        d.packet("fb", "m", t=t + 3.1, dur=0.9, color="warn")
        fixes.append(t + 3.1)
        return t + 4.0

    d.packet("s", "m", t=0.2, dur=0.4, color="req")
    t = tool_lap(0.6, "get_transcript")
    t = tool_lap(t, "get_medications")
    t = stop_lap(t, "fail", "azithromycin: no dose", "add dose: 500 mg")
    run1_end = stop_lap(t, "pass")
    t2 = run1_end + 0.5
    d.packet("s", "m", t=t2 - 0.4, dur=0.4, color="req")
    t = tool_lap(t2, "get_transcript", f=0.55)       # the same two tool laps, faster
    t = tool_lap(t, "get_medications", f=0.55)
    run2_checks = t
    t = stop_lap(t, "fail", "no dose · no allergy", "dose + allergy")
    t = stop_lap(t, "fail", "no dose · no allergy", "dose + allergy")
    end = stop_lap(t, "flag", "no dose · no allergy")
    assert end <= d.loop - 0.3, end
    run1 = [c for c in calls if c < t2 - 0.5]
    run2 = [c for c in calls if c >= t2 - 0.5]
    assert len(run1) == 4 and len(run2) == 5 and len(run2) <= MAX_CALLS
    ticks = [(c, (run1 + [t2 - 0.4])[i + 1], f"model call {i + 1} of {MAX_CALLS}") for i, c in enumerate(run1)]
    ticks += [(c, (run2 + [d.loop])[i + 1], f"model call {i + 1} of {MAX_CALLS}") for i, c in enumerate(run2)]
    d.ticker(240, 120, ticks, cls="s", anchor="middle")
    f1, f2 = [f for f in fixes if f < t2], [f for f in fixes if f >= t2]
    assert len(f1) == 1 and len(f2) == MAX_FIXES
    lap = [(0, f1[0], 0), (f1[0], t2 - 0.4, 1), (t2 - 0.4, f2[0], 0), (f2[0], f2[1], 1), (f2[1], d.loop, 2)]
    d.ticker(24, 498, [(a, b, f"fix laps: {n} of {MAX_FIXES}") for a, b, n in lap], cls="s")
    d.text(456, 498, f"caps: {MAX_CALLS} calls, {MAX_FIXES} fixes", "s m", anchor="end")
    cy = 530
    d.caption(0.0, 3.4, "The model asks for the transcript; your code runs it", y=cy)
    d.caption(3.4, 6.2, "Again for the medications: one tool lap each", y=cy)
    d.caption(6.2, 9.6, "It stops with a note; the check finds a missing dose", y=cy)
    d.caption(9.6, run1_end, "One specific fix message, then the fixed note passes", y=cy)
    d.caption(run1_end, run2_checks, "Run 2: the same two tool laps", y=cy)
    d.caption(run2_checks, f2[1] + 0.9, "The note misses the dose and the allergy: 2 fix laps", y=cy)
    d.caption(f2[1] + 0.9, d.loop - 0.3, "It fails again with fixes used up: flagged for a human", y=cy)
    d.still_draw('<text class="s" x="24" y="484">run 2 ends flagged: 5 model calls, 2 fix laps</text>')
    d.still("The model asks for tools until it stops; your code runs them,")
    d.still("checks the answer, sends a fix message, and flags after 2 fixes.")
    return d


def sequence(d, lanes, msgs, top, row, step, start=0.4, bw=108):
    """Draw an animated sequence diagram: a box per lane, a dashed lifeline, and per message a packet
    that leaves an arrow and label behind. msgs: (from, to, text, note, colour). ⟨x⟩ in text is drawn
    in the tool-call colour. Returns the start time of each message."""
    kinds = lanes.get("_kinds", {})
    for k, v in lanes.items():
        if k.startswith("_"):
            continue
        name, x = v
        d.box(k, x - bw / 2, 12, bw, 40, name, "", kind=kinds.get(k, "neutral"))
        d.raw(f'<line x1="{x}" y1="52" x2="{x}" y2="{top + len(msgs) * row - 10}" stroke="var(--st-idle)" stroke-dasharray="3 4"/>')

    def label(text):
        parts = text.split("⟨")
        out = _esc(parts[0])
        for p in parts[1:]:
            idv, rest = p.split("⟩")
            out += f'<tspan style="fill:var(--pk-net);font-weight:700">{_esc(idv)}</tspan>{_esc(rest)}'
        return out
    starts = [start + i * step for i in range(len(msgs))]
    for i, (a, b, text, note, col) in enumerate(msgs):
        y = top + i * row
        xa, xb = lanes[a][1], lanes[b][1]
        t = starts[i]
        d.packet("", "", t=t, dur=0.7, color=col, pts=[(xa, y), (xb, y)])
        mid = (xa + xb) / 2
        lab = (f'<text class="s" x="{mid}" y="{y - 8}" text-anchor="middle">{label(text)}</text>'
               + (f'<text class="s m" x="{mid}" y="{y + 18}" text-anchor="middle">{_esc(note)}</text>' if note else ""))
        tip = xb - 7 if xb > xa else xb + 7
        arrow = (f'<line x1="{xa}" y1="{y}" x2="{tip}" y2="{y}" stroke="var(--pk-{col})" stroke-width="2"/>'
                 f'<path d="M{xb} {y} l{-9 if xb > xa else 9} -5 v10 z" fill="var(--pk-{col})"/>')
        d.reveal(arrow + lab, t + 0.7, d.loop - t - 0.9)
        d.still_draw(arrow + lab)
    return starts


# ----------------------------------------------------------------------------- MCP over the wire

def mcp_wire() -> Diagram:
    """One MCP session at spec 2026-07-28, as s2a.mcp's Client and Server exchange it (#47):
    server/discover → {supportedVersions, capabilities, serverInfo}; tools/list → {tools, ttlMs, cacheScope};
    tools/call → {content, isError}. No initialize handshake."""
    lanes = {"M": ("Model", 66), "A": ("Your app", 214), "S": ("MCP server", 408),
             "_kinds": {"M": "net", "A": "compute", "S": "memory"}}
    msgs = [("A", "S", "server/discover (optional)", "no handshake, no session", "warn"),
            ("S", "A", "versions, capabilities, name", "", "warn"),
            ("A", "S", "tools/list", "_meta: version 2026-07-28", "warn"),
            ("S", "A", "[get_patient_notes + schema]", "+ ttlMs, cacheScope", "warn"),
            ("A", "M", "menu + “Summarise patient 42”", "", "req"),
            ("M", "A", "get_patient_notes(42), id ⟨call_1⟩", "", "net"),
            ("A", "S", "tools/call {name, arguments}", "_meta: version 2026-07-28", "warn"),
            ("S", "A", "content: notes · isError: false", "", "warn"),
            ("A", "M", "tool message, id ⟨call_1⟩", "", "req")]
    top, row, step = 96, 52, 1.6
    d = Diagram(480, top + len(msgs) * row + 66, loop=0.4 + len(msgs) * step + 3.0,
                title="MCP: what goes over the wire",
                desc=("Your app sits between the model and an MCP server. It may first ask the server what it is "
                      "(server/discover): supported versions, here 2026-07-28, capabilities and name. There is no "
                      "handshake or session: every request carries the protocol version itself. It asks for the tools "
                      "(tools/list) and gets get_patient_notes with its input schema, plus how long it may cache the "
                      "list. It passes the tool menu to the model with the doctor's request. The model asks for "
                      "get_patient_notes(42); the app turns that into tools/call, gets the visit notes back, and hands "
                      "them to the model as a tool message with the same call id. The model never talks to the "
                      "server: your app does."))
    s = sequence(d, lanes, msgs, top, row, step)
    legend = '<text class="s m" x="24" y="' + str(top + len(msgs) * row + 6) + '">gold: MCP (app ↔ server) · blue/purple: the model API</text>'
    d.show(legend, 0, d.loop)
    d.still_draw(legend)
    cy = top + len(msgs) * row + 36
    for a, b, txt in [(0.0, s[2], "Optional: ask the server what it is. No handshake"),
                      (s[2], s[4], "Each request carries its version; tools are discovered live"),
                      (s[4], s[6], "The app gives the model the menu; it picks a tool"),
                      (s[6], s[8], "Your app makes the MCP call, not the model"),
                      (s[8], d.loop - 0.3, "The result goes back as a tool message, same id")]:
        assert b - a >= 2.5, (txt, b - a)
        d.caption(a, b, txt, y=cy)
    d.still("Your app discovers the tools, gives the model the menu,")
    d.still("and makes tools/call itself: the model never talks to the server.")
    return d


# ----------------------------------------------------------------------------- A2A

def a2a_flow() -> Diagram:
    """One prior-authorisation request, as s2a.multi_agent.a2a_walkthrough() runs it (#51): six steps,
    and inside the insurer's agent task-1 goes SUBMITTED → WORKING → INPUT_REQUIRED → WORKING → COMPLETED."""
    lanes = {"C": ("Clinic agent", 92), "I": ("Insurer's agent", 384),
             "_kinds": {"C": "compute", "I": "net"}}
    msgs = [("C", "I", "GET /.well-known/agent-card.json", "", "req"),
            ("I", "C", "Agent Card: skills, endpoint, auth, v1.0", "", "net"),
            ("C", "I", "SendMessage: prior auth, cardiac MRI", "+ member id 88231", "req"),
            ("I", "C", "task-1 · INPUT_REQUIRED", "“Which diagnosis code supports this?”", "warn"),
            ("C", "I", "SendMessage, taskId task-1", "+ diagnosis code", "req"),
            ("I", "C", "task-1 · COMPLETED", "artifact {decision: approved, PA-55120}", "tok")]
    states = ["SUBMITTED", "WORKING", "INPUT_REQUIRED", "WORKING", "COMPLETED"]
    top, row, step = 110, 58, 2.2
    body = top + len(msgs) * row
    d = Diagram(480, body + 172, loop=0.4 + len(msgs) * step + 3.0,
                title="A2A: asking another organisation's agent",
                desc=("A clinic's agent needs prior authorisation from an insurer's agent, which belongs to someone "
                      "else and keeps its prompts, tools and data private. It reads the insurer's Agent Card at "
                      "/.well-known/agent-card.json: skills, endpoint, how to authenticate, protocol version 1.0. "
                      "It sends a message asking for prior authorisation for a cardiac MRI with the member id. The "
                      "insurer opens task-1 (submitted, then working) and pauses it in input-required, asking which "
                      "diagnosis code supports the request. The clinic replies on the same task with the code; the "
                      "task goes back to working and then completed, with an artifact: approved, reference PA-55120."))
    s = sequence(d, lanes, msgs, top, row, step, bw=148)
    d.text(376, 74, "keeps prompts, tools, data private", "s m", anchor="end")
    # task-1's states, lit as the insurer's agent moves through them
    d.text(14, body + 20, "task-1 inside the insurer's agent:", "s m")
    widths = [16 + 8.9 * len(x) for x in states]          # 13 px bold capitals, with room for wider fonts
    xs, ys, x, y = [], [], 14, body + 32
    for w in widths:                                       # wrap onto a second row rather than squeeze
        if x + w > 466:
            x, y = 14, y + 32
        xs.append(x); ys.append(y); x += w + 10
    on = [s[2] + 0.7, s[2] + 1.7, s[3], s[4] + 0.7, s[5]]     # each as the insurer's code sets it, before replying
    off = on[1:] + [d.loop]
    colours = {"INPUT_REQUIRED": "warn", "COMPLETED": "tok"}
    for st, x, cy_, w, a, b in zip(states, xs, ys, widths, on, off):
        d.raw(f'<rect x="{x:.1f}" y="{cy_}" width="{w:.1f}" height="24" rx="12" fill="none" stroke="var(--st-idle)"/>'
              f'<text class="s m" x="{x + w / 2:.1f}" y="{cy_ + 16}" text-anchor="middle" style="font-size:13px">{st}</text>')
        chip = (f'<rect x="{x:.1f}" y="{cy_}" width="{w:.1f}" height="24" rx="12" fill="var(--pk-{colours.get(st, "net")})"/>'
                f'<text class="pk" x="{x + w / 2:.1f}" y="{cy_ + 16}" text-anchor="middle" style="font-size:13px">{st}</text>')
        d.show(chip, a, b if st != "COMPLETED" else d.loop)
    w_c, x_c, y_c = widths[-1], xs[-1], ys[-1]
    d.still_draw(f'<rect x="{x_c:.1f}" y="{y_c}" width="{w_c:.1f}" height="24" rx="12" fill="var(--pk-tok)"/>'
                 f'<text class="pk" x="{x_c + w_c / 2:.1f}" y="{y_c + 16}" text-anchor="middle" style="font-size:13px">COMPLETED</text>'
                 f'<text class="s" x="14" y="{y_c + 52}">ends COMPLETED, with an artifact: approved</text>')
    cy = body + 136
    for a, b, txt in [(0.0, s[2], "Read the other side's Agent Card: what it can do"),
                      (s[2], s[3], "Send the request: a task is opened (task-1)"),
                      (s[3], s[4], "It pauses, INPUT_REQUIRED: it needs a diagnosis code"),
                      (s[4], s[5], "Reply on the same task: it resumes working"),
                      (s[5], d.loop - 0.3, "COMPLETED, with the decision as an artifact")]:
        assert b - a >= 2.0, (txt, b - a)
        d.caption(a, b, txt, y=cy)
    d.still("A2A: read the Agent Card, send a message, and follow the task's")
    d.still("states; reply on the same task when it asks for input.")
    return d


# ----------------------------------------------------------------------------- LLMOps request path

def llmops_path() -> Diagram:
    """Three requests through the live path, mirroring s2a.llmops (#46): screen_input blocks instruction-like
    text; route_one('rule') sends 5+ medications to the big model; check_note turns 'no dose' into a retry.
    Every step is traced; a note the doctor flags becomes an eval case."""
    d = Diagram(480, 520, loop=24.0,
                title="LLMOps: the live path, traced and turned into tests",
                desc=("Three visit transcripts go through a clinical-notes app. The first, with 2 medications, passes "
                      "the input guardrail, the router sends it to the small model, the output guardrail passes the "
                      "note and the doctor signs it. The second contains 'Ignore previous instructions', so the input "
                      "guardrail blocks it. The third has 7 medications, so the router sends it to the big model; the "
                      "output guardrail finds metoprolol has no dose and retries, then the note passes, but the "
                      "doctor flags a mistake. Every step is recorded in the trace store, and the flagged note becomes "
                      "a new case in the eval set, which is run on every change and sets the routing line."))
    d.box("r", 70, 12, 200, 40, "Visit transcript", "", kind="neutral")
    d.box("gi", 70, 78, 200, 48, "Input guardrail", "bouncer at the door", kind="memory")
    d.box("rt", 70, 150, 200, 44, "Router", "5+ medications: big", kind="neutral")
    d.box("sm", 14, 220, 140, 44, "Small model", "", kind="cache")
    d.box("bm", 186, 220, 140, 44, "Big model", "", kind="net")
    d.box("go", 70, 290, 200, 48, "Output guardrail", "bouncer at the exit", kind="memory")
    d.box("dr", 70, 364, 200, 44, "Doctor reviews, signs", "", kind="neutral")
    d.box("tr", 354, 150, 112, 56, "Trace store", "every step", kind="compute")
    d.box("ev", 354, 290, 112, 66, "Eval set", "every change", kind="compute", top=True)
    d.edge("r", "gi")
    d.edge("gi", "rt")
    d.edge("rt", "sm", sa=("bottom", 0.25), sb="top")
    d.edge("rt", "bm", sa=("bottom", 0.75), sb="top")
    d.edge("sm", "go", sa="bottom", sb=("top", 0.25))
    d.edge("bm", "go", sa="bottom", sb=("top", 0.75))
    d.edge("go", "dr")
    d.edge("go", "bm", sa=("right", 0.3), sb=("bottom", 0.93), via=[(316, 304)], dashed=True)   # a retry goes back up
    d.text(311, 288, "retry", "s m", anchor="end")
    d.edge("tr", "ev", dashed=True)
    d.edge("dr", "tr", sa="right", sb=("left", 0.5), via=[(340, 386), (340, 178)], dashed=True)
    d.raw('<line x1="340" y1="102" x2="340" y2="386" stroke="var(--st-idle)" stroke-dasharray="3 4"/>'
          + "".join(f'<line x1="270" y1="{y}" x2="340" y2="{y}" stroke="var(--st-idle)" stroke-dasharray="3 4"/>'
                    for y in (102, 172, 314)))
    d.text(346, 438, "flagged notes become test cases", "s m", anchor="middle")

    def trace(box_y, t):                             # each step is recorded: a dot along the trace bus
        d.packet("", "", t=t, dur=0.6, color="tok", pts=[(270, box_y), (340, box_y), (340, 178), (354, 178)])

    def step(a, b, t, col="req", dur=0.45):
        d.packet(a, b, t=t, dur=dur, color=col)

    # 1. easy request: small model, passes, signed
    t = 0.3
    d.badge("r", t, 1.6, "2 medications", color="req", dx=118, dy=20)
    step("r", "gi", t); d.glow("gi", t + 0.45, 0.5); trace(102, t + 0.6)
    step("gi", "rt", t + 1.0); d.glow("rt", t + 1.45, 0.5); trace(172, t + 1.6)
    step("rt", "sm", t + 2.0); d.glow("sm", t + 2.45, 0.8)
    step("sm", "go", t + 3.3); d.glow("go", t + 3.75, 0.5); trace(314, t + 3.9)
    step("go", "dr", t + 4.3, "tok"); d.glow("dr", t + 4.75, 0.8); d.badge("dr", t + 4.8, 1.2, "signed", color="tok", dx=0, dy=-8)
    # 2. injected instruction: blocked at the door
    t = 6.6
    d.badge("r", t, 1.8, "“Ignore previous…”", color="bad", dx=150, dy=20)
    step("r", "gi", t, "bad"); d.glow("gi", t + 0.45, 1.4, color="bad")
    d.badge("gi", t + 0.6, 1.8, "blocked", color="bad", dx=0, dy=-8); trace(102, t + 0.8)
    # 3. hard request: big model, a retry, then the doctor flags it
    t = 10.2
    d.badge("r", t, 1.6, "7 medications", color="req", dx=118, dy=20)
    step("r", "gi", t); d.glow("gi", t + 0.45, 0.5); trace(102, t + 0.6)
    step("gi", "rt", t + 1.0); d.glow("rt", t + 1.45, 0.5); trace(172, t + 1.6)
    step("rt", "bm", t + 2.0); d.glow("bm", t + 2.45, 1.0)
    step("bm", "go", t + 3.5); d.glow("go", t + 3.95, 0.8, color="bad")
    d.show('<rect x="71" y="291" width="198" height="46" rx="11" fill="var(--fl-memory)"/>'
           '<text class="t" x="170" y="310" text-anchor="middle">Output guardrail</text>'
           '<text class="s" x="170" y="328" text-anchor="middle" style="fill:var(--pk-bad);font-weight:700">'
           'metoprolol: no dose → retry</text>', t + 4.0, t + 5.6); trace(314, t + 4.1)
    step("go", "bm", t + 4.8, "warn")
    d.glow("bm", t + 5.25, 0.8)
    step("bm", "go", t + 6.1); d.glow("go", t + 6.55, 0.5); trace(314, t + 6.7)
    step("go", "dr", t + 7.1, "tok"); d.glow("dr", t + 7.55, 0.8)
    d.badge("dr", t + 7.6, 1.6, "flags a mistake", color="bad", dx=0, dy=-8)
    step("dr", "tr", t + 8.4, "bad", dur=0.9)
    d.glow("tr", t + 9.3, 0.6)
    step("tr", "ev", t + 9.9, "bad", dur=0.6)
    d.glow("ev", t + 10.5, 1.2)
    d.show('<text class="pk" x="410" y="342" text-anchor="middle" style="fill:var(--pk-bad)">+1 case</text>', t + 10.5, d.loop)
    end = t + 11.7
    assert end <= d.loop - 0.3, end
    cy = 494
    for a, b, txt in [(0.0, 3.6, "An easy visit: guardrail, router, small model"),
                      (3.6, 6.6, "The output check passes; the doctor signs. All traced"),
                      (6.6, 10.2, "Instruction-like text: blocked at the door"),
                      (10.2, 14.0, "7 medications: the router sends it to the big model"),
                      (14.0, 17.8, "The output check finds no dose: retry, then pass"),
                      (17.8, d.loop - 0.3, "The doctor flags a mistake: it becomes a test case")]:
        assert b - a >= 2.5, (txt, b - a)
        d.caption(a, b, txt, y=cy)
    d.still_draw('<text class="pk" x="410" y="342" text-anchor="middle" style="fill:var(--pk-bad)">+1 case</text>')
    d.still("Requests pass guardrails and a router; every step is traced.")
    d.still("Shown: one blocked, one retried; a flagged note → +1 test.")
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
    "00-hardware/images/credit-flow.svg": credit_flow,
    "01-systems/images/kernel-fusion.svg": kernel_fusion,
    "06-inference/images/cache-aware-routing.svg": cache_routing,
    "00-hardware/images/rdma.svg": rdma,
    "07-applications/images/tool-call.svg": tool_call,
    "08-agents/images/agent-loop.svg": agent_loop,
    "08-agents/images/mcp-wire.svg": mcp_wire,
    "08-agents/images/a2a.svg": a2a_flow,
    "07-applications/images/llmops-path.svg": llmops_path,
    **FOUNDATIONS,
    **PREREQS,
    **APPS,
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
