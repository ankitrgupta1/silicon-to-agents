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

    d.edge("you", "app", step=1)
    d.edge("app", "edge", step=2)
    d.edge("edge", "gw", step=3)
    d.edge("gw", "router", step=4)
    d.edge("router", "pod1", step=5, sa=("bottom", 60 / W), sb="top")
    d.edge("router", "pod2", dashed=True, sa=("bottom", 280 / W), sb="top")
    d.edge("pod1", "gpu1", step=6)
    d.edge("pod2", "gpu2", dashed=True)
    # step 7: the way back up, drawn in the right margin so it doesn't hide the way down
    d.raw('<path class="edge" d="M440 440 L440 49 L414 49" marker-end="url(#arr)"/>'
          '<circle class="num" cx="440" cy="244" r="9"/><text class="numt" x="440" y="248" text-anchor="middle">7</text>'
          '<text class="s m" x="440" y="270" text-anchor="middle">tokens</text>'
          '<text class="s m" x="440" y="287" text-anchor="middle">back</text>')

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
                      "Each sends its partial result through the NVLink switch and gets back the full sum (an "
                      "all-reduce); then "
                      "each runs a quarter of the MLP and a second all-reduce finishes the layer on every GPU. The same "
                      "four GPUs then start layer 2: 80 layers means 160 all-reduces per token."))
    xs = _xs()
    d.box("x", 160, 12, 160, 40, "Request A", "", kind="neutral")
    for i, x in enumerate(xs):
        d.box(f"g{i}", x, 92, 100, 96, f"GPU {i}", HEADS[i], kind="compute", sub2="¼ of the MLP", top=True)
    d.box("ar", 13, 222, 454, 52, "NVLink switch: all-reduce", "each GPU sends its part, gets back the sum", kind="net")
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
    d.caption(0.2, 3.4, "One request, all four GPUs, same layer: 8 heads each", y=302)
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
    d.caption(11.0, 12.8, "Same GPUs, next layer: 80 layers = 160 all-reduces", y=302)
    chips(11.6, 1.2)                           # layer 2 starts right away: no idle tail
    d.ticker(467, 36, [(0.0, 11.3, "layer 1 of 80"), (11.3, 13.0, "layer 2 of 80")], anchor="end")
    d.text(467, 36, "each of 80 layers", "t rm", anchor="end")
    d.still("One request is spread over all four GPUs, on every layer.")
    d.still("2 all-reduces per layer: 160 per token for 80 layers (NVLink).")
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


TARGETS = {
    "06-inference/images/request-path.svg": request_path,
    "02-distributed/images/tensor-parallel.svg": tensor_parallel,
    "02-distributed/images/pipeline-parallel.svg": pipeline_parallel,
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
