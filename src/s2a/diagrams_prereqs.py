"""Animated pictures for the Prerequisites pages. Registered in :mod:`s2a.diagrams`.

Numbers come from NumPy, ``s2a.info`` and ``s2a.autograd``: the code those pages teach.
"""

from __future__ import annotations

import numpy as np

from s2a.flowsvg import Diagram


def _cell(x, y, w, h, text, kind="neutral", bold=False, cls=None):
    return (f'<rect x="{x:.1f}" y="{y:.1f}" width="{w}" height="{h}" rx="8" fill="var(--fl-{kind})" stroke="var(--st-{kind})"'
            + (' stroke-width="3"' if bold else "") + "/>"
            f'<text class="{cls or ("t" if bold else "s")}" x="{x + w / 2:.1f}" y="{y + h / 2 + 5:.1f}" text-anchor="middle">{text}</text>')


# ----------------------------------------------------------------------------- linear algebra

def matmul() -> Diagram:
    """Each entry of a matrix product is one row dotted with one column."""
    A = np.array([[1, 2, 0], [3, 1, 2]])
    B = np.array([[2, 1], [0, 3], [1, 1]])
    C = A @ B
    S, G = 44, 6                                    # cell size and gap
    ax, ay, bx, by = 24, 196, 262, 24
    cx, cy = bx, ay
    at = lambda x0, y0, i, j: (x0 + j * (S + G), y0 + i * (S + G))
    step = 2.6
    d = Diagram(480, 420, loop=step * 4 + 3.0,
                title="A matrix product is a grid of dot products",
                desc=(f"A has 2 rows of 3 numbers and B has 3 rows of 2. Each of the 4 answers takes one row of A and one "
                      f"column of B, multiplies them pair by pair and adds up: for example row 1 times column 1 is "
                      f"1×2 + 2×0 + 0×1 = 2. The result is {C.tolist()}. The inner size, 3, disappears."))

    def grid(M, x0, y0, on=lambda i, j: False, kind="neutral", hot="compute"):
        return "".join(_cell(*at(x0, y0, i, j), S, S, int(M[i, j]), hot if on(i, j) else kind, bold=on(i, j))
                       for i in range(M.shape[0]) for j in range(M.shape[1]))
    d.raw(grid(A, ax, ay) + grid(B, bx, by))
    d.text(ax, ay - 34, "A: 2 rows of 3", "s m")
    d.text(ax, ay - 14, "(2, 3)", "t")
    d.text(bx + 2 * (S + G) + 8, by + 26, "B: 3 rows of 2", "s m")
    d.text(bx + 2 * (S + G) + 8, by + 46, "(3, 2)", "t")
    d.text(cx + 2 * (S + G) + 8, cy + 26, "A @ B", "s m")
    d.text(cx + 2 * (S + G) + 8, cy + 46, "(2, 2)", "t")
    d.raw("".join(f'<rect x="{at(cx, cy, i, j)[0]}" y="{at(cx, cy, i, j)[1]}" width="{S}" height="{S}" rx="8" fill="none" '
                  'stroke="var(--st-idle)" stroke-dasharray="4 3"/>' for i in range(2) for j in range(2)))
    for n, (i, j) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
        a, b = n * step, (n + 1) * step
        d.show(grid(A, ax, ay, lambda r, c: r == i, "neutral") + grid(B, bx, by, lambda r, c: c == j, "neutral", "memory"), a, b)
        terms = " + ".join(f"{A[i, k]}×{B[k, j]}" for k in range(3))
        d.ticker(240, 338, [(a, b, f"row {i + 1} · column {j + 1}  =  {terms}  =  {C[i, j]}")], anchor="middle")
        x, y = at(cx, cy, i, j)
        d.show(_cell(x, y, S, S, int(C[i, j]), "cache", bold=True), a + 1.0, b)
        d.show(_cell(x, y, S, S, int(C[i, j]), "cache"), b, d.loop)
    d.caption(0, 2 * step, "One row and one column make one answer")
    d.caption(2 * step, 4 * step, "Every answer is independent, so a GPU does them at once")
    d.caption(4 * step, d.loop - .1, "(2, 3) @ (3, 2) → (2, 2): the 3s match and disappear")
    d.still_draw(grid(A, ax, ay, lambda r, c: r == 0, "neutral") + grid(B, bx, by, lambda r, c: c == 0, "neutral", "memory")
                 + grid(C, cx, cy, lambda r, c: (r, c) == (0, 0), "cache", "cache") + '<text class="t" x="240" y="338" text-anchor="middle">'
                 f'row 1 · column 1  =  1×2 + 2×0 + 0×1  =  {C[0, 0]}</text>')
    d.still("Each answer is one row of A times one column of B, added up.")
    d.still("(2, 3) @ (3, 2) → (2, 2): the 3s match and disappear.")
    return d


def lora_shapes() -> Diagram:
    """A still picture: one big frozen square, and the two thin strips LoRA trains (drawn wider than scale)."""
    from s2a.linalg import lora_params
    n, r = 4096, 16
    full, thin = n * n, lora_params(n, n, r)
    d = Diagram(480, 268, loop=10, title="LoRA trains two thin strips instead of one big square",
                desc=(f"The frozen matrix W is {n:,} by {n:,}: {full / 1e6:.1f} million numbers. LoRA adds B, {n:,} by {r}, times "
                      f"A, {r} by {n:,}: {thin:,} numbers together, {thin / full:.2%} of the square. The strips are drawn much "
                      "thicker than scale."))
    d.raw('<rect x="24" y="40" width="150" height="150" rx="8" fill="var(--fl-idle)" stroke="var(--st-idle)"/>'
          '<text class="h" x="99" y="112" text-anchor="middle">W</text><text class="s m" x="99" y="134" text-anchor="middle">frozen</text>'
          '<text class="h" x="200" y="122" text-anchor="middle">+</text>'
          '<rect x="226" y="40" width="20" height="150" rx="5" fill="var(--fl-compute)" stroke="var(--st-compute)" stroke-width="2"/>'
          '<text class="t" x="236" y="30" text-anchor="middle">B</text>'
          '<rect x="262" y="40" width="150" height="20" rx="5" fill="var(--fl-compute)" stroke="var(--st-compute)" stroke-width="2"/>'
          '<text class="t" x="428" y="56" text-anchor="middle">A</text>'
          f'<text class="s m" x="99" y="30" text-anchor="middle">{n:,} × {n:,}</text>'
          f'<text class="s m" x="262" y="84">{n:,} × {r}  and  {r} × {n:,}</text>'
          '<text class="s m" x="262" y="108">B × A is a full-size update</text>'
          '<text class="s m" x="262" y="128">made from few numbers</text>'
          f'<text class="t" x="99" y="216" text-anchor="middle">{full / 1e6:.1f} million</text>'
          f'<text class="t" x="262" y="216">{thin:,} to train: {thin / full:.2%}</text>'
          f'<text class="s m" x="240" y="250" text-anchor="middle">Strips drawn far thicker than scale.</text>')
    return d


# ----------------------------------------------------------------------------- probability

MODELS = [("Perfect", [0.7, 0.2, 0.1], "The model matches the truth: only the floor is left"),
          ("Close", [0.6, 0.3, 0.1], "Slightly off: a little extra surprise"),
          ("Uniform guess", [1 / 3, 1 / 3, 1 / 3], "“I don’t know” costs more"),
          ("Sure but wrong", [0.05, 0.05, 0.9], "Sure of the wrong answer costs by far the most")]


def cross_entropy_bars() -> Diagram:
    """Cross-entropy is a floor you can't remove (entropy) plus an excess you can (KL)."""
    from s2a.info import cross_entropy, entropy, kl_divergence
    truth = [0.7, 0.2, 0.1]
    H = entropy(truth)
    rows = [(name, q, cross_entropy(truth, q), kl_divergence(truth, q), cap) for name, q, cap in MODELS]
    assert [round(r[2], 3) for r in rows] == [0.802, 0.829, 1.099, 2.707]    # the page's table

    step = 2.7
    d = Diagram(480, 448, loop=step * 4 + 2.6,
                title="Loss = a floor you can't remove + how wrong the model is",
                desc=(f"The true chances of three outcomes are 70%, 20% and 10%, with entropy {H:.3f}. Four models are scored "
                      "against it: " + "; ".join(f"{n} {ce:.3f}, which is {H:.3f} plus {kl:.3f}" for n, _, ce, kl, _ in rows) + "."))
    base, tall = 172, 118
    d.raw('<rect x="16" y="18" width="14" height="14" rx="4" fill="var(--fl-neutral)" stroke="var(--st-neutral)"/><text class="s" x="36" y="30">what really happens</text>'
          '<rect x="196" y="18" width="14" height="14" rx="4" fill="var(--pk-req)"/><text class="s" x="216" y="30">what the model believes</text>'
          f'<line x1="16" x2="464" y1="{base}" y2="{base}" stroke="var(--gline)" stroke-width="1.5"/>')

    def bars(q):
        out = ""
        for k, (p, m) in enumerate(zip(truth, q)):
            x = 52 + k * 146
            out += (f'<rect x="{x}" y="{base - tall * p:.1f}" width="38" height="{tall * p:.1f}" rx="4" fill="var(--fl-neutral)" stroke="var(--st-neutral)"/>'
                    f'<rect x="{x + 44}" y="{base - tall * m:.1f}" width="38" height="{tall * m:.1f}" rx="4" fill="var(--pk-req)"/>'
                    f'<text class="g" x="{x + 19}" y="{base - tall * p - 6:.1f}" text-anchor="middle">{p:.0%}</text>'
                    f'<text class="g" x="{x + 63}" y="{base - tall * m - 6:.1f}" text-anchor="middle">{m:.0%}</text>')
        return out
    for k, nm in enumerate("ABC"):
        d.text(52 + k * 146 + 41, base + 18, f"outcome {nm}", "s m", anchor="middle")
    d.text(16, 224, "loss (cross-entropy)", "s m")
    d.raw(f'<rect x="196" y="212" width="14" height="14" rx="4" fill="var(--pk-tok)"/><text class="s" x="216" y="224">floor: entropy {H:.3f}</text>'
          '<rect x="362" y="212" width="14" height="14" rx="4" fill="var(--pk-warn)"/><text class="s" x="382" y="224">excess: KL</text>')
    unit = 238 / 2.75

    def loss_row(k, bold=False):
        n, _, ce, kl, _ = rows[k]
        y = 244 + k * 38
        return (f'<text class="{"t" if bold else "s"}" x="16" y="{y + 18}">{n}</text>'
                f'<rect x="172" y="{y}" width="{unit * H:.1f}" height="26" rx="5" fill="var(--pk-tok)"/>'
                + (f'<rect x="{172 + unit * H:.1f}" y="{y}" width="{unit * kl:.1f}" height="26" rx="5" fill="var(--pk-warn)"/>' if kl > 1e-9 else "")
                + f'<text class="t" x="{180 + unit * ce:.1f}" y="{y + 18}">{ce:.3f}</text>')
    for k, (n, q, ce, kl, cap) in enumerate(rows):
        a, b = k * step, (k + 1) * step
        last = k == 3
        d.show(bars(q), a, d.loop if last else b)
        d.show(loss_row(k, True), a + .3, b)
        d.show(loss_row(k), b, d.loop)
        d.caption(a, b, cap)
    d.caption(4 * step, d.loop - .1, "Training shrinks the gold part. Nothing removes the green")
    d.still_draw(bars(rows[3][1]) + "".join(loss_row(k) for k in range(4)))
    d.still("Bars on top: the last model. Training shrinks the gold part.")
    return d


# ----------------------------------------------------------------------------- backprop

def backprop_graph() -> Diagram:
    """The page's example, L = (a·b + c)·a: values flow down, gradients flow back up."""
    from s2a.autograd import Value
    a, b, c = Value(2.0), Value(-3.0), Value(10.0)
    m = a * b
    e = m + c
    L = e * a
    L.backward()
    val = {"a": a, "b": b, "c": c, "d": m, "e": e, "L": L}
    assert {k: (v.data, v.grad) for k, v in val.items()} == {
        "a": (2, -2), "b": (-3, 4), "c": (10, 2), "d": (-6, 2), "e": (4, 2), "L": (8, 1)}

    d = Diagram(480, 520, loop=16.4,
                title="Backprop: values go forward, gradients come back",
                desc=("L = (a·b + c)·a with a = 2, b = −3, c = 10. Forward: d = a·b = −6, e = d + c = 4, L = e·a = 8. Backward: "
                      "start with 1 at L. e gets 2 (the value of a) and a gets 4 (the value of e). The plus passes 2 to both d "
                      "and c. The times gives b 2 × 2 = 4 and a 2 × −3 = −6. Because a is used twice its gradients add: 4 − 6 = −2."))
    W, H = 104, 58
    pos = {"a": (24, 40), "b": (170, 40), "c": (330, 160), "d": (170, 160), "e": (250, 280), "L": (170, 392)}
    title = {"a": "a", "b": "b", "c": "c", "d": "d = a × b", "e": "e = d + c", "L": "L = e × a"}
    for k, (x, y) in pos.items():
        d.box(k, x, y, W, H, title[k], kind="neutral" if k in "abc" else "compute", top=True)
    fmt = lambda v: f"{v:+.0f}".replace("+", "").replace("-", "−")
    d.edge("a", "d", sa=("bottom", .75), sb=("left", .5), via=[(102, 189)], both=True)
    d.edge("b", "d", both=True)
    d.edge("d", "e", sa=("bottom", 92 / W), sb=("top", 12 / W), both=True)
    d.edge("c", "e", sa=("bottom", 12 / W), sb=("top", 92 / W), both=True)
    d.edge("e", "L", sa=("bottom", 12 / W), sb=("top", 92 / W), both=True)
    d.edge("a", "L", sa=("bottom", .25), sb=("left", .5), via=[(50, 421)], both=True)

    def value(k):
        x, y = pos[k]
        return f'<text class="t" x="{x + W / 2}" y="{y + 45}" text-anchor="middle">{fmt(val[k].data)}</text>'

    def grad(k, text=None):
        x, y = pos[k]
        t = text or fmt(val[k].grad)
        w = 58 + 8 * max(0, len(t) - 2)
        bx, by = (x, y - 28) if k == "a" else (x + W - 14, y + H - 11)     # a's goes above: its arrows leave below
        return (f'<rect x="{bx}" y="{by}" width="{w}" height="24" rx="12" fill="var(--pk-warn)"/>'
                f'<text class="pk" x="{bx + w / 2}" y="{by + 16}" text-anchor="middle">grad {t}</text>')
    for k in "abc":
        d.raw(value(k))
    # forward
    flows = [("a", "d", .6), ("b", "d", .6), ("d", "e", 2.0), ("c", "e", 2.0), ("e", "L", 3.4), ("a", "L", 3.4)]
    for s, t, at in flows:
        d.packet(s, t, t=at, dur=.8, label=fmt(val[s].data), color="req")
    for k, at in (("d", 1.45), ("e", 2.85), ("L", 4.25)):
        d.glow(k, at, .5)
        d.show(value(k), at, d.loop)
    # backward: gradients retrace the same arrows
    back = 5.6
    d.show(grad("L"), back, d.loop)

    def back_packet(s, t, at, g):
        fwd = d._path(t, s)
        d.packet("", "", t=at, dur=.9, label=g, color="warn", pts=[tuple(p) for p in reversed(fwd)])
    back_packet("L", "e", back + 1.0, "2")
    back_packet("L", "a", back + 1.0, "4")
    d.show(grad("e"), back + 1.95, d.loop)
    d.show(grad("a", "4"), back + 1.95, back + 6.3)
    back_packet("e", "d", back + 3.0, "2")
    back_packet("e", "c", back + 3.0, "2")
    d.show(grad("d"), back + 3.95, d.loop)
    d.show(grad("c"), back + 3.95, d.loop)
    back_packet("d", "b", back + 5.35, "4")
    back_packet("d", "a", back + 5.35, "−6")
    d.show(grad("b"), back + 6.3, d.loop)
    d.show(grad("a", "4 − 6 = −2"), back + 6.3, d.loop)
    d.glow("a", back + 6.3, 1.6, color="memory")
    cy = 492
    d.caption(0, 5.3, "Forward: compute each value and remember it", y=cy)
    d.caption(5.3, back + 2.9, "Backward: × hands each input the other one’s value", y=cy)
    d.caption(back + 2.9, back + 5.2, "+ passes the gradient through unchanged", y=cy)
    d.caption(back + 5.2, back + 7.4, "a is used twice, so its two gradients add up", y=cy)
    d.caption(back + 7.4, d.loop - .1, "One trip back gives every gradient at once", y=cy)
    d.still_draw("".join(value(k) for k in "deL") + "".join(grad(k) for k in "Ledcb") + grad("a", "4 − 6 = −2"))
    d.still("Values go forward along the arrows, gradients come back.")
    d.still("a is used twice, so its two gradients add: 4 − 6 = −2.")
    return d


# ----------------------------------------------------------------------------- the training loop

def loop_laps(w=1.0, x=2.0, y=6.0, lr=0.05, laps=3) -> list[dict]:
    """Fit pred = w·x to one example, with s2a.autograd doing the backward pass."""
    from s2a.autograd import Value
    out = []
    for _ in range(laps):
        W = Value(w)
        pred = W * x
        loss = (pred - y) ** 2
        loss.backward()
        new = w - lr * W.grad
        out.append(dict(w=w, pred=pred.data, loss=loss.data, grad=W.grad, new=new))
        w = new
    return out


def training_loop() -> Diagram:
    """The five lines, one at a time, with the numbers they change."""
    laps = loop_laps()
    assert [round(p["loss"], 2) for p in laps] == [16.0, 5.76, 2.07]
    assert [round(p["new"], 2) for p in laps] == [1.8, 2.28, 2.57]
    lines = ["pred = model(x)", "loss = loss_fn(pred, y)", "optimizer.zero_grad()", "loss.backward()", "optimizer.step()"]
    says = ["Forward: guess, with the current weight", "How wrong was the guess?", "Clear any old gradient first",
            "Backward: which way should the weight move?", "Move the weight a small step that way"]
    tick = [1.7, .72, .6]                          # slow first lap, then faster
    lap_t = [0.0]
    for s in tick:
        lap_t.append(lap_t[-1] + 5 * s)
    end = lap_t[-1]
    d = Diagram(480, 474, loop=end + 3.0,
                title="The training loop, one line at a time",
                desc=("A model with one weight, pred = w × 2, should output 6. " + " ".join(
                    f"Lap {i + 1}: w {p['w']:.2f}, pred {p['pred']:.2f}, loss {p['loss']:.2f}, gradient {p['grad']:.2f}, so w becomes {p['new']:.2f}."
                    for i, p in enumerate(laps))))
    d.text(16, 26, "one weight: pred = w × 2, and it should be 6", "s m")
    mono = 'style="font-family:ui-monospace,Menlo,Consolas,monospace"'
    for i, ln in enumerate(lines):
        d.raw(f'<text class="s" x="30" y="{66 + i * 38}" {mono}>{ln}</text>')
    d.raw('<rect x="16" y="42" width="448" height="192" rx="12" fill="none" stroke="var(--gline)" stroke-width="1.5"/>')
    names = [("w", "weight w"), ("pred", "pred"), ("loss", "loss"), ("grad", "gradient")]
    for j, (_, label) in enumerate(names):
        x = 16 + j * 114
        d.raw(f'<rect x="{x}" y="250" width="106" height="66" rx="11" fill="var(--panel)" stroke="var(--gline)"/>'
              f'<text class="g" x="{x + 53}" y="270" text-anchor="middle">{label}</text>')

    def num(j, v, kind=None):
        return f'<text class="h" x="{16 + j * 114 + 53}" y="301" text-anchor="middle">{v}</text>'
    f2 = lambda v: f"{v:.2f}".replace("-", "−")
    changes = {j: [] for j in range(4)}            # box -> [(time, text)]
    changes[0].append((0, f2(laps[0]["w"])))
    for j in (1, 2, 3):
        changes[j].append((0, "–"))
    for n, p in enumerate(laps):
        s, t0 = tick[n], lap_t[n]
        for i in range(5):
            a, b = t0 + i * s, t0 + (i + 1) * s
            d.show(f'<rect x="20" y="{46 + i * 38}" width="440" height="32" rx="8" fill="var(--pk-req)" opacity=".18"/>'
                   f'<rect x="20" y="{46 + i * 38}" width="5" height="32" rx="2" fill="var(--pk-req)"/>', a, b)
            hit = [1, 2, 3, 3, 0][i]
            v = [f2(p["pred"]), f2(p["loss"]), "0", f2(p["grad"]), f2(p["new"])][i]
            changes[hit].append((a + min(.35, s / 3), v))
            x = 16 + hit * 114
            d.show(f'<rect x="{x}" y="250" width="106" height="66" rx="11" fill="none" stroke="var(--pk-{"tok" if hit == 0 else "req"})" stroke-width="3"/>',
                   a + min(.35, s / 3), b)
            if n == 0:
                d.caption(a, b, says[i])
        d.ticker(464, 26, [(t0, lap_t[n + 1], f"lap {n + 1}")], anchor="end")
    for j, ch in changes.items():
        for (a, v), nxt in zip(ch, ch[1:] + [(d.loop, None)]):
            d.show(num(j, v), a, nxt[0])

    def loss_bar(n):
        p = laps[n]
        y = 332 + n * 30
        w = max(300 * p["loss"] / 16, 3)
        return (f'<text class="s m" x="16" y="{y + 16}">lap {n + 1} loss</text><rect x="92" y="{y}" width="{w:.1f}" height="21" rx="5" fill="var(--pk-warn)"/>'
                f'<text class="t" x="{100 + w:.1f}" y="{y + 16}">{f2(p["loss"])}</text>')
    for n in range(3):
        d.show(loss_bar(n), lap_t[n] + 1.5 * tick[n], d.loop)
    d.caption(lap_t[1], end, "Same five lines again, and again")
    d.caption(end, d.loop - .1, f"The weight heads for 3 and the loss falls")
    last = laps[-1]
    d.still_draw("".join(num(j, v) for j, v in enumerate([f2(last["new"]), f2(last["pred"]), f2(last["loss"]), f2(last["grad"])]))
                 + "".join(loss_bar(n) for n in range(3)))
    d.still("Three laps of the same lines: loss falls 16 → 5.76 → 2.07.")
    return d


TARGETS = {
    "prereqs/images/matmul.svg": matmul,
    "prereqs/images/lora.svg": lora_shapes,
    "prereqs/images/cross-entropy.svg": cross_entropy_bars,
    "prereqs/images/backprop.svg": backprop_graph,
    "prereqs/images/training-loop.svg": training_loop,
}
