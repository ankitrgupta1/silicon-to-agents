"""Animated pictures for the Foundations pages. Registered in :mod:`s2a.diagrams`.

Every number shown is computed by the code the page teaches: ``s2a.bpe``, ``s2a.positions``,
``s2a.attention`` and ``s2a.lm``.
"""

from __future__ import annotations

import math

import numpy as np

from s2a.flowsvg import Diagram


def _pill(x, y, w, h, text, kind="neutral", cls="s", bold=False):
    return (f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h}" rx="8" fill="var(--fl-{kind})" stroke="var(--st-{kind})"'
            + (' stroke-width="2.5"' if bold else "") + "/>"
            f'<text class="{cls}" x="{x + w / 2:.1f}" y="{y + h / 2 + 5:.1f}" text-anchor="middle">{text}</text>')


# ----------------------------------------------------------------------------- tokenization

def bpe_merge_steps(text: str, corpus: str) -> list[tuple[str, int, list[str]]]:
    """(new token, times its pair appears in the corpus, tokens of ``text`` so far) after each merge."""
    from s2a.bpe import BPETokenizer
    full = BPETokenizer().train(corpus, vocab_size=400)
    steps = []
    for n in range(1, len(full.merges) + 1):
        before = BPETokenizer().train(corpus, 256 + n - 1)
        tok = BPETokenizer().train(corpus, 256 + n)
        new = tok.vocab[255 + n].decode()
        saved = len(before.encode(corpus)) - len(tok.encode(corpus))
        steps.append((new, saved, tok.tokens(text)))
    return steps


def bpe_merges() -> Diagram:
    """A tokenizer learning: the commonest neighbouring pair is glued together, again and again."""
    from s2a.bpe import BPETokenizer
    corpus = "the cat sat on the mat. the cat ate the rat. the rat sat on the cat on the mat."
    text = "the cat sat on the mat"
    steps = bpe_merge_steps(text, corpus)[:12]
    assert steps[-1][2] == ["the", " cat", " sat", " on", " the", " mat"]
    trained = BPETokenizer().train(corpus, 256 + 12)
    unseen = trained.tokens(" cats")
    assert unseen == [" cat", "s"]
    show = lambda s: s.replace(" ", "␣")

    step, t0 = 1.15, 1.6
    end = t0 + step * len(steps)
    d = Diagram(480, 372, loop=end + 5.4,
                title="A tokenizer learning by merging pairs",
                desc=("The sentence 'the cat sat on the mat' starts as 22 single characters. The pair of neighbours that "
                      "appears most often in the training text is glued into one new token, and this repeats. After 12 "
                      "merges (at, th, the, ␣the and so on) the sentence is 6 tokens, one per word, each with its leading "
                      "space. An unseen word, ' cats', falls back to two pieces: ␣cat and s."))
    d.text(16, 28, "“the cat sat on the mat”   (␣ is a space)", "s m")
    n_chars = len(text)
    unit = 448 / n_chars

    def row(tokens, new=None):
        out, x = "", 16.0
        for tk in tokens:
            w = unit * len(tk)
            out += _pill(x + .8, 44, w - 1.6, 36, show(tk), "memory" if tk == new else "compute" if len(tk) > 1 else "neutral",
                         bold=tk == new)
            x += w
        return out

    def chip(i, s, new=False):
        return _pill(16 + (i % 6) * 75.2, 156 + (i // 6) * 42, 70, 32, show(s), "memory" if new else "cache", bold=new)

    d.show(row(list(text)), 0, t0)
    d.ticker(464, 28, [(0, t0, f"{n_chars} tokens")], anchor="end")
    d.text(16, 142, "Vocabulary learned so far (after the 256 bytes)", "s m")
    d.raw("".join(f'<rect x="{16 + (i % 6) * 75.2:.1f}" y="{156 + (i // 6) * 42}" width="70" height="32" rx="8" fill="none" '
                  'stroke="var(--st-idle)" stroke-dasharray="4 3"/>' for i in range(12)))
    d.caption(0, t0, "Start: one token per character")
    for i, (new, count, tokens) in enumerate(steps):
        a, b = t0 + i * step, t0 + (i + 1) * step
        last = i == len(steps) - 1
        d.show(row(tokens, new), a, b)
        if last:
            d.show(row(tokens), b, d.loop)
        d.ticker(464, 28, [(a, d.loop if last else b, f"{len(tokens)} tokens")], anchor="end")
        d.ticker(16, 110, [(a, b, f"merge {i + 1}:  “{show(new)}”  found {count} time{'s' if count > 1 else ''} in the training text")], cls="s")
        d.show(chip(i, new, True), a, b)
        d.show(chip(i, new), b, d.loop)
    d.caption(t0, t0 + 4 * step, "Glue the commonest pair of neighbours. Repeat.")
    d.caption(t0 + 4 * step, end, "Pieces of common words grow into whole words")
    d.caption(end, end + 2.4, f"{n_chars} characters became {len(steps[-1][2])} tokens")
    d.caption(end + 2.4, d.loop - .1, "A new word still works: it splits into known pieces")

    def cats():
        x, out = 158.0, '<text class="s m" x="16" y="277">unseen “␣cats”  →</text>'
        for tk in unseen:
            w = 30 + 12 * len(tk)
            out += _pill(x, 256, w, 34, show(tk), "compute")
            x += w + 8
        return out
    d.show(cats(), end + 2.4, d.loop)
    d.still_draw(row(steps[-1][2]) + "".join(chip(i, s[0]) for i, s in enumerate(steps)) + cats()
                 + f'<text class="t" x="464" y="28" text-anchor="end">{len(steps[-1][2])} tokens</text>')
    d.still("The commonest neighbours are merged, over and over: 12 merges")
    d.still(f"turn {n_chars} characters into {len(steps[-1][2])} tokens. Unseen words split into pieces.")
    return d


# ----------------------------------------------------------------------------- positions

def rope_dials() -> Diagram:
    """RoPE: moving both tokens turns both arrows, so only the gap changes the score."""
    from s2a.positions import apply_rope, rope_frequencies
    base = 100.0                                    # 4 numbers = 2 pairs: 1 and 0.1 radians per position
    fast, slow = rope_frequencies(4, base)
    ang_q, ang_k = (0.0, 0.0), (-0.9, 0.6)          # where each arrow points before any rotation
    vec = lambda a: np.array([[math.cos(a[0]), math.sin(a[0]), math.cos(a[1]), math.sin(a[1])]])
    score = lambda m, n: float((apply_rope(vec(ang_q), [m], base) @ apply_rope(vec(ang_k), [n], base).T).item())
    states = [(3, 0), (4, 1), (5, 2), (6, 3), (7, 4), (8, 4), (9, 4), (10, 4)]
    together = 5                                    # the first five keep a gap of 3
    assert len({round(score(m, n), 6) for m, n in states[:together]}) == 1
    assert len({round(score(m, n), 2) for m, n in states[together - 1:]}) == 4

    step, turn = 1.3, 0.45
    d = Diagram(480, 440, loop=step * len(states) + 1.4,
                title="RoPE: the score depends on the gap, not the position",
                desc=("Two dials, one that turns fast (1 radian per position) and one that turns slowly (0.1). On each, a "
                      "query arrow and a key arrow. When both tokens move along by one position, both arrows turn by the "
                      "same amount, so the angle between them, and the attention score, stays "
                      f"{score(3, 0):.2f}. When only the query moves on, the angle changes and so does the score."))
    cells = 11
    cw = 448 / cells
    d.text(16, 28, "position in the text", "s m")
    d.raw("".join(f'<rect x="{16 + i * cw + 1:.1f}" y="38" width="{cw - 2:.1f}" height="34" rx="6" fill="var(--fl-idle)" stroke="var(--st-idle)"/>'
                  f'<text class="g" x="{16 + (i + .5) * cw:.1f}" y="60" text-anchor="middle">{i}</text>' for i in range(cells)))
    centres = [(126, 220), (354, 220)]
    R = 78
    for (cx, cy), name in zip(centres, ("fast pair", "slow pair")):
        d.raw(f'<circle cx="{cx}" cy="{cy}" r="{R}" fill="var(--panel)" stroke="var(--gline)" stroke-width="1.5"/>'
              f'<circle cx="{cx}" cy="{cy}" r="3.5" fill="var(--line)"/>'
              f'<text class="g" x="{cx}" y="{cy + R + 22}" text-anchor="middle">{name}: {("1 radian", "0.1 radian")[name == "slow pair"]} per position</text>')

    def arrow(cx, cy, a, color, r):
        x, y = cx + r * math.cos(a), cy + r * math.sin(a)
        hx = [(x + 11 * math.cos(a + math.pi + s), y + 11 * math.sin(a + math.pi + s)) for s in (.42, -.42)]
        return (f'<path d="M{cx} {cy} L{x:.1f} {y:.1f} M{hx[0][0]:.1f} {hx[0][1]:.1f} L{x:.1f} {y:.1f} L{hx[1][0]:.1f} {hx[1][1]:.1f}" '
                f'fill="none" stroke="var(--pk-{color})" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>')

    def spin(fragment, cx, cy, angles):
        """Turn a fragment to each angle in order, resting at each one."""
        name = d._name("sp")
        stops = [f"0% {{ transform: rotate({angles[0]:.4f}rad) }}"]
        for i in range(1, len(angles)):
            a = i * step
            stops.append(f"{d._p(a):.3f}% {{ transform: rotate({angles[i - 1]:.4f}rad) }} "
                         f"{d._p(a + turn):.3f}% {{ transform: rotate({angles[i]:.4f}rad) }}")
        stops.append(f"100% {{ transform: rotate({angles[-1]:.4f}rad) }}")
        d.kf.append(f"@keyframes {name} {{ {' '.join(stops)} }}")
        d.anims.append(f'<g class="anim packet" style="animation-name:{name};transform-origin:{cx}px {cy}px">{fragment}</g>')

    still = ""
    for j, (cx, cy) in enumerate(centres):
        th = (fast, slow)[j]
        for which, ang, color, r in ((1, ang_k, "warn", R - 20), (0, ang_q, "req", R - 8)):
            spin(arrow(cx, cy, ang[j], color, r), cx, cy, [th * s[which] for s in states])
            still += arrow(cx, cy, ang[j] + th * states[0][which], color, r)

    def cell(i, text, color, y=38):
        return (f'<rect x="{16 + i * cw + 1:.1f}" y="{y}" width="{cw - 2:.1f}" height="34" rx="6" fill="var(--pk-{color})"/>'
                f'<text class="pk" x="{16 + (i + .5) * cw:.1f}" y="{y + 22}" text-anchor="middle">{text}</text>')

    def readout(m, n):
        return (f'<text class="t" x="16" y="362">gap {m - n}</text>'
                f'<text class="t" x="464" y="362" text-anchor="end">score {score(m, n):.2f}</text>'
                f'<rect x="90" y="352" width="{100 * max(score(m, n), 0):.1f}" height="11" rx="5" fill="var(--pk-tok)"/>')
    for i, (m, n) in enumerate(states):
        a, b = i * step, d.loop if i == len(states) - 1 else (i + 1) * step
        d.show(cell(n, "key", "warn") + cell(m, "query", "req") + readout(m, n), a, b)
    d.raw(f'<circle cx="16" cy="96" r="0"/><text class="s" x="16" y="104" style="fill:var(--pk-req)" font-weight="700">query arrow</text>'
          f'<text class="s" x="112" y="104" style="fill:var(--pk-warn)" font-weight="700">key arrow</text>')
    d.caption(0, step * together, "Both tokens move along: both arrows turn, the score stays put")
    d.caption(step * together, d.loop - .1, "Only the query moves on: the gap grows, and the score changes")
    d.still_draw(still + cell(0, "key", "warn") + cell(3, "query", "req") + readout(3, 0))
    d.still(f"Query at 3 and key at 0, or 7 and 4: gap 3 both times, score {score(3, 0):.2f}.")
    d.still(f"Move only the query, to 8, and the score becomes {score(8, 4):.2f}.")
    return d


# ----------------------------------------------------------------------------- attention

def attention_flow() -> Diagram:
    """One token's attention: ask, score, softmax, blend. Numbers from s2a.attention's toy example."""
    from s2a.attention import TOY, attention_weights
    toks, Q, K = TOY["tokens"], TOY["Q"], TOY["K"]
    me = toks.index("it")
    scores = (Q @ K.T / math.sqrt(K.shape[1]))[me]
    w = attention_weights(Q, K)[me]
    pct = [round(100 * v) for v in w]
    assert toks[int(np.argmax(w))] == "cat" and pct[1] == 75 and sum(pct) == 100 and w[me + 1:].sum() == 0

    d = Diagram(480, 520, loop=15.0,
                title="Attention: how “it” finds “cat”",
                desc=("The sentence is 'The cat sat because it was tired'. The token 'it' sends its query to itself and every "
                      "earlier token; 'was' and 'tired' come later and are hidden by the causal mask. Each key gives a score: "
                      + ", ".join(f"{t} {s:.2f}" for t, s in zip(toks[:me + 1], scores)) + ". Softmax turns the scores into "
                      "shares that add to 100%: " + ", ".join(f"{t} {p}%" for t, p in zip(toks, pct[:me + 1])) +
                      ". What attention adds to 'it' is a blend of the values in those shares, so it is mostly 'cat'."))
    n = len(toks)
    gap = 5
    free = 448 - gap * (n - 1) - sum(8.6 * len(t) for t in toks)      # share the spare width evenly
    ws = [8.6 * len(t) + free / n for t in toks]
    xs = [16 + sum(ws[:i]) + gap * i for i in range(n)]
    mid = [x + w_ / 2 for x, w_ in zip(xs, ws)]
    d.box("q", 150, 22, 180, 46, "“it” asks", "query: which noun?", kind="compute")
    for i, t in enumerate(toks):
        d.box(f"k{i}", round(xs[i], 1), 146, round(ws[i], 1), 40, t, "", kind="idle" if i > me else "neutral")
    for i in range(me + 1):
        d.edge("q", f"k{i}", sa=("bottom", .14 + .18 * i), sb="top")
    d.raw(f'<text class="s m" x="{(xs[me + 1] + xs[me + 2] + ws[me + 2]) / 2:.1f}" y="134" text-anchor="middle">hidden: later</text>')
    base_y, H = 366, 120
    d.text(464, 212, "← score", "s m", anchor="end")
    d.text(464, 350, "← share", "s m", anchor="end")
    d.raw(f'<line x1="16" x2="464" y1="{base_y}" y2="{base_y}" stroke="var(--gline)" stroke-width="1.5"/>')
    d.box("out", 116, 420, 248, 46, "what attention adds to “it”", "", kind="cache")

    def score_txt(i):
        return f'<text class="t" x="{mid[i]:.1f}" y="212" text-anchor="middle">{scores[i]:.2f}</text>'

    def bar(i):
        h = max(2.0, H * float(w[i]))
        return (f'<rect x="{mid[i] - 20:.1f}" y="{base_y - h:.1f}" width="40" height="{h:.1f}" rx="4" fill="var(--pk-{"tok" if i == 1 else "req"})"/>'
                f'<text class="t" x="{mid[i]:.1f}" y="{base_y - h - 7:.1f}" text-anchor="middle">{pct[i]}%</text>')

    t_score, t_soft, t_mix = 1.0, 4.6, 8.6
    for i in range(me + 1):
        a = t_score + .45 * i
        d.packet("q", f"k{i}", t=a, dur=.6, label="", color="req")
        d.glow(f"k{i}", a + .6, .5, color="compute")
        d.reveal(score_txt(i), a + .7)
        d.reveal(bar(i), t_soft + .25)
    for i in range(me + 1):
        d.packet("", "", t=t_mix + .1 + .35 * i, dur=1.0, color="tok" if i == 1 else "req",
                 pts=[(mid[i], base_y + 8), (140 + i * 50, 416)])
    d.glow("out", t_mix + 2.5, 1.4)
    mix = '<text class="s m" x="240" y="484" text-anchor="middle">mostly “cat”, with a little of everything else</text>'
    d.reveal(mix, t_mix + 2.6)
    d.caption(0, t_soft, "1 · “it” compares its query with every key up to itself", y=508)
    d.caption(t_soft, t_mix, "2 · Softmax turns scores into shares that add to 100%", y=508)
    d.caption(t_mix, d.loop - .1, "3 · Blend the values in those shares", y=508)
    d.still("“it” scores itself and earlier words, then blends their values.")
    return d


# ----------------------------------------------------------------------------- next-token objective

LM_STEPS = [  # context shown, candidates with made-up probabilities, the word that really came next
    ("The capital of", [("the", .30), ("a", .12), ("France", .05), ("Spain", .04)], "France"),
    ("The capital of France", [("is", .60), ("was", .10), (",", .08), ("has", .04)], "is"),
    ("The capital of France is", [("Paris", .80), ("a", .05), ("the", .04), ("Lyon", .01)], "Paris"),
]


def next_token_loss() -> Diagram:
    """The training objective: guess, see the real next token, pay for the surprise."""
    from s2a.lm import perplexity
    ps = [dict(c)[y] for _, c, y in LM_STEPS]
    losses = [-math.log(p) for p in ps]
    mean = sum(losses) / 3
    ppl = perplexity(mean)
    assert [round(x, 2) for x in losses] == [3.0, .51, .22]

    step = 4.0
    d = Diagram(480, 470, loop=step * 3 + 4.0,
                title="Predict the next token, pay for the surprise",
                desc=("Three guesses on 'The capital of France is Paris', with made-up probabilities. After 'The capital of' "
                      "the model gives 'France' 5%, so the loss is 3.00. After 'France' it gives 'is' 60%: loss 0.51. After "
                      f"'is' it gives 'Paris' 80%: loss 0.22. The average loss is {mean:.2f}, a perplexity of {ppl:.1f}."))
    d.text(16, 26, "the model reads", "s m")
    d.text(16, 92, "and guesses what comes next (made-up odds)", "s m")
    d.text(16, 296, "loss = −ln(probability it gave the real word)", "s m")

    def state(i, reveal):
        ctx, cand, y = LM_STEPS[i]
        out = _pill(16, 38, 30 + 8.4 * len(ctx), 32, ctx, "neutral")
        x = 16 + 30 + 8.4 * len(ctx) + 8
        out += _pill(x, 38, 74, 32, y if reveal else "?", "cache" if reveal else "idle", bold=reveal)
        for j, (tk, p) in enumerate(cand):
            yy = 106 + j * 42
            hit = reveal and tk == y
            out += (f'<text class="{"t" if hit else "s"}" x="80" y="{yy + 21}" text-anchor="end">{tk}</text>'
                    f'<rect x="92" y="{yy + 4}" width="{max(300 * p, 3):.1f}" height="24" rx="5" fill="var(--pk-{"tok" if hit else "req"})"'
                    + ("" if hit or not reveal else ' opacity=".35"') + "/>"
                    f'<text class="{"t" if hit else "s m"}" x="{100 + 300 * p:.1f}" y="{yy + 21}">{p:.0%}</text>')
        return out

    def loss(i):
        x = 16 + i * 152
        h = 92 * losses[i] / 3.0
        return (f'<rect x="{x}" y="{408 - h:.1f}" width="40" height="{h:.1f}" rx="5" fill="var(--pk-warn)"/>'
                f'<text class="t" x="{x + 50}" y="394">{losses[i]:.2f}</text>'
                f'<text class="s m" x="{x + 50}" y="376">“{LM_STEPS[i][2]}”</text>')
    d.raw('<line x1="16" x2="464" y1="409" y2="409" stroke="var(--gline)" stroke-width="1.5"/>')
    for i in range(3):
        a = i * step
        d.show(state(i, False), a, a + 1.6)
        d.show(state(i, True), a + 1.6, d.loop if i == 2 else a + step)
        d.show(loss(i), a + 1.9, d.loop)
        what = ["Only 5% on the right word: a big loss", "60% on the right word: a small loss", "80% on the right word: smaller still"][i]
        d.caption(a, a + 1.6, "It spreads 100% over every token it knows", y=446)
        d.caption(a + 1.6, a + step, what, y=446)
    d.caption(3 * step, d.loop - .1, f"Average loss {mean:.2f}. Training nudges the weights to lower it", y=446)
    d.still_draw(state(2, True) + "".join(loss(i) for i in range(3)))
    d.still(f"Three guesses, three losses: average {mean:.2f}, perplexity {ppl:.1f}.")
    return d


TARGETS = {
    "03-foundations/images/bpe-merges.svg": bpe_merges,
    "03-foundations/images/rope.svg": rope_dials,
    "03-foundations/images/attention.svg": attention_flow,
    "03-foundations/images/next-token.svg": next_token_loss,
}
