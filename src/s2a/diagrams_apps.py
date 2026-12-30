"""Animated pictures for the transformer, tiny GPT, prompting and RAG pages. Registered in :mod:`s2a.diagrams`."""

from __future__ import annotations

from s2a.flowsvg import Diagram, _esc



# ----------------------------------------------------------------------------- transformer block

def transformer_block() -> Diagram:
    """One token's vector travelling down the residual stream, with two additions per block."""
    from s2a.transformer import LLAMA3_8B
    parts = LLAMA3_8B.param_breakdown()
    total = sum(parts.values())
    share = {k: v / total for k, v in parts.items()}
    mlp = next(v for k, v in share.items() if "mlp" in k.lower())
    att = next(v for k, v in share.items() if "att" in k.lower())
    assert round(mlp, 3) == .702 and round(att, 3) == .167        # the page's table

    d = Diagram(480, 540, loop=14.0,
                title="One transformer block: two additions to a running vector",
                desc=("The vector for the token 'it' flows down the residual stream. A copy goes through a norm and attention, which "
                      "brings information from earlier tokens, and is added back. Then a copy goes through a norm and the MLP, "
                      "which works on this token alone, and is added back. Llama 3 8B repeats this 32 times. Its MLPs hold "
                      f"{mlp:.0%} of the parameters and attention {att:.0%}."))
    sx = 74
    d.group(16, 62, 448, 280, "")
    d.raw(f'<text class="g" x="452" y="82" text-anchor="end">one block · repeated {LLAMA3_8B.n_layers}× in Llama 3 8B</text>')
    d.box("in", sx - 44, 12, 88, 34, "“it”", kind="neutral")
    d.raw(f'<path class="edge" d="M{sx} 46 L{sx} 352" style="stroke-width:5"/><path d="M{sx - 9} 350 L{sx + 9} 350 L{sx} 366 z" fill="var(--line)"/>')
    d.box("n1", 130, 98, 66, 44, "norm", kind="idle")
    d.box("att", 222, 98, 226, 44, "Attention", "look at earlier tokens", kind="net")
    d.box("n2", 130, 222, 66, 44, "norm", kind="idle")
    d.box("mlp", 222, 222, 226, 44, "MLP", "think about this one alone", kind="compute")
    for y, n, box in ((120, "n1", "att"), (244, "n2", "mlp")):
        d.raw(f'<path class="edge" d="M{sx} {y} L130 {y}" marker-end="url(#arr)"/><path class="edge" d="M196 {y} L222 {y}" marker-end="url(#arr)"/>'
              f'<path class="edge" d="M335 {y + 22} L335 {y + 58} L{sx + 14} {y + 58}" marker-end="url(#arr)"/>'
              f'<circle cx="{sx}" cy="{y + 58}" r="13" fill="var(--bg)" stroke="var(--line)" stroke-width="2"/>'
              f'<text class="h" x="{sx}" y="{y + 64}" text-anchor="middle">+</text>')
    d.text(16, 392, "what the vector for “it” now holds (an illustration)", "s m")

    def chip(x, w, text, kind):
        return (f'<rect x="{x}" y="404" width="{w}" height="34" rx="9" fill="var(--fl-{kind})" stroke="var(--st-{kind})"/>'
                f'<text class="s" x="{x + w / 2}" y="426" text-anchor="middle">{text}</text>')
    c0, c1, c2 = chip(16, 62, "“it”", "neutral"), chip(84, 166, "+ refers to the cat", "net"), chip(256, 208, "+ so: an animal, a pet", "compute")
    d.show(c0, 0, d.loop)
    d.packet("", "", t=.4, dur=1.0, color="req", pts=[(sx, 50), (sx, 120)])
    d.packet("", "", t=1.5, dur=1.7, color="net", pts=[(sx, 120), (335, 120)])
    d.glow("att", 2.6, 1.0)
    d.packet("", "", t=3.6, dur=1.5, color="net", pts=[(335, 142), (335, 178), (sx, 178)])
    d.show(c1, 5.1, d.loop)
    d.packet("", "", t=5.4, dur=.8, color="req", pts=[(sx, 178), (sx, 244)])
    d.packet("", "", t=6.3, dur=1.7, color="req", pts=[(sx, 244), (335, 244)])
    d.glow("mlp", 7.4, 1.0)
    d.packet("", "", t=8.4, dur=1.5, color="req", pts=[(335, 266), (335, 302), (sx, 302)])
    d.show(c2, 9.9, d.loop)
    d.packet("", "", t=10.2, dur=.8, color="tok", pts=[(sx, 302), (sx, 358)])

    def bar():
        W = 448
        a, m = W * att, W * mlp
        return ('<text class="s m" x="16" y="466">where the parameters are</text>'
                f'<rect x="16" y="474" width="{m:.1f}" height="22" rx="5" fill="var(--pk-req)"/><text class="pk" x="{16 + m / 2:.1f}" y="490" text-anchor="middle">MLPs {mlp:.0%}</text>'
                f'<rect x="{18 + m:.1f}" y="474" width="{a - 2:.1f}" height="22" rx="5" fill="var(--pk-net)"/><text class="pk" x="{17 + m + a / 2:.1f}" y="490" text-anchor="middle">att. {att:.0%}</text>'
                f'<rect x="{18 + m + a:.1f}" y="474" width="{W - m - a - 2:.1f}" height="22" rx="5" fill="var(--fl-idle)" stroke="var(--st-idle)"/>'
                f'<text class="g" x="{17 + m + a + (W - m - a) / 2:.1f}" y="490" text-anchor="middle">rest</text>')
    d.raw(bar())
    d.caption(0, 1.5, "One vector per token runs straight down", y=524)
    d.caption(1.5, 5.3, "1 · Attention gathers from earlier tokens, then adds", y=524)
    d.caption(5.3, 10.1, "2 · The MLP works on this token alone, then adds", y=524)
    d.caption(10.1, d.loop - .1, "Nothing is replaced, only added. On to the next block", y=524)
    d.still_draw(c0 + c1 + c2)
    d.still("Each block adds twice: first from attention, then the MLP.")
    return d


# ----------------------------------------------------------------------------- tiny GPT

TINY_RUN = [  # recorded 2026-12-30 with tools/record_tiny_run.py (PyTorch 2.16, CPU); samples cut to fit
    (0, 4.199, ["Cuw;suqW", ".&!TmCuuOgl,',tKavjeX;ZyKf .QK.ms?qMK'XD"]),
    (100, 2.248, ["Anders loses the uspl, heretie on am come sow", "theane freeare cowe motir."]),
    (250, 1.982, ["Case the sentle usil, that me look all his", "with a vif that in herm,"]),
    (500, 1.797, ["KING HENRY VI:", "I was that not h…"]),
    (1000, 1.686, ["CLARENCE:", "We wish your crifts are comes me reveround,"]),
    (2000, 1.577, ["Cares the senselus leave and honour comes", "To true a freel and her of this."]),
]


def tiny_gpt_learning() -> Diagram:
    """A real run: held-out loss falling while samples turn from noise into something like a play."""
    says = ["Untrained: every letter is a random pick", "It has found spaces, vowels and word lengths", "Short real words: the, that, look, with",
            "It has learned how a play is laid out", "Names, a colon, then a line of speech", "Verse-like lines. The words still mean little"]
    step = 2.7
    d = Diagram(480, 440, loop=step * len(TINY_RUN) + .8,
                title="A tiny GPT learning to write, step by step",
                desc=("A 742,784-parameter model trained on Shakespeare, one character at a time. " + " ".join(
                    f"Step {s}: held-out loss {v:.2f}, it writes '{' / '.join(t)}'." for s, v, t in TINY_RUN)))
    x0, x1, y0, y1 = 52, 452, 54, 196               # plot area; loss 1.5 to 4.3
    X = lambda s: x0 + (x1 - x0) * s / 2000
    Y = lambda v: y1 - (y1 - y0) * (v - 1.4) / (4.3 - 1.4)
    d.text(16, 28, "loss on text it has never seen", "s m")
    grid = "".join(f'<line x1="{x0}" x2="{x1}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="var(--gline)"/><text class="g" x="{x0 - 8}" y="{Y(v) + 4:.1f}" text-anchor="end">{v}</text>'
                   for v in (2, 3, 4)) + "".join(f'<text class="g" x="{X(s):.1f}" y="{y1 + 20}" text-anchor="middle">{s:,}</text>' for s in (0, 500, 1000, 1500, 2000))
    d.raw(grid)
    d.text(x1, y1 + 38, "training steps", "s m", anchor="end")

    def curve(n):
        pts = [(X(s), Y(v)) for s, v, _ in TINY_RUN[:n + 1]]
        line = "M" + " L".join(f"{x:.1f} {y:.1f}" for x, y in pts)
        x, y = pts[-1]
        return (f'<path d="{line}" fill="none" stroke="var(--pk-req)" stroke-width="3" stroke-linejoin="round"/>'
                + "".join(f'<circle cx="{a:.1f}" cy="{b:.1f}" r="4" fill="var(--pk-req)"/>' for a, b in pts)
                + f'<circle cx="{x:.1f}" cy="{y:.1f}" r="7" fill="var(--pk-warn)"/>')

    def screen(n):
        s, v, lines = TINY_RUN[n]
        return (f'<text class="t" x="16" y="268">after {s:,} steps it writes</text><text class="t" x="464" y="268" text-anchor="end">loss {v:.2f}</text>'
                + "".join(f'<text x="32" y="{308 + i * 26}" style="font-family:ui-monospace,Menlo,Consolas,monospace;font-size:14.5px">{_esc(ln)}</text>'
                          for i, ln in enumerate(lines)))
    d.raw('<rect x="16" y="280" width="448" height="74" rx="12" fill="var(--panel)" stroke="var(--gline)"/>')
    for n in range(len(TINY_RUN)):
        a, b = n * step, d.loop if n == len(TINY_RUN) - 1 else (n + 1) * step
        d.show(curve(n) + screen(n), a, b)
        d.caption(a, b - (.1 if b == d.loop else 0), says[n], y=392)
    d.text(240, 424, "A real run, recorded. It knows letters, not meaning.", "s m", anchor="middle")
    d.still_draw(curve(5) + screen(5) + '<text class="s" x="240" y="392" text-anchor="middle">The loss falls from 4.20 to 1.58 in 2,000 steps.</text>')
    return d


# ----------------------------------------------------------------------------- prompting

def chat_template() -> Diagram:
    """Messages become one string with an open assistant turn; the model just continues it."""
    from s2a.prompting import render_chatml
    msgs = [{"role": "system", "content": "Classify reviews. One word."},
            {"role": "user", "content": "Arrived broken, no reply."}]
    lines = render_chatml(msgs).rstrip("\n").split("\n")
    assert lines == ["<|im_start|>system", "Classify reviews. One word.<|im_end|>", "<|im_start|>user",
                     "Arrived broken, no reply.<|im_end|>", "<|im_start|>assistant"]
    d = Diagram(480, 512, loop=14.0,
                title="What the model actually receives",
                desc=("Your code sends a system message and a user message. The chat template joins them into one string with "
                      "special markers and leaves an assistant turn open at the end. The model continues the text: it writes "
                      "'negative' and then the end marker. Your app reads that as the assistant's message."))
    d.box("sys", 16, 40, 218, 58, "system", msgs[0]["content"], kind="net", top=True)
    d.box("usr", 246, 40, 218, 58, "user", msgs[1]["content"], kind="compute", top=True)
    d.text(16, 28, "what your code sends", "s m")
    d.text(16, 152, "what the model sees: one long string", "s m")
    d.raw('<rect x="16" y="164" width="448" height="206" rx="12" fill="var(--panel)" stroke="var(--gline)"/>')
    y = lambda i: 192 + i * 27
    colour = ["net", "net", "req", "req", "tok"]

    def line(i):
        s = lines[i]
        out, rest = "", s
        spans = []
        while rest:
            k = min([p for p in (rest.find("<|im_start|>"), rest.find("<|im_end|>")) if p >= 0], default=-1)
            if k < 0:
                spans.append((rest, False)); break
            if k:
                spans.append((rest[:k], False))
            m = "<|im_start|>" if rest[k:].startswith("<|im_start|>") else "<|im_end|>"
            spans.append((m, True)); rest = rest[k + len(m):]
        out = "".join(f'<tspan{" style=" + chr(34) + "fill:var(--pk-warn);font-weight:700" + chr(34) if mk else ""}>{_esc(t)}</tspan>' for t, mk in spans)
        return (f'<rect x="26" y="{y(i) - 16}" width="4" height="22" rx="2" fill="var(--pk-{colour[i]})"/>'
                f'<text x="40" y="{y(i)}" style="font-family:ui-monospace,Menlo,Consolas,monospace;font-size:14px">{out}</text>')
    d.packet("", "", t=.8, dur=1.1, color="net", pts=[(125, 98), (125, 190)])
    d.packet("", "", t=2.4, dur=1.1, color="req", pts=[(355, 98), (355, 244)])
    at = [1.8, 2.0, 3.4, 3.6, 5.0]
    for i, t in enumerate(at):
        d.show(line(i), t, d.loop)
    typed = [("neg", 7.0), ("ative", 7.6)]
    mono = "font-family:ui-monospace,Menlo,Consolas,monospace;font-size:14px;font-weight:700"
    ans = lambda s, end=False: (f'<text x="40" y="{y(5)}" style="{mono}"><tspan style="fill:var(--pk-tok)">{s}</tspan>'
                                + ('<tspan style="fill:var(--pk-warn)">&lt;|im_end|&gt;</tspan>' if end else "") + "</text>")
    cursor = f'<rect x="40" y="{y(5) - 13}" width="9" height="17" fill="var(--pk-tok)"/>'
    d.show(cursor, 5.2, 7.0)
    d.show(ans("neg"), 7.0, 7.6)
    d.show(ans("negative"), 7.6, 8.4)
    d.show(ans("negative", True), 8.4, d.loop)
    d.text(452, y(6) + 4, "gold = special marker tokens", "s m", anchor="end")
    d.text(16, 402, "what your app gets back", "s m")
    d.raw('<rect x="16" y="412" width="218" height="50" rx="11" fill="none" stroke="var(--st-idle)" stroke-dasharray="4 3"/>')
    back = ('<rect x="16" y="412" width="218" height="50" rx="11" fill="var(--fl-cache)" stroke="var(--st-cache)"/>'
            '<text class="t" x="125" y="433" text-anchor="middle">assistant</text><text class="s m" x="125" y="451" text-anchor="middle">negative</text>')
    d.packet("", "", t=9.2, dur=1.0, color="tok", pts=[(125, y(5) + 8), (125, 410)])
    d.show(back, 10.2, d.loop)
    d.caption(0, 5.0, "The chat template joins your messages into one string", y=494)
    d.caption(5.0, 7.0, "It leaves the assistant’s turn open…", y=494)
    d.caption(7.0, 9.1, "…and the model simply continues the text", y=494)
    d.caption(9.1, d.loop - .1, "The end marker tells your app the turn is over", y=494)
    d.still_draw("".join(line(i) for i in range(5)) + ans("negative", True) + back)
    d.still("Your messages become one string. The model continues it.")
    return d


# ----------------------------------------------------------------------------- RAG

RAG_DOCS = [("Refunds", "Refunds go back to the original card within 5 business days of the return."),
            ("Returns", "Send a product back within 30 days. Get your money back once the item arrives."),
            ("Shipping", "Orders ship in 2 days. Express shipping costs extra."),
            ("Warranty", "The warranty covers a broken product for one year from the order date."),
            ("Account", "Change your password or card on the account page."),
            ("Gift cards", "Gift cards never expire and can't be exchanged for money.")]
RAG_QUESTION = "How many days until I get my money back?"


def rag_flow() -> Diagram:
    """Two searches, one merged list, and an answer that can be checked. Rankings from s2a.rag."""
    from s2a.rag import Chunk, Retriever
    r = Retriever([Chunk(h.lower() + ".md", h, t) for h, t in RAG_DOCS], dim=3)
    top = {m: [c.heading for c in r.search(RAG_QUESTION, 3, m)] for m in ("bm25", "dense", "hybrid")}
    assert top["bm25"] == ["Returns", "Refunds", "Gift cards"] and top["dense"] == ["Returns", "Refunds", "Warranty"]
    assert top["hybrid"][:2] == ["Returns", "Refunds"]

    d = Diagram(480, 624, loop=16.0,
                title="RAG: look it up first, then answer",
                desc=(f"The question '{RAG_QUESTION}' goes to two searches over six help pages. Keyword search ranks "
                      f"{', '.join(top['bm25'])}. Dense search ranks {', '.join(top['dense'])}. Merging the lists keeps the two "
                      "pages both agree on. Those go into the prompt as numbered sources, and the model answers: within 5 "
                      "business days of the return, citing source 2."))
    d.box("q", 40, 14, 400, 40, RAG_QUESTION, kind="neutral")
    d.box("kw", 16, 92, 216, 46, "Keyword search", "same words", kind="compute")
    d.box("de", 248, 92, 216, 46, "Dense search", "similar meaning", kind="net")
    d.edge("q", "kw", sa=("bottom", .21), sb="top")
    d.edge("q", "de", sa=("bottom", .79), sb="top")
    y0 = 152

    def lists(x, names, colour):
        out = ""
        for i, n in enumerate(names):
            both = n in top["bm25"] and n in top["dense"]
            out += (f'<rect x="{x}" y="{y0 + i * 32}" width="216" height="27" rx="7" fill="var(--fl-{"cache" if both else "idle"})" stroke="var(--st-{"cache" if both else "idle"})"/>'
                    f'<text class="s" x="{x + 12}" y="{y0 + 18.5 + i * 32}">{i + 1} · {n}</text>')
        return out
    d.box("mg", 130, 276, 220, 46, "Merge the two lists", "keep the best 2", kind="cache")
    d.edge("kw", "mg", sa=("bottom", .1), sb="left", via=[(37.6, 299)])
    d.edge("de", "mg", sa=("bottom", .9), sb="right", via=[(442.4, 299)])
    d.edges[-1]["pts"], d.edges[-2]["pts"] = [(442.4, 246), (442.4, 299), (350, 299)], [(37.6, 246), (37.6, 299), (130, 299)]
    d.raw(f'<rect x="16" y="356" width="448" height="106" rx="12" fill="var(--panel)" stroke="var(--gline)"/>'
          '<text class="g" x="28" y="376">the prompt</text>')
    d.raw('<path class="edge" d="M240 322 L240 354" marker-end="url(#arr)"/><path class="edge" d="M240 462 L240 490" marker-end="url(#arr)"/>')
    d.box("llm", 160, 492, 160, 34, "Model", kind="compute")
    src = ('<text class="s" x="28" y="400"><tspan font-weight="700">[1] Returns</tspan>  …money back once the item arrives.</text>'
           '<text class="s" x="28" y="422"><tspan font-weight="700">[2] Refunds</tspan>  …within 5 business days of the return.</text>')
    rule = '<text class="s m" x="28" y="448">Answer only from the sources, and cite them.</text>'
    ans = ('<rect x="50" y="544" width="380" height="36" rx="11" fill="var(--fl-cache)" stroke="var(--st-cache)"/>'
           '<text class="t" x="240" y="567" text-anchor="middle">Within 5 business days of the return [2]</text>')
    d.packet("q", "kw", t=.8, dur=.9)
    d.packet("q", "de", t=.8, dur=.9, color="net")
    d.glow("kw", 1.7, .8)
    d.glow("de", 1.7, .8)
    d.raw("".join(f'<rect x="{x}" y="{y0 + i * 32}" width="216" height="27" rx="7" fill="none" stroke="var(--st-idle)" stroke-dasharray="4 3"/>'
                  for x in (16, 248) for i in range(3)))                       # empty slots until the results arrive
    d.show(lists(16, top["bm25"], "req") + lists(248, top["dense"], "net"), 2.5, d.loop)
    d.packet("", "", t=5.2, dur=1.1, pts=[(37.6, 246), (37.6, 299), (126, 299)])
    d.packet("", "", t=5.2, dur=1.1, color="net", pts=[(442.4, 246), (442.4, 299), (354, 299)])
    d.glow("mg", 6.3, .8)
    d.packet("", "", t=7.2, dur=.7, color="tok", pts=[(240, 322), (240, 354)])
    d.show(src, 7.9, d.loop)
    d.show(rule, 8.5, d.loop)
    d.packet("", "", t=10.6, dur=.6, color="req", pts=[(240, 462), (240, 490)])
    d.glow("llm", 11.2, .9)
    d.show(ans, 12.1, d.loop)
    cy = 608
    d.caption(0, 2.5, "The question goes to two different searches", y=cy)
    d.caption(2.5, 5.2, "Each finds a page the other doesn’t. Green: both agree", y=cy)
    d.caption(5.2, 7.9, "Merging rewards pages that both lists rank high", y=cy)
    d.caption(7.9, 10.6, "The best chunks go into the prompt, numbered", y=cy)
    d.caption(10.6, d.loop - .1, "The answer cites its source, so you can check it", y=cy)
    d.still_draw(lists(16, top["bm25"], "req") + lists(248, top["dense"], "net") + src + rule + ans)
    d.still("Two searches, one merged list, and an answer you can check.")
    return d


TARGETS = {
    "04-architectures/images/transformer-block.svg": transformer_block,
    "05-training/images/tiny-gpt.svg": tiny_gpt_learning,
    "07-applications/images/chat-template.svg": chat_template,
    "07-applications/images/rag.svg": rag_flow,
}
