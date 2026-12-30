"""flowsvg: animated architecture diagrams where packets travel along the edges.

A diagram is a short Python spec: boxes, edges, and a timeline of steps (a packet moves
along an edge, a box lights up, a caption changes). The output is one self-contained SVG:

- CSS keyframes only, so it plays inside a GitHub ``<img>`` and on the site;
- light and dark via ``prefers-color-scheme``;
- with ``prefers-reduced-motion`` the packets disappear and a still diagram remains, with a
  numbered badge on each edge in the order things happen, and a written summary.

The specs for the site's diagrams live in :mod:`s2a.diagrams`; ``python -m s2a.diagrams``
rebuilds every SVG after a spec changes (a test fails if a committed SVG is out of date).

Usage::

    d = Diagram(480, 640, loop=14, title="...", desc="...")
    d.box("app", 90, 20, 300, 46, "App backend", "the product's servers", kind="neutral")
    d.edge("app", "gw", step=1)
    d.packet("app", "gw", t=1.0, dur=0.6, label="prompt")
    d.glow("gw", t=1.6, dur=0.8)
    d.caption(1.6, 2.6, "Gateway checks the key and rate limits")
    d.save("out.svg")
"""

from __future__ import annotations

import html
import math

PALETTE = {
    #            light fill, light stroke, dark fill, dark stroke
    "compute": ("#dbe7ff", "#2f6feb", "#12264a", "#4493f8"),
    "net": ("#ece2ff", "#8250df", "#2a1a4a", "#ab7df8"),
    "memory": ("#fff1c2", "#bf8700", "#3a2a07", "#d29922"),
    "cache": ("#d8f5df", "#1a7f37", "#0f2d18", "#3fb950"),
    "neutral": ("#eef1f4", "#8c959f", "#21262d", "#8b949e"),
    "idle": ("#f6f8fa", "#c1c8cf", "#161b22", "#484f58"),
    "bad": ("#ffebe9", "#cf222e", "#3a1213", "#f85149"),
}
PACKET = {  # packet colours: light, dark
    "req": ("#2f6feb", "#4493f8"),
    "tok": ("#1a7f37", "#3fb950"),
    "net": ("#8250df", "#ab7df8"),
    "warn": ("#bf8700", "#d29922"),
    "bad": ("#cf222e", "#f85149"),
}


def _esc(s):
    return html.escape(str(s), quote=True)


class Diagram:
    def __init__(self, w, h, loop, title, desc, hold=1.2):
        self.w, self.h, self.loop, self.title, self.desc = w, h, loop, title, desc
        self.hold = hold                      # seconds of the final state before the loop restarts
        self.boxes, self.groups, self.edges, self.texts = {}, [], [], []
        self.anims, self.kf, self.summary = [], [], []
        self._n = 0

    # ------------------------------------------------------------------ helpers
    def _name(self, stem):
        self._n += 1
        return f"{stem}{self._n}"

    def _p(self, t):
        return max(0.0, min(100.0, t / self.loop * 100))

    def center(self, k):
        b = self.boxes[k]
        return b["x"] + b["w"] / 2, b["y"] + b["h"] / 2

    def anchor(self, k, side):
        b = self.boxes[k]
        x, y, w, h = b["x"], b["y"], b["w"], b["h"]
        if isinstance(side, tuple):  # (side, fraction along it)
            side, f = side
        else:
            f = 0.5
        return {"top": (x + w * f, y), "bottom": (x + w * f, y + h),
                "left": (x, y + h * f), "right": (x + w, y + h * f)}[side]

    # ------------------------------------------------------------------ shapes
    def group(self, x, y, w, h, label):
        self.groups.append(dict(x=x, y=y, w=w, h=h, label=label))

    def box(self, k, x, y, w, h, title, sub="", kind="neutral", sub2="", top=False):
        """top=True puts the title at the top of the box, leaving room below for revealed content."""
        self.boxes[k] = dict(x=x, y=y, w=w, h=h, title=title, sub=sub, sub2=sub2, kind=kind, top=top)

    def still_draw(self, fragment):
        """Drawn only when motion is off: the end state of the example, so the still isn't empty."""
        self.texts.append(f'<g class="rm">{fragment}</g>')

    def show(self, fragment, t0, t1):
        """Shown from t0 to t1 with no fade, so it can be the state at the loop seam without flashing."""
        name = self._name("hd")
        a, b = self._p(t0), self._p(t1)
        on = f"{a + .001:.3f}%" if t0 > 0 else "0%"   # a different stop from the 'off' one, or CSS merges them
        off = f" {b + .001:.3f}%, 100% {{ opacity: 0 }}" if b < 99.9 else ""
        last = f"{b:.3f}%" if b < 99.9 else "100%"
        self.kf.append(f"@keyframes {name} {{ {'0%, ' + format(a, '.3f') + '% { opacity: 0 } ' if t0 > 0 else ''}"
                       f"{on}, {last} {{ opacity: 1 }}{off} }}")
        self.anims.append(f'<g class="anim packet" style="animation-name:{name}">{fragment}</g>')

    def raw(self, fragment):
        """Static SVG drawn with the boxes (an extra arrow or marker the layout can't express)."""
        self.texts.append(fragment)

    def text(self, x, y, s, cls="m s", anchor="start"):
        self.texts.append(f'<text class="{cls}" x="{x}" y="{y}" text-anchor="{anchor}">{_esc(s)}</text>')

    def route(self, a, b, sa=None, sb=None, via=()):
        """Points from box a to box b. Default: vertical if b is mostly below/above, else horizontal,
        with one elbow in the middle."""
        (ax, ay), (bx, by) = self.center(a), self.center(b)
        vertical = abs(by - ay) >= abs(bx - ax)
        side_a = sa[0] if isinstance(sa, tuple) else sa
        if side_a in ("top", "bottom"):
            vertical = True          # leaving through the top or bottom: arrive through the other one
        elif side_a in ("left", "right"):
            vertical = False
        if sa is None:
            sa = ("bottom" if by > ay else "top") if vertical else ("right" if bx > ax else "left")
        if sb is None:
            sb = ("top" if by > ay else "bottom") if vertical else ("left" if bx > ax else "right")
        p0, p1 = self.anchor(a, sa), self.anchor(b, sb)
        pts = [p0, *via]
        last = pts[-1]
        if last[0] != p1[0] and last[1] != p1[1]:
            if sb in ("top", "bottom"):
                ym = (last[1] + p1[1]) / 2
                pts += [(last[0], ym), (p1[0], ym)]
            else:
                xm = (last[0] + p1[0]) / 2
                pts += [(xm, last[1]), (xm, p1[1])]
        pts.append(p1)
        out = [pts[0]]
        for q in pts[1:]:
            if q != out[-1]:
                out.append(q)
        return out

    def edge(self, a, b, step=None, label="", dashed=False, sa=None, sb=None, via=(), both=False):
        pts = self.route(a, b, sa, sb, via)
        self.edges.append(dict(a=a, b=b, pts=pts, step=step, label=label, dashed=dashed, both=both))
        return pts

    # ------------------------------------------------------------------ timeline
    def _path(self, a, b):
        for e in self.edges:                 # an arrow drawn in this direction wins over one drawn the other way
            if (e["a"], e["b"]) == (a, b):
                return e["pts"]
        for e in self.edges:
            if (e["a"], e["b"]) == (b, a):
                return list(reversed(e["pts"]))
        return self.route(a, b)

    def packet(self, a, b, t, dur, label="", color="req", via_boxes=(), pts=None):
        """A packet travels a→b (or along several hops a→via…→b) starting at t, taking dur seconds.
        pts: an explicit path instead (for a packet that leaves the arrows, e.g. one dropped on the way)."""
        hops = [a, *via_boxes, b] if pts is None else []
        if pts is not None:
            pts, vis = list(pts), [True] * len(pts)
        else:
            pts, vis = [], []        # vis[i]: is the packet visible on the way to point i (hidden while inside a box)
        for x, y in zip(hops, hops[1:]):
            seg = self._path(x, y)
            if pts:
                pts.append(seg[0]); vis.append(False)   # jump through the box it is passing
            else:
                pts.append(seg[0]); vis.append(True)
            for q in seg[1:]:
                pts.append(q); vis.append(True)
        weights = [math.dist(p, q) * (1 if v else 0.35) for p, q, v in zip(pts, pts[1:], vis[1:])]
        total = sum(weights) or 1
        name = self._name("pk")
        x0, y0 = pts[0]
        first = dur * weights[0] / total if weights else dur   # a very short first leg: fade in within it
        frames = [f"0%, {self._p(t):.3f}% {{ transform: translate({x0:.1f}px,{y0:.1f}px); opacity: 0 }}",
                  (f"{self._p(t + .02):.3f}% {{ opacity: 1 }}" if first > .025 else
                   f"{self._p(t + first / 2):.4f}% {{ opacity: 1 }}")]
        acc = 0
        for wgt, (x, y), v, nxt in zip(weights, pts[1:], vis[1:], vis[2:] + [True]):
            acc += wgt
            pc = self._p(t + dur * acc / total)
            frames.append(f"{pc:.3f}% {{ transform: translate({x:.1f}px,{y:.1f}px); opacity: {int(v)} }}")
            if v != nxt:
                frames.append(f"{pc + .01:.3f}% {{ transform: translate({x:.1f}px,{y:.1f}px); opacity: {int(nxt)} }}")
        xe, ye = pts[-1]
        frames.append(f"{self._p(t + dur + .18):.3f}%, 100% {{ transform: translate({xe:.1f}px,{ye:.1f}px); opacity: 0 }}")
        self.kf.append(f"@keyframes {name} {{ " + " ".join(frames) + " }")
        light, dark = PACKET[color]
        body = f'<circle r="7" fill="var(--pk-{color})"/>'
        if label:   # a tag beside the dot, so it doesn't cover the step numbers on the line
            wpx = 10 + 7.6 * len(label)
            body += (f'<rect x="12" y="-10" width="{wpx:.1f}" height="20" rx="10" fill="var(--pk-{color})"/>'
                     f'<text x="{12 + wpx / 2:.1f}" y="4.5" text-anchor="middle" class="pk">{_esc(label)}</text>')
        self.anims.append(f'<g class="anim packet" style="animation-name:{name}">{body}</g>')

    def glow(self, k, t, dur, color=None):
        b = self.boxes[k]
        name = self._name("gl")
        a, z = self._p(t), self._p(t + dur)
        fade = min(.15, dur / 2 - .005)         # a short glow peaks once instead of naming one stop twice
        self.kf.append(f"@keyframes {name} {{ 0%, {a:.3f}% {{ opacity: 0 }} {self._p(t + fade):.3f}%, {self._p(t + dur - fade):.3f}% "
                       f"{{ opacity: 1 }} {z:.3f}%, 100% {{ opacity: 0 }} }}")
        stroke = f"var(--st-{color or b['kind']})"
        self.anims.append(f'<rect class="anim glow" style="animation-name:{name};stroke:{stroke}" x="{b["x"] - 3}" y="{b["y"] - 3}" '
                          f'width="{b["w"] + 6}" height="{b["h"] + 6}" rx="14"/>')

    def badge(self, k, t, dur, text, color="warn", dx=0, dy=-12):
        """A small label that pops up beside a box for a while."""
        b = self.boxes[k]
        name = self._name("bd")
        self.kf.append(f"@keyframes {name} {{ 0%, {self._p(t):.3f}% {{ opacity: 0 }} {self._p(t + .2):.3f}%, {self._p(t + dur - .2):.3f}% "
                       f"{{ opacity: 1 }} {self._p(t + dur):.3f}%, 100% {{ opacity: 0 }} }}")
        x, y = b["x"] + b["w"] + dx, b["y"] + dy
        wpx = 10 + 7.2 * len(text)
        self.anims.append(f'<g class="anim" style="animation-name:{name};opacity:0"><rect x="{x - wpx:.1f}" y="{y - 11}" width="{wpx:.1f}" '
                          f'height="22" rx="11" fill="var(--pk-{color})"/><text x="{x - wpx / 2:.1f}" y="{y + 4.5}" '
                          f'text-anchor="middle" class="pk">{_esc(text)}</text></g>')

    def reveal(self, svg_fragment, t, dur=None):
        """Show any SVG fragment from t (until dur, or the end of the loop)."""
        name = self._name("rv")
        end = (f"{self._p(t + dur - .15):.3f}% {{ opacity: 1 }} {self._p(t + dur):.3f}%, 100% {{ opacity: 0 }}" if dur
               else "100% { opacity: 1 }")
        self.kf.append(f"@keyframes {name} {{ 0%, {self._p(t):.3f}% {{ opacity: 0 }} {self._p(t + .15):.3f}% {{ opacity: 1 }} "
                       f"{'' if dur else '97% { opacity: 1 } '}{end} }}")
        cls = "anim packet" if dur else "anim"     # timed reveals are hidden when motion is off
        self.anims.append(f'<g class="{cls}" style="animation-name:{name}">{svg_fragment}</g>')

    def words(self, x, y, items, cls="s", still_upto=None):
        """A line of text whose words appear one by one: items = [(word, t), ...]. Laid out by the
        browser as one line, so spacing is right; with motion off the whole line shows."""
        spans = []
        for word, t in items:
            name = self._name("wd")
            self.kf.append(f"@keyframes {name} {{ 0%, {self._p(t):.3f}% {{ fill-opacity: 0 }} {self._p(t + .12):.3f}%, 97% "
                           f"{{ fill-opacity: 1 }} 100% {{ fill-opacity: 0 }} }}")
            hide = " packet" if still_upto is not None and len(spans) >= still_upto else ""   # not in the still
            spans.append(f'<tspan class="anim{hide}" style="animation-name:{name}">{_esc(word)} </tspan>')
        self.anims.append(f'<text class="{cls}" x="{x}" y="{y}">{"".join(spans)}</text>')

    def ticker(self, x, y, items, cls="t", anchor="start"):
        """A readout that switches instantly between values: items = [(t0, t1, text), ...]. No fades, so
        back-to-back values never flicker. Hidden when motion is off (say it in the summary instead)."""
        for t0, t1, txt in items:
            name = self._name("tk")
            a, b = self._p(t0), self._p(t1)
            self.kf.append(f"@keyframes {name} {{ 0%, {a:.3f}% {{ opacity: 0 }} {a + .001:.3f}%, {b:.3f}% {{ opacity: 1 }} "
                           f"{b + .001:.3f}%, 100% {{ opacity: 0 }} }}" if b < 99.9 else
                           f"@keyframes {name} {{ 0%, {a:.3f}% {{ opacity: 0 }} {a + .001:.3f}%, 100% {{ opacity: 1 }} }}")
            self.anims.append(f'<text class="anim packet {cls}" style="animation-name:{name};opacity:0" x="{x}" y="{y}" '
                              f'text-anchor="{anchor}">{_esc(txt)}</text>')

    def caption(self, t0, t1, s, y=None):
        """The line at the bottom that says what's happening now."""
        name = self._name("cp")
        self.kf.append(f"@keyframes {name} {{ 0%, {self._p(t0):.3f}% {{ opacity: 0 }} {self._p(t0 + .12):.3f}%, {self._p(t1 - .12):.3f}% "
                       f"{{ opacity: 1 }} {self._p(t1):.3f}%, 100% {{ opacity: 0 }} }}")
        yy = y if y is not None else self.h - 22
        self.anims.append(f'<text class="anim cap caption" style="animation-name:{name};opacity:0" x="{self.w / 2}" y="{yy}" '
                          f'text-anchor="middle">{_esc(s)}</text>')

    def still(self, line):
        """A line of the written summary shown instead of the captions when motion is off."""
        self.summary.append(line)

    # ------------------------------------------------------------------ output
    def render(self):
        css_vars_l = "".join(f"--fl-{k}:{v[0]};--st-{k}:{v[1]};" for k, v in PALETTE.items()) + \
                     "".join(f"--pk-{k}:{v[0]};" for k, v in PACKET.items())
        css_vars_d = "".join(f"--fl-{k}:{v[2]};--st-{k}:{v[3]};" for k, v in PALETTE.items()) + \
                     "".join(f"--pk-{k}:{v[1]};" for k, v in PACKET.items())
        style = f"""
  :root {{ --pktext:#ffffff; --bg:#ffffff; --panel:#f6f8fa; --ink:#1f2328; --muted:#59636e; --line:#8c959f; --gline:#d1d9e0; {css_vars_l} }}
  @media (prefers-color-scheme: dark) {{ :root {{ --pktext:#0d1117; --bg:#0d1117; --panel:#161b22; --ink:#e6edf3; --muted:#9198a1; --line:#6e7681; --gline:#30363d; {css_vars_d} }} }}
  text {{ font-family: -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; fill: var(--ink); font-size: 15px; }}
  .t {{ font-weight: 650; font-size: 16px; }} .s {{ font-size: 14.5px; }} .m {{ fill: var(--muted); }} .h {{ font-size: 18px; font-weight: 700; }}
  .g {{ font-size: 13px; fill: var(--muted); font-weight: 600; }}
  .pk {{ font-size: 13px; font-weight: 700; fill: var(--pktext); }}
  .cap {{ font-size: 15px; font-weight: 600; }}
  .edge {{ fill: none; stroke: var(--line); stroke-width: 1.6; }} .edge.d {{ stroke-dasharray: 5 5; }}
  .num {{ fill: var(--bg); stroke: var(--line); stroke-width: 1.2; }} .numt {{ font-size: 11.5px; font-weight: 700; fill: var(--muted); }}
  .glow {{ fill: none; stroke-width: 3.5; opacity: 0; }}
  .anim {{ animation-duration: {self.loop}s; animation-iteration-count: infinite; animation-timing-function: linear; }}
  .rm {{ display: none; }}
  @media (prefers-reduced-motion: reduce) {{ .anim {{ animation: none !important; }} .packet, .glow, .caption {{ display: none; }} .rm {{ display: inline; }} }}
"""
        out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" width="{self.w}" height="{self.h}" '
               f'role="img" aria-labelledby="t d">', f'<title id="t">{_esc(self.title)}</title>', f'<desc id="d">{_esc(self.desc)}</desc>',
               "<style>" + style + "  " + "\n  ".join(self.kf) + "\n</style>",
               f'<rect width="{self.w}" height="{self.h}" fill="var(--bg)"/>']
        for g in self.groups:
            out.append(f'<rect x="{g["x"]}" y="{g["y"]}" width="{g["w"]}" height="{g["h"]}" rx="16" fill="var(--panel)" stroke="var(--gline)"/>'
                       f'<text class="g" x="{g["x"] + 12}" y="{g["y"] + 19}">{_esc(g["label"])}</text>')
        for e in self.edges:
            d = "M" + " L".join(f"{x:.1f} {y:.1f}" for x, y in e["pts"])
            out.append(f'<path class="edge{" d" if e["dashed"] else ""}" d="{d}" marker-end="url(#arr)"'
                       + (' marker-start="url(#arr)"' if e["both"] else "") + "/>")
        for b in self.boxes.values():
            k = b["kind"]
            if k == "hidden":
                continue
            out.append(f'<rect x="{b["x"]}" y="{b["y"]}" width="{b["w"]}" height="{b["h"]}" rx="11" fill="var(--fl-{k})" stroke="var(--st-{k})"'
                       + (' stroke-dasharray="4 3"' if k == "idle" else "") + "/>")
            cx = b["x"] + b["w"] / 2
            lines = [("t", b["title"])] + [("s m", s) for s in (b["sub"], b["sub2"]) if s]
            y0 = b["y"] + 21 if b.get("top") else b["y"] + b["h"] / 2 - (len(lines) - 1) * 9 + 5
            for i, (cls, s) in enumerate(lines):
                out.append(f'<text class="{cls}" x="{cx}" y="{y0 + i * 18:.1f}" text-anchor="middle"'
                           + (' style="fill:var(--muted)"' if k == "idle" else "") + f">{_esc(s)}</text>")
        out += self.texts
        out += self.anims
        for e in self.edges:  # step badges and labels last, so packets pass under them
            pts = e["pts"]
            seg = max(range(len(pts) - 1), key=lambda i: math.dist(pts[i], pts[i + 1]))
            (x1, y1), (x2, y2) = pts[seg], pts[seg + 1]
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            if e["step"] is not None:
                out.append(f'<circle class="num" cx="{mx:.1f}" cy="{my:.1f}" r="9"/><text class="numt" x="{mx:.1f}" y="{my + 4:.1f}" '
                           f'text-anchor="middle">{e["step"]}</text>')
            if e["label"]:
                horiz = abs(y1 - y2) < 1
                lx, ly = (mx, my - 14) if horiz else (mx + 14, my + 4)
                out.append(f'<text class="s m" x="{lx:.1f}" y="{ly:.1f}" text-anchor="{"middle" if horiz else "start"}">{_esc(e["label"])}</text>')
        for i, line in enumerate(self.summary):
            out.append(f'<text class="rm s" x="{self.w / 2}" y="{self.h - 14 - (len(self.summary) - 1 - i) * 18}" text-anchor="middle">{_esc(line)}</text>')
        out.insert(4, '<defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
                      '<path d="M0 0 L10 5 L0 10 z" fill="var(--line)"/></marker>'
                      '<marker id="arr2" viewBox="0 0 10 10" refX="1" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
                      '<path d="M0 0 L10 5 L0 10 z" fill="var(--line)"/></marker></defs>')
        out.append("</svg>")
        return "\n".join(out) + "\n"

    def save(self, path):
        open(path, "w").write(self.render())
        return path
