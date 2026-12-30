import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from s2a import diagrams
from s2a.flowsvg import Diagram

ROOT = Path(__file__).resolve().parents[1]
SVG = "{http://www.w3.org/2000/svg}"


def tiny():
    d = Diagram(300, 200, loop=4, title="t", desc="d")
    d.box("a", 20, 20, 100, 40, "A")
    d.box("b", 20, 120, 100, 40, "B", kind="compute")
    d.box("c", 180, 120, 100, 40, "C", kind="net")
    d.edge("a", "b", step=1)
    d.edge("b", "c", step=2)
    d.packet("a", "c", t=0.5, dur=1.0, label="msg", via_boxes=("b",))
    d.glow("c", 1.6, 0.8)
    d.caption(0.4, 2.0, "hello")
    d.still("a summary")
    return d


def keyframes(svg):
    return dict(re.findall(r"@keyframes (\w+) \{(.*?)\}\s*\}", svg))


def test_svg_is_valid_xml_with_title_desc_and_motion_rules():
    svg = tiny().render()
    root = ET.fromstring(svg)
    assert root.find(f"{SVG}title").text == "t" and root.find(f"{SVG}desc").text == "d"
    assert "prefers-reduced-motion" in svg and "prefers-color-scheme: dark" in svg
    assert "a summary" in svg


def test_routes_start_and_end_on_box_borders():
    d = tiny()
    for e in d.edges:
        (x0, y0), (x1, y1) = e["pts"][0], e["pts"][-1]
        a, b = d.boxes[e["a"]], d.boxes[e["b"]]
        assert x0 in (a["x"], a["x"] + a["w"]) or y0 in (a["y"], a["y"] + a["h"])
        assert x1 in (b["x"], b["x"] + b["w"]) or y1 in (b["y"], b["y"] + b["h"])
        for (px, py), (qx, qy) in zip(e["pts"], e["pts"][1:]):
            assert px == qx or py == qy            # only straight, right-angled segments


def test_keyframe_times_increase_and_stay_in_range():
    for make in [tiny, *diagrams.TARGETS.values()]:
        for name, body in keyframes(make().render()).items():
            pcts = [float(p) for p in re.findall(r"([\d.]+)%", body)]
            assert all(0 <= p <= 100 for p in pcts), name
            assert pcts == sorted(pcts), name


def test_packet_hides_while_passing_through_a_box():
    svg = tiny().render()
    body = next(b for n, b in keyframes(svg).items() if n.startswith("pk"))
    assert body.count("opacity: 0") >= 3           # before start, through box b, after arrival


def test_captions_do_not_overlap_in_time():
    for make in diagrams.TARGETS.values():
        d = make()
        spans = sorted((float(a), float(b)) for a, b in
                       re.findall(r"@keyframes cp\d+ \{ 0%, ([\d.]+)% .*?\} ([\d.]+)%, 100%", d.render()))
        for (a0, a1), (b0, b1) in zip(spans, spans[1:]):
            assert b0 >= a1 - 0.5, (make.__name__, a0, a1, b0, b1)


def test_committed_svgs_match_their_specs():
    for rel, make in diagrams.TARGETS.items():
        assert (ROOT / rel).read_text() == make().render(), f"{rel} is out of date: run python -m s2a.diagrams"


def test_unknown_box_in_a_packet_fails_loudly():
    d = tiny()
    with pytest.raises(KeyError):
        d.packet("a", "nope", t=0, dur=1)


def test_still_summary_lines_fit_the_width():
    for make in diagrams.TARGETS.values():
        d = make()
        for line in d.summary:
            assert len(line) * 7.0 <= d.w - 16, line   # ~7 px a character at 14.5 px


def test_no_keyframe_names_the_same_stop_twice():
    """Two rules at one percentage merge in CSS (the later wins), which silently turns a switch into a fade."""
    import re
    for make in diagrams.TARGETS.values():
        for name, body in re.findall(r"@keyframes (\w+) \{(.*?)\} \}", make().render()):
            stops = [p for sel in re.findall(r"([\d.%, ]+)\{", body) for p in re.findall(r"[\d.]+%", sel)]
            assert len(stops) == len(set(stops)), (name, body[:160])
