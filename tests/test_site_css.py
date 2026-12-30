"""Site rules that are easy to undo by accident and that no build step checks."""
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_diagram_labels_do_not_inherit_article_line_height():
    # Mermaid sizes its label boxes outside .article; a taller line height there clips every label.
    css = (ROOT / "_static/custom.css").read_text(encoding="utf-8")
    assert ".article p, .article li { line-height" in css
    assert ".article foreignObject p" in css


def test_notebook_cell_ids_are_unique_across_the_site():
    ids = Counter()
    for nb in [*ROOT.glob("labs/*.ipynb"), *ROOT.glob("calculators/*.ipynb")]:
        cells = json.loads(nb.read_text(encoding="utf-8"))["cells"]
        ids.update(c["id"] for c in cells if "id" in c)
    assert [i for i, n in ids.items() if n > 1] == []


def test_page_heading_matches_its_title():
    # A different heading adds a level to the page's contents list, which phones then hide.
    for md in [p for d in ("prereqs", "0*") for p in ROOT.glob(f"{d}/*.md")]:
        text = md.read_text(encoding="utf-8")
        if text.startswith("---"):
            title = re.search(r'^title: "?(.+?)"?$', text, re.M).group(1)
            assert f"\n# {title}\n" in text, md
