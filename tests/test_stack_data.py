"""The home page's stack explorer data must match myst.yml and the pages."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("stack_data", ROOT / "tools" / "stack_data.py")
stack_data = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stack_data)


def test_slugs_match_myst_naming():
    files = ["pathways/fundamentals.md", "06-inference/fundamentals.md", "06-inference/kv-cache.md",
             "calculators/kv-cache.ipynb", "CHANGELOG.md"]
    assert stack_data.page_slugs(files) == {
        "pathways/fundamentals.md": "fundamentals",
        "06-inference/fundamentals.md": "fundamentals-1",
        "06-inference/kv-cache.md": "kv-cache",
        "calculators/kv-cache.ipynb": "kv-cache-1",
        "CHANGELOG.md": "changelog",
    }


def test_every_layer_has_a_hub_and_topics_exist():
    data = stack_data.build()
    assert [l["id"] for l in data["layers"]] == ["08", "07", "06", "05", "04", "03", "02", "01", "00"]
    for layer in data["layers"] + data["side"]:
        assert layer["url"]
        for t in layer["topics"]:
            assert t["title"] and t["url"]


def test_every_widget_has_a_name():
    files = {w.stem for w in (ROOT / "widgets").glob("*.html")}
    assert files == set(stack_data.WIDGET_NAMES)


def test_planned_topics_are_plain_text():
    data = stack_data.build()
    for layer in data["layers"] + data["side"]:
        for t in layer["coming"]:
            assert "](" not in t["title"] + t["covers"], t


def test_pathway_steps_have_pages_unless_really_planned():
    """A step marked planned links to a layer overview; once its page exists, link the page."""
    planned = {(p["id"], s["title"]) for p in stack_data.build()["pathways"] for s in p["steps"] if s["state"] == "planned"}
    assert ("builder", "Agent security") not in planned
    assert {k for k in planned if k[0] == "builder"} == set()


def test_index_md_is_up_to_date():
    assert stack_data.update_index(check=True), "run: python tools/stack_data.py"
