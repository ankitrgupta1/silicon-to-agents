"""Generate the data for the home page's interactive stack explorer.

The explorer (widgets/stack-explorer.mjs) is embedded in index.md with a JSON
block. This script rebuilds that block from myst.yml's table of contents and
each page's front matter, so the explorer never drifts from the real pages.

    python tools/stack_data.py          # rewrite the block in index.md
    python tools/stack_data.py --check  # exit 1 if index.md is out of date

tests/test_stack_data.py runs the check in CI.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
BEGIN = ":::{anywidget} widgets/stack-explorer.mjs"
END = ":::"

WIDGET_BASE = "https://ankitrgupta1.github.io/silicon-to-agents/widgets/"
WIDGET_NAMES = {
    "attention": "Attention",
    "roofline": "Roofline",
    "kv-cache": "KV-cache calculator",
    "continuous-batching": "Continuous batching",
    "paged-attention": "PagedAttention",
    "quantization": "Quantization explorer",
    "speculative-decoding": "Speculative decoding",
    "moe-routing": "MoE routing",
    "cost-per-token": "Cost per token",
    "autoscaling": "Autoscaling",
    "self-hosted-stack": "Self-hosted stack",
    "efficient-attention": "Efficient attention",
    "tool-call-flow": "Tool call flow",
    "context-budget": "Context budget",
    "judge-check": "LLM judge check",
    "model-routing": "Model routing",
    "agent-loop": "Agent loop, lap by lap",
    "mcp-flow": "MCP message by message",
    "memory-notebook": "Memory notebook",
    "skill-shelf": "Skill shelf",
    "agent-eval-runs": "Grade the path",
    "injection-defences": "Stop a prompt injection",
}

# Layers from the top of the stack down. `hub` is the layer's landing page.
LAYERS = [
    ("08", "Agents", "08-agents/agents.md", "Models that act: tools, planning, memory, other agents", "#c026d3",
     "An agent is an app that loops: prompt the model, call a tool, read the result, repeat."),
    ("07", "Applications", "07-applications/applications.md", "Prompting, retrieval and context: getting useful work from a model", "#9333ea",
     "Every prompt is a request to a served model, so its speed and cost come from inference."),
    ("06", "Inference", "06-inference/inference.md", "Running a trained model fast and cheaply, for many users at once", "#7c3aed",
     "Serving runs the weights that training produced, forward only, with many users sharing the GPU."),
    ("05", "Training", "05-training/training.md", "Fitting the weights: data, pretraining, post-training", "#6d28d9",
     "Training fits an architecture's weights to data, one gradient step at a time."),
    ("04", "Architectures", "04-architectures/architectures.md", "How the pieces are arranged: transformer blocks, experts, efficient attention", "#4f46e5",
     "Architectures arrange the foundations, attention and embeddings, into repeated blocks."),
    ("03", "Foundations", "03-foundations/foundations.md", "The core ideas: tokens, embeddings, attention, next-token prediction", "#2563eb",
     "Under the ideas it's all matrix multiplies, and big models need more GPUs than one."),
    ("02", "Distributed", "02-distributed/distributed.md", "Splitting a model and its work across many GPUs", "#0d9488",
     "Each GPU's share of the work still runs as kernels on that GPU."),
    ("01", "Systems", "01-systems/systems.md", "Kernels and compilers: turning math into fast GPU code", "#0891b2",
     "Kernels are written to fit the GPU's cores and memory hierarchy."),
    ("00", "Hardware", "00-hardware/hardware.md", "Where the math physically happens: chips, memory, networks, power", "#0284c7",
     "The bottom of the stack: electrons, wires and watts."),
]
SIDE = [
    ("pre", "Prerequisites", "prereqs/prereqs.md", "The math and PyTorch you need before the stack", "#b45309", ""),
    ("x", "Cross-cutting", "cross-cutting/cross-cutting.md", "Concerns that span every layer: evals, safety, cost", "#475569", ""),
]
PATHWAYS = [
    ("fundamentals", "pathways/fundamentals.md"),
    ("builder", "pathways/builder.md"),
    ("practitioner", "pathways/practitioner.md"),
]
FOLDER_TO_LAYER = {"prereqs": "pre", "cross-cutting": "x", **{f"{n}-{name.lower()}": n for n, name, *_ in [
    ("00", "hardware"), ("01", "systems"), ("02", "distributed"), ("03", "foundations"), ("04", "architectures"),
    ("05", "training"), ("06", "inference"), ("07", "applications"), ("08", "agents")]}}


def toc_files(toc: list) -> list[str]:
    """All files in the table of contents, in order."""
    out: list[str] = []
    for item in toc:
        if "file" in item:
            out.append(item["file"])
        out.extend(toc_files(item.get("children", [])))
    return out


def page_slugs(files: list[str]) -> dict[str, str]:
    """Map each file to the URL slug MyST gives it.

    MyST uses the file name, and adds -1, -2, ... to repeats in toc order
    (for example 06-inference/fundamentals.md becomes fundamentals-1).
    """
    seen: Counter[str] = Counter()
    slugs: dict[str, str] = {}
    for f in files:
        base = re.sub(r"[^a-z0-9]+", "-", Path(f).stem.lower()).strip("-")
        slugs[f] = base if seen[base] == 0 else f"{base}-{seen[base]}"
        seen[base] += 1
    return slugs


def front_matter(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    if not text.startswith("---"):
        return {}
    _, fm, _ = text.split("---", 2)
    return yaml.safe_load(fm) or {}


def first_heading(path: Path) -> str:
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return path.stem


def widgets_in(path: Path) -> list[dict]:
    names = dict.fromkeys(re.findall(r"widgets/([a-z0-9-]+)\.html", path.read_text(encoding="utf-8")))
    return [{"name": WIDGET_NAMES.get(n, n), "url": f"{WIDGET_BASE}{n}.html"} for n in names]


def layer_data(key, name, hub, blurb, color, rests_on, toc, slugs) -> dict:
    children = next_children(toc, hub)
    topics = []
    for f in children:
        p = ROOT / f
        fm = front_matter(p) if p.suffix == ".md" else {}
        topics.append({
            "title": fm.get("title") or first_heading(p),
            "url": slugs[f],
            "status": fm.get("status", ""),
            "level": fm.get("level", ""),
            "reviewed": str(fm.get("last_reviewed", "")),
            "widgets": widgets_in(p),
        })
    return {"id": key, "name": name, "blurb": blurb, "color": color, "restsOn": rests_on,
            "url": slugs[hub], "topics": topics, "coming": planned_topics(ROOT / hub)}


def table_rows(text: str) -> list[list[str]]:
    rows = []
    for line in text.splitlines():
        if line.startswith("|") and not re.match(r"^\|[\s|:-]+\|$", line):
            rows.append([c.strip() for c in line.strip().strip("|").split("|")])
    return rows[1:]  # drop the header row


def planned_topics(hub: Path) -> list[dict]:
    """Rows of a layer page's Topics table that are planned and have no page yet."""
    out = []
    for row in table_rows(hub.read_text(encoding="utf-8")):
        if len(row) >= 3 and "planned" in row[-1].lower() and "](" not in row[0]:
            covers = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", row[1])   # plain text: the explorer shows it as is
            out.append({"title": row[0], "covers": covers})
    return out


def pathway(key: str, path: str, slugs: dict[str, str], hubs: set[str]) -> dict:
    """Parse a pathway page: its intro, goal and ordered steps."""
    text = (ROOT / path).read_text(encoding="utf-8")
    title = first_heading(ROOT / path)
    paras = [p.strip() for p in text.split("\n\n") if p.strip() and not p.startswith(("#", "|", "**"))]
    goal = re.search(r"\*\*You'll be able to:\*\*\s*(.+)", text)
    steps = []
    for row in table_rows(text):
        if len(row) < 3 or not row[0].isdigit():
            continue
        links = re.findall(r"\]\(\.\./([^)#]+\.(?:md|ipynb))\)", row[2])
        pages = [l for l in links if l.endswith(".md")]
        target = pages[0] if pages else None
        layer = FOLDER_TO_LAYER.get(target.split("/")[0]) if target else None
        if target in slugs and target not in hubs:
            state = "ready"
        elif target in hubs:
            state = "planned"
        else:
            state = "planned"
        steps.append({"n": int(row[0]), "title": row[1], "layer": layer,
                      "url": slugs.get(target, ""), "state": state})
    return {"id": key, "name": title.replace(" path", ""), "intro": paras[0] if paras else "",
            "goal": goal.group(1).strip() if goal else "", "url": slugs[path], "steps": steps}


def next_children(toc: list, hub: str) -> list[str]:
    for item in toc:
        if item.get("file") == hub:
            return [c["file"] for c in item.get("children", []) if "file" in c]
        found = next_children(item.get("children", []), hub)
        if found:
            return found
    return []


def build() -> dict:
    cfg = yaml.safe_load((ROOT / "myst.yml").read_text(encoding="utf-8"))
    toc = cfg["project"]["toc"]
    slugs = page_slugs(toc_files(toc))
    hubs = {l[2] for l in LAYERS + SIDE}
    return {
        "layers": [layer_data(*l, toc, slugs) for l in LAYERS],
        "side": [layer_data(*l, toc, slugs) for l in SIDE],
        "pathways": [pathway(k, f, slugs, hubs) for k, f in PATHWAYS],
    }


def render_block(data: dict) -> str:
    return f"{BEGIN}\n{json.dumps(data, indent=1, ensure_ascii=False)}\n{END}"


def update_index(check: bool = False) -> bool:
    """Rewrite the explorer block in index.md. Returns True if it was current."""
    index = ROOT / "index.md"
    text = index.read_text(encoding="utf-8")
    start = text.index(BEGIN)
    end = text.index("\n" + END, start) + len(END) + 1
    new = text[:start] + render_block(build()) + text[end:]
    if new == text:
        return True
    if not check:
        index.write_text(new, encoding="utf-8")
    return False


if __name__ == "__main__":
    check = "--check" in sys.argv
    current = update_index(check=check)
    if check and not current:
        print("index.md's stack explorer data is out of date: run python tools/stack_data.py")
        sys.exit(1)
    print("up to date" if current else "index.md updated")
