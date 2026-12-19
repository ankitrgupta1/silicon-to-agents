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
}

# Layers from the top of the stack down. `hub` is the layer's landing page.
LAYERS = [
    ("08", "Agents", "08-agents/agents.md", "Tool use, MCP, planning, memory, multi-agent", "#c026d3"),
    ("07", "Applications", "07-applications/applications.md", "Prompting, RAG, context engineering, LLMOps", "#9333ea"),
    ("06", "Inference", "06-inference/inference.md", "Serving models fast and cheaply", "#7c3aed"),
    ("05", "Training", "05-training/training.md", "Data, pretraining, post-training", "#6d28d9"),
    ("04", "Architectures", "04-architectures/architectures.md", "Transformers, MoE, efficient attention", "#4f46e5"),
    ("03", "Foundations", "03-foundations/foundations.md", "Tokens, embeddings, attention", "#2563eb"),
    ("02", "Distributed", "02-distributed/distributed.md", "Splitting models across GPUs", "#0d9488"),
    ("01", "Systems", "01-systems/systems.md", "Kernels, compilers, CUDA", "#0891b2"),
    ("00", "Hardware", "00-hardware/hardware.md", "GPUs, memory, networks, power", "#0284c7"),
]
SIDE = [
    ("pre", "Prerequisites", "prereqs/prereqs.md", "Math and PyTorch you need first", "#64748b"),
    ("x", "Cross-cutting", "cross-cutting/cross-cutting.md", "Evals, safety and security, cost", "#475569"),
]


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


def layer_data(key, name, hub, blurb, color, toc, slugs) -> dict:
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
    return {"id": key, "name": name, "blurb": blurb, "color": color, "url": slugs[hub], "topics": topics}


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
    return {
        "layers": [layer_data(*l, toc, slugs) for l in LAYERS],
        "side": [layer_data(*l, toc, slugs) for l in SIDE],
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
