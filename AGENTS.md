# AGENTS.md

Instructions for AI coding agents working in this repository.

## What this repo is

A living knowledge base about the AI stack, from hardware to agents. Markdown topic pages are the source of truth; reusable code lives in `src/s2a/`; notebooks import from that package instead of copying code.

## Conventions

- New topic pages start from `_templates/topic.md` and keep its front-matter fields. `id` values look like `layer.topic-name` and must be unique.
- When you change a topic's content, update `last_reviewed` and add a dated line under **What changed**.
- Add new pages to the `toc` in `myst.yml` so they appear on the website.
- Link between pages with relative links to `.md` files so links work on both GitHub and the site.
- Cite sources with links. Prefer papers, official docs and specs over aggregators. Don't state version numbers or hardware specs without a source and date.
- Keep prose plain and direct. Explain intuition before math.
- Record notable changes in `CHANGELOG.md` under `Unreleased`.

## Interactivity

Learning here should be hands-on wherever that builds intuition. Every topic page gets, in order of priority:

1. **Check yourself with hidden answers.** Two or three questions, each followed by a `<details><summary>Answer</summary> … </details>` block, with blank lines around the inner text so Markdown renders. Answers explain the reasoning, not just the result. This works both on GitHub and on the site.
2. **A lab or calculator notebook** when the topic has code: `labs/` for hands-on exploration, `calculators/` for sizing tools. Notebooks run on CPU, start with an *Open in Colab* badge, and import from `s2a` with a fallback `%pip install` from GitHub.
3. **An interactive widget** only for core ideas where moving a slider or stepping through something teaches more than text (aim for the 10–15 most important concepts, not every page).

## Pictures first

Readers should be able to learn a page from its pictures, not only its words. Every topic page gets:

- **At least one diagram** (Mermaid, render-checked in light and dark) for each main idea: a flow, a structure, or a before and after.
- **An animated picture at the top for core ideas**, right under the TL;DR: an SVG with its CSS animation inside (`<style>` and `@keyframes`), saved next to the page in `images/` and embedded with `![alt text](images/name.svg)`, so it plays on GitHub and on the site. Rules:
  - It tells one story in order (what happens first, next, last) and teaches it without the text around it. Motion must mean something; no decoration.
  - The element styles are the final state, so with `prefers-reduced-motion: reduce` (turn the animations off) it still reads as a complete still picture.
  - Light and dark colours via `prefers-color-scheme` inside the SVG; text at least 12 px at full size, and still readable at about 390 px wide.
  - Its numbers and labels match the tested code in `src/s2a/`. Check frames by pausing the animations at chosen times in a headless browser.
  - A caption in italics under it says what to watch, and the alt text describes the whole story.
- **Widgets animate the step that matters** (a search ring, a binder being pulled, a meter growing), honouring `prefers-reduced-motion`.

Widget rules:

- One self-contained HTML file per widget in `widgets/`: inline CSS and JS, no external libraries or network requests, light and dark mode via `prefers-color-scheme`, mobile-first layout.
- Any math must match the tested Python in `src/s2a/`. Before committing, load the widget in a headless browser, check there are no JS errors, and compare its outputs with the Python functions.
- The deploy workflow copies `widgets/` into the site. Link to widgets with absolute URLs (`https://ankitrgupta1.github.io/silicon-to-agents/widgets/<name>.html`) so links work on GitHub and the site.
- Pages must still read well as plain text; interactivity adds to the explanation, never replaces it.
- GPU-heavy work (training, kernels, serving) stays in Colab notebooks or recorded results, since it can't run in a browser.

Diagrams where something moves between parts (requests, tokens, messages, caches) are drawn with `s2a.flowsvg`: add a spec to `s2a.diagrams`, run `python -m s2a.diagrams`, and embed the SVG with full alt text. Keep Mermaid for diagrams where nothing moves (hierarchies, timelines, decision trees, comparisons).

## Design and UX review

For any change to how the site or a widget looks or behaves, "it works" is not the bar. Before showing it to anyone or opening a pull request:

1. **Restate the goal** in one line, in the requester's terms (for example "make the flow through the material interactive"), and judge the result against that, not against "no errors".
2. **Look at it** in a real browser: desktop, phone width (about 390 px) and dark mode. Use the requester's local preview too when one is running.
3. **Write a short, honest critique** before presenting. Check at least:
   - Does it change what the reader can *do* (find where to start, see what's next, see how topics connect), or is it a restyled list of links?
   - Text that is cut off, wraps badly or overflows.
   - Numbers or labels that contradict each other.
   - Empty states and planned sections: do they still give the reader something useful?
   - Wasted space, crowded areas and unclear icons or dots without a legend.
   - Motion that doesn't mean anything; respect `prefers-reduced-motion`.
   - Keyboard use, focus states and contrast.
4. **Fix what the critique finds**, or list what's still weak when presenting. Never present a first draft as finished.
5. For bigger changes (a new page layout or interaction), have a reviewer that didn't build it, such as a fresh agent, critique the screenshots against the goal.
6. After fixing what a reviewer found, send the fixes back to the same reviewer to check them, with fresh screenshots and the list of what changed, and ask for each point: fixed, partly fixed, not fixed, or made worse, plus any new problems. Repeat until nothing important is left. A pull request says whether its review fixes were re-checked.

## Branches and pull requests

- Never commit directly to `main`. `main` is what the website publishes.
- Start every update on a new branch from the latest `main`, named by type: `content/<topic>` (new or updated pages), `code/<thing>`, `fix/<thing>`, `chore/<thing>` (tooling, CI, config).
- Keep one topic or change per branch, and open a pull request into `main`. CI tests and the site build check must pass before merging.
- Merging to `main` deploys the site automatically.

## Code

- Python 3.10+, tested with `pytest`. Run `pip install -e ".[dev]" && pytest` before committing.
- Notebooks must run on CPU unless tagged otherwise, and must start with an *Open in Colab* badge.
- `tests/test_notebooks.py` runs every notebook's code cells in CI. Notebooks that train must read their step count from the `S2A_STEPS` environment variable (with a sensible default) so the CI run stays short.
- PyTorch code lives in its own modules (for example `s2a.gpt`), so the rest of `s2a` imports without it. Tests for those modules start with `pytest.importorskip("torch")`. CI installs CPU PyTorch; if your environment has no PyTorch, rely on the CI results and say so in the pull request.
- Where a PyTorch module mirrors a NumPy one, keep a test that both give the same outputs from the same weights.

## Don't

- Don't auto-merge AI-drafted digests or content; open a pull request for human review.
- Don't copy large passages from books, papers or articles; summarize and link.
