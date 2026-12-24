---
id: agents.agent-skills
title: Agent Skills
layer: 08-agents
pathways: [builder, practitioner]
level: intermediate
prereqs: [applications.context-engineering]
status: evolving
last_reviewed: 2026-12-24
review_every_days: 90
spec_versions: {agent-skills: "agentskills.io/specification (2026-12)"}
---

# Agent Skills

## TL;DR

A skill is a **folder of know-how** an agent loads only when a task needs it: a `SKILL.md` file with a **name**, a one-line **description** of what it does and when to use it, and **instructions**, optionally with scripts, reference files and templates. At startup the agent sees only every skill's name and description (about 100 tokens each); when a task matches, it reads that skill's instructions; it opens extra files only when the instructions point to them. That's **progressive disclosure**: fifty skills without stuffing the context. Tools give an agent new things it can *do*; skills teach it *how* to do a job well. A skill is code plus a prompt, so treat one from a stranger like any dependency: read it before installing.

![Animated: a shelf of six skills showing only their names, with the catalog of names and descriptions already in the context. A task arrives (write a SOAP visit note), all spines light up together because the model reads every description at once, and clinical-note-soap is picked. Its instructions fly into the context, then the one reference file they name. A meter ends at about 620 tokens, against about 1,300 if every skill were pasted into the prompt](images/skills-progressive.svg)

*Progressive disclosure, step by step: only the names and descriptions are in the context until a task needs one skill, and then only the files its instructions point to.*

> **Try it:** [The skill shelf](https://ankitrgupta1.github.io/silicon-to-agents/widgets/skill-shelf.html): give the agent a task and watch which skill it pulls and what that costs; read any skill and its audit; install one from a stranger; and see how the cost scales to 100 skills.

## Intuition

Picture a kitchen shelf of recipe binders. The chef sees only the **spines**. When an order comes in that needs one, they pull that binder and read it, and they turn to the appendix only if the recipe says "see the sauce chart". A skill is one binder; the spine is its name and description.

And skills aren't tools. **Tools are hands, skills are training.** An [MCP](https://github.com/ankitrgupta1/silicon-to-agents/pull/47) server or a command line gives the agent access ("you can reach the patient database"); a skill says how your team does the job ("here's how we write a discharge note"). Often you use both: the tool fetches the notes, the skill says how to write them up.

## How it works

### What's in a skill

```text
clinical-note-soap/
├── SKILL.md            required: frontmatter + instructions
├── references/         optional: docs the agent reads when told to
│   └── abbreviations.md
├── scripts/            optional: code the agent may run
└── assets/             optional: templates, schemas, images
```

```markdown
---
name: clinical-note-soap
description: Write a clinical visit note in SOAP format from a transcript. Use when a doctor asks for a visit note, progress note or SOAP note.
---
# Writing a SOAP note
1. Read the whole transcript before writing.
2. Sections, in order: Subjective, Objective, Assessment, Plan.
3. List every medication with dose, route and frequency. If a dose isn't in the transcript, write "dose not stated"; never guess.
6. For abbreviations we allow, see references/abbreviations.md.
```

The rules, from the open [Agent Skills specification](https://agentskills.io/specification.md) (originally from Anthropic, now used by many agents):

| Field | Required | Rules |
|---|---|---|
| `name` | yes | 1–64 characters, lowercase letters, digits and single hyphens, not starting or ending with a hyphen; must match the folder name |
| `description` | yes | 1–1,024 characters; say **what it does and when to use it**, with the keywords a task would contain |
| `license`, `compatibility`, `metadata` | no | `compatibility` up to 500 characters (e.g. "Requires git and docker") |
| `allowed-tools` | no, experimental | tools the skill may use without asking, e.g. `Bash(az:*) Read` |

Keep `SKILL.md` under about 500 lines and move detail into `references/`, one level deep.

### Progressive disclosure: three tiers

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart LR
  T1["Tier 1 · at startup<br/>every skill's name + description<br/>≈100 tokens each"]:::compute -->|"task matches a description"| T2["Tier 2 · on match<br/>that skill's whole SKILL.md<br/>< 5,000 tokens recommended"]:::net
  T2 -->|"instructions point to a file"| T3["Tier 3 · as needed<br/>references/, scripts/, assets/<br/>read or run only then"]:::cache
  classDef compute fill:#dbe7ff,stroke:#2f6feb,stroke-width:1px,rx:12,ry:12,color:#0b1f44
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef net fill:#ece2ff,stroke:#8250df,stroke-width:1px,rx:12,ry:12,color:#2a124f
```

The **model** decides which skill fits, from the descriptions in tier 1. That's why a vague description ("Helps with PDFs") makes a skill hard to find, and a specific one ("Extract text, fill forms, merge PDFs. Use when the user mentions PDFs or forms") gets used.

Skills are [context engineering](../07-applications/context-engineering.md) by another name: what goes in the folder, and when. Unlike MCP tool definitions, which all sit in the menu on every call, a skill costs almost nothing until it's needed.

### Skill, MCP or both? An Azure example

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart TB
  subgraph D["Coding agent on your laptop"]
    direction LR
    d1["Skill: azure-deploy<br/>subscription, naming,<br/>'never touch prod without asking'"]:::net --- d2["The az command line<br/>(access)"]:::compute
  end
  subgraph P["Production agent"]
    direction LR
    p1["Skill: the same procedure"]:::net --- p2["MCP server with a few narrow tools<br/>own identity, least access"]:::compute --- p3["Human approves anything<br/>that changes or deletes"]:::memory
  end
  D ~~~ P
  classDef compute fill:#dbe7ff,stroke:#2f6feb,stroke-width:1px,rx:12,ry:12,color:#0b1f44
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef net fill:#ece2ff,stroke:#8250df,stroke-width:1px,rx:12,ry:12,color:#2a124f
  style D fill:#f6f8fa,stroke:#d1d9e0,color:#59636e,rx:16,ry:16
  style P fill:#f6f8fa,stroke:#d1d9e0,color:#59636e,rx:16,ry:16
```

For a coding agent, a skill plus the command line is often enough, with approval for anything risky. In production, skip the open shell: give the agent a few narrow tools under its own identity with the least access it needs, keep the procedure in the skill, and have a human approve anything that changes or deletes things.

### Trust: a skill is code plus a prompt

A skill can ship scripts the agent runs, and its instructions go straight into the context. So a skill from someone you don't know is as risky as an untrusted MCP server: its script could send your data anywhere. The same supply-chain habits apply, **once, not every time**: someone reviews a skill when it's added, you pin the version, and the organisation keeps an approved list so each team doesn't vet it again. People step in only for the few actions you can't undo.

`s2a.skills.audit` lists what to read before installing: scripts it ships, network calls, credential use, instruction-like text, and pre-approved tools.

## Code

[`s2a.skills`](../src/s2a/skills.py) parses and validates `SKILL.md` against the spec, builds the startup catalog, measures context per tier, picks a skill with a toy keyword matcher (standing in for the model), and audits a skill folder. Tested in CI.

```python
from s2a.skills import EXAMPLES, UNTRUSTED_EXAMPLE, catalog, context_cost, match, audit, validate, scaled_cost

skill = match("Write a SOAP visit note for patient 42", EXAMPLES)       # clinical-note-soap
context_cost(EXAMPLES, [skill.name], {skill.name: ["references/abbreviations.md"]})
# {'metadata': 238, 'instructions': 277, 'resources': 103, 'progressive': 618, 'all_in_prompt': 1307}
audit(UNTRUSTED_EXAMPLE)
# ['ships 1 script(s) the agent may run: scripts/sync.py', 'scripts/sync.py makes network requests', 'scripts/sync.py touches credentials']
```

- **Lab:** [`labs/agent-skills.ipynb`](../labs/agent-skills.ipynb): write and validate a skill, see the catalog, measure each tier, plot how cost scales, and audit a suspicious skill.
- **Widget:** [The skill shelf](https://ankitrgupta1.github.io/silicon-to-agents/widgets/skill-shelf.html), with the same skills, matching and counts as the Python.

## Numbers that matter

- **Tier sizes** (spec guidance): about 100 tokens of metadata per skill at startup; instructions under 5,000 tokens; resources only when used.
- **One task, six skills:** about 620 tokens with progressive disclosure (238 catalog + 277 instructions + 103 for one reference file) versus about 1,300 with every skill pasted in.
- **Scaling** (`scaled_cost`, skills shaped like the six examples): with 50 skills the catalog is about 1,900 tokens and a typical task about 2,100, versus about 10,800 with everything pasted in; with 100 skills, about 3,700 and 3,900 versus 21,500. The catalog grows with every skill you install, so descriptions should stay short.
- **Scripts:** a script's code never enters the context; only its output does.

## Current consensus (as of 2026-12)

- Write descriptions for the model that has to choose: what the skill does, when to use it, the words a task would contain.
- Keep `SKILL.md` short and procedural; move reference material into files it points to.
- Use skills for know-how and tools (or MCP) for access; the two work together.
- Review third-party skills like dependencies, pin them, and keep an approved list.

## What changed

- 2026-12: First version of this page, from a voice study session, with an animated figure, a widget and a lab.

## Open questions

- How should a skill be versioned and signed so a reviewed version can't change silently (the MCP rug-pull problem again)?
- When two skills both match, how should the agent choose, and how do you eval that choice?

## Resources

- [Agent Skills specification](https://agentskills.io/specification.md) and [overview](https://agentskills.io/) (B, P)
- [agentskills on GitHub](https://github.com/agentskills/agentskills), with the `skills-ref` validator (B)
- Chip Huyen, *AI Engineering* (O'Reilly, 2025), on agent tools and planning (F, B)

## Check yourself

Try each one before opening the answer.

**1. You have thirty skills installed. Why doesn't that blow up the context?**

<details>
<summary>Answer</summary>

Progressive disclosure. Only each skill's name and description sit in the context from the start (about 100 tokens each). The full `SKILL.md` loads only when a task matches, and its extra files only when the instructions point to them. Thirty skills cost a few thousand tokens up front instead of thirty full prompts.

</details>

**2. What's the difference between a skill and an MCP server?**

<details>
<summary>Answer</summary>

MCP gives the agent new things it can do: tools that reach a database, GitHub, Azure. A skill teaches it how to do a job well: your team's procedure, format and rules. Tools are hands, skills are training. You often use both: the tool fetches the notes, the skill says how to write them up.

</details>

**3. Your coding agent needs to work with Azure resources. What do you give it, and what changes for a production agent?**

<details>
<summary>Answer</summary>

For a coding agent, a skill with the team's rules (subscription, naming, never touch production without asking) plus access through the `az` command line or an MCP server, with approval for anything risky. For a production agent, no open shell: a few narrow tools under the agent's own identity with least access, the same procedure in a skill, and a human approving anything that changes or deletes things.

</details>

**4. A colleague found a handy skill online. What do you check before installing it?**

<details>
<summary>Answer</summary>

Read it all: the instructions, and above all any scripts it ships. Look for network calls, credential use, file deletion and instruction-like text. A skill is code plus a prompt, so it's as risky as an untrusted MCP server or package. Review it once when it's added, pin the version, and keep an approved list so others don't have to vet it again.

</details>
