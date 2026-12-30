# Changelog

All notable changes to this knowledge base. Releases use calendar versioning (`vYYYY.MM`) and the [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) format.

## Unreleased

### Added

- Pictures for the last four pages without one: [the transformer block](04-architectures/transformer.md), a recorded [tiny GPT](05-training/tiny-gpt.md) training run with samples, the [chat template](07-applications/prompting.md), and [RAG](07-applications/rag.md) from question to cited answer.
- Pictures for the four Prerequisites pages: a [matrix product](prereqs/linear-algebra.md) entry by entry and what LoRA trains, [cross-entropy](prereqs/probability.md) as a floor plus an excess, [backprop](prereqs/backprop.md) on the worked example, and the five-line [training loop](prereqs/pytorch.md) on a one-weight model.
- Pictures for the four Foundations pages: [tokenization](03-foundations/tokenization.md) (a tokenizer learning its merges), [embeddings and positions](03-foundations/embeddings-positions.md) (RoPE dials and the embedding lookup), [attention](03-foundations/attention.md) (one word's scores, shares and blend) and the [objective](03-foundations/lm-objective.md) (guess, see, pay), plus `s2a.attention` and an [attention widget](https://ankitrgupta1.github.io/silicon-to-agents/widgets/attention.html).
- Animated diagrams, batch 6, and the last five placed on their pages: [one tool call](07-applications/context-engineering.md), [the LLMOps request path](07-applications/llmops.md), [the agent loop](08-agents/agent-loop.md), [MCP over the wire](08-agents/mcp.md) and [A2A](08-agents/multi-agent.md).
- Interactive stack explorer on the home page (`widgets/stack-explorer.mjs`): click a layer to see its topics, level, status and widgets. Its data is generated from `myst.yml` and page front matter by `tools/stack_data.py`, and a test keeps it in sync.
- Website redesign: a new landing page (`index.md`) with the stack, pathways and widgets as cards, a site stylesheet (`_static/custom.css`) with an accent colour, softer tables and code blocks and dark-mode support, and a logo and favicon. The GitHub README is unchanged.
- Animated diagrams, batch 5: [RDMA](00-hardware/interconnects.md) (normal copies against the card writing straight into GPU memory), plus one tool call and the agent loop, built ready for their pages (in #41 and #14).
- Animated diagrams, batch 4: [InfiniBand credit flow](00-hardware/interconnects.md) (with a lossy link for contrast), [kernel fusion](01-systems/kernels-and-compilers.md) (memory trips and time) and [cache-aware routing](06-inference/kv-cache.md) (miss, hit, recompute when swamped). New helpers `s2a.kv_cache.pick_replica` and `s2a.roofline.prefill_lower_bound`, with tests.
- Animated diagrams, batch 3: [prefill then decode and batching](06-inference/fundamentals.md) (one weight read for the whole prompt vs one per token; one read shared by a batch, users joining and leaving) and [speculative decoding](06-inference/speculative-decoding.md) (two rounds: a mismatch, then all kept plus a bonus), with numbers from `s2a.roofline` and `s2a.speculative`.
- Three more animated diagrams: [expert parallelism](02-distributed/parallelism.md) (a hot GPU makes the others wait; EPLB evens it), [one MoE layer](04-architectures/moe.md) (top-2 routing, routed afresh each layer) and [disaggregated serving](06-inference/disaggregation.md) (who prefills where, the KV hand-off, the planner resizing pools), with numbers from `s2a.parallel`, `s2a.moe` and `s2a.disagg`.
- Animated architecture diagrams: `s2a.flowsvg` draws diagrams where packets travel along the arrows (one SVG each, plays on GitHub and the site, light and dark, a still diagram with numbered steps when motion is off), with specs in `s2a.diagrams`. First three: the [request path](06-inference/request-lifecycle.md) and [tensor and pipeline parallelism](02-distributed/parallelism.md).
- Repo rule in `AGENTS.md`: pictures first. Every page gets diagrams, and core ideas get an animated SVG at the top that plays on GitHub and the site.
- Topic page: [Agent security](08-agents/agent-security.md): prompt injection, the lethal trifecta, soft vs code defences, least access, sandboxing and approval fatigue, with an animated figure, `s2a.agent_security`, a [lab](labs/agent-security.ipynb) and an interactive widget, [stop a prompt injection](https://ankitrgupta1.github.io/silicon-to-agents/widgets/injection-defences.html).
- Topic page: [Agent evals](08-agents/agent-evals.md): grading the result and the path, running each case several times, pass@k vs pass^k, with an animated figure, `s2a.agent_evals`, a [lab](labs/agent-evals.ipynb) and an interactive widget, [grade the path, run it again](https://ankitrgupta1.github.io/silicon-to-agents/widgets/agent-eval-runs.html).
- Topic page: [Multi-agent systems and A2A](08-agents/multi-agent.md): when to use helper agents, briefs and short findings, one writer, costs, and A2A v1.0 (Agent Cards, tasks and their states), with an animated figure, `s2a.multi_agent` and a [lab](labs/multi-agent.ipynb).
- Topic page: [Agent Skills](08-agents/agent-skills.md): SKILL.md and the spec, progressive disclosure, skills vs tools, and auditing third-party skills, with an animated figure, `s2a.skills`, a [lab](labs/agent-skills.ipynb) and an interactive widget, [the skill shelf](https://ankitrgupta1.github.io/silicon-to-agents/widgets/skill-shelf.html).
- Topic page: [Agent memory across sessions](08-agents/memory.md): facts as embedded rows, search by owner and meaning, replacing stale facts, memory poisoning, with an animated figure, `s2a.memory`, a [lab](labs/memory.ipynb) and an interactive widget, [an agent's memory notebook](https://ankitrgupta1.github.io/silicon-to-agents/widgets/memory-notebook.html).
- Topic page: [MCP, the Model Context Protocol](08-agents/mcp.md) (spec 2026-07-28): discovery and tool calls, building a server, context cost, tool poisoning and pinning, and the lethal trifecta, with `s2a.mcp`, a [lab](labs/mcp.ipynb) and an interactive widget, [MCP, message by message](https://ankitrgupta1.github.io/silicon-to-agents/widgets/mcp-flow.html).
- Topic page: [The agent loop](08-agents/agent-loop.md), with a tested agent loop (`s2a.agent`: tool calling, exit checks with fix laps, tool retries and failure messages), an [agent loop lab](labs/agent-loop.ipynb) and an interactive widget, [the agent loop, lap by lap](https://ankitrgupta1.github.io/silicon-to-agents/widgets/agent-loop.html).
- Topic page: [Evals and LLMOps](07-applications/llmops.md): eval sets, LLM judges and how to check them, tracing, guardrails, and model routing with cascades, with `s2a.llmops`, a [lab](labs/evals-and-llmops.ipynb) and two interactive widgets: [can you trust your LLM judge?](https://ankitrgupta1.github.io/silicon-to-agents/widgets/judge-check.html) and [which model gets the request?](https://ankitrgupta1.github.io/silicon-to-agents/widgets/model-routing.html).
- Topic page: [Context engineering](07-applications/context-engineering.md): ordering for the prefix cache, tool definitions and the tool-call message flow, and clearing, offloading and compaction, with `s2a.context`, a [lab](labs/context-engineering.ipynb) and two interactive widgets: [a tool call, message by message](https://ankitrgupta1.github.io/silicon-to-agents/widgets/tool-call-flow.html) and [keeping an agent's context small](https://ankitrgupta1.github.io/silicon-to-agents/widgets/context-budget.html).
- Topic page: [Efficient attention](04-architectures/efficient-attention.md) (book section 2.5): sliding window, linear, gated, compressed and multi-latent attention and hybrids, with `s2a.efficient_attention` and an [animated widget](https://ankitrgupta1.github.io/silicon-to-agents/widgets/efficient-attention.html).
- Topic page: [Running inference in production](06-inference/production.md) (book chapter 7): autoscaling, cold starts, multi-region, deployment and observability, with `s2a.production`, an interactive [autoscaling widget](https://ankitrgupta1.github.io/silicon-to-agents/widgets/autoscaling.html) and an animated [self-hosted stack widget](https://ankitrgupta1.github.io/silicon-to-agents/widgets/self-hosted-stack.html).
- Topic page: [Life of a request](06-inference/request-lifecycle.md), tracing a request from app to GPU and back, with a scheduler simulation (`s2a.serving.simulate_batching`) and an interactive [continuous batching widget](https://ankitrgupta1.github.io/silicon-to-agents/widgets/continuous-batching.html).
- Topic page: [Other modalities](06-inference/other-modalities.md): vision, embeddings, speech, image and video generation, with token-count and diffusion-cost helpers (`s2a.modalities`).
- [Inference cost](06-inference/inference-cost.md): SLOs, error budgets and goodput, building a small eval set, and pricing models, with `error_budget`, `slo_attainment` and `goodput` in `s2a.economics`.
- Topic page: [Inference cost and product decisions](06-inference/inference-cost.md), with cost-per-token and break-even helpers (`s2a.economics`) and an interactive [cost per token calculator](https://ankitrgupta1.github.io/silicon-to-agents/widgets/cost-per-token.html).
- Topic page: [Interconnects](00-hardware/interconnects.md), with link-time, all-reduce and flow-control helpers (`s2a.interconnect`).
- Topic page: [Datacenter physics: power, cooling and reliability](00-hardware/datacenter-physics.md), with rack and facility power arithmetic (`s2a.power`) and failure-planning helpers (`s2a.reliability`).
- Topic page: [High Bandwidth Memory (HBM)](00-hardware/hbm.md), with bandwidth-from-pins arithmetic (`s2a.hbm`).
- Topic page: [GPU architecture and generations](00-hardware/gpu-architecture.md), with GPU sizing and MIG helpers (`s2a.hardware`).
- Topic page: [Kernels, fusion and compilers](01-systems/kernels-and-compilers.md), with fusion and launch-overhead arithmetic (`s2a.fusion`).
- Interactive widget: [PagedAttention: reserved vs paged](https://ankitrgupta1.github.io/silicon-to-agents/widgets/paged-attention.html), linked from `06-inference/serving-engines.md`.
- Topic page: [Serving engines, orchestration and benchmarking](06-inference/serving-engines.md), with paged-memory and percentile helpers (`s2a.serving`).
- Topic page: [Disaggregated serving](06-inference/disaggregation.md), with KV-transfer and routing arithmetic (`s2a.disagg`).
- Topic page: [Model parallelism for inference](02-distributed/parallelism.md), with simulated tensor, pipeline and expert parallelism (`s2a.parallel`).
- Interactive widget: [MoE routing and expert parallelism](https://ankitrgupta1.github.io/silicon-to-agents/widgets/moe-routing.html), linked from `04-architectures/moe.md`.
- Topic page: [Mixture of Experts](04-architectures/moe.md), with a NumPy MoE layer and load-balancing loss (`s2a.moe`).
- Interactive widget: [Speculative decoding, step by step](https://ankitrgupta1.github.io/silicon-to-agents/widgets/speculative-decoding.html), linked from `06-inference/speculative-decoding.md`.
- Topic page: [Speculative decoding](06-inference/speculative-decoding.md), with verification, acceptance-rate and n-gram helpers (`s2a.speculative`).
- Interactive widget: [Block quantization explorer](https://ankitrgupta1.github.io/silicon-to-agents/widgets/quantization.html), linked from `06-inference/quantization.md`.
- Topic page: [Quantization](06-inference/quantization.md), with simulated FP4/FP8/INT block quantization (`s2a.quant`).
- Interactive widget: [Roofline explorer](https://ankitrgupta1.github.io/silicon-to-agents/widgets/roofline.html), linked from `06-inference/fundamentals.md`.
- Topic page: [Inference fundamentals](06-inference/fundamentals.md), with roofline and decode-floor arithmetic (`s2a.roofline`).
- Topic page: [RAG basics](07-applications/rag.md), with chunking, BM25, dense and hybrid retrieval and evaluation (`s2a.rag`) and a [RAG lab](labs/rag.ipynb) that searches this repository.
- Topic page: [Prompting](07-applications/prompting.md), with chat templates, constrained decoding and caching arithmetic (`s2a.prompting`) and a [prompting lab](labs/prompting.ipynb).
- Topic page: [Probability & information](prereqs/probability.md), with entropy, cross-entropy and KL helpers (`s2a.info`) and a [probability lab](labs/probability.ipynb).
- Topic page: [Linear algebra](prereqs/linear-algebra.md), with helpers (`s2a.linalg`) and a [linear algebra lab](labs/linear-algebra.ipynb).
- Topic page: [Python & PyTorch](prereqs/pytorch.md), with a [PyTorch basics lab](labs/pytorch-basics.ipynb).
- Topic page: [Calculus & backprop](prereqs/backprop.md), with a from-scratch autograd engine (`s2a.autograd`) and a [backprop lab](labs/backprop.ipynb).
- Topic page: [Train a tiny GPT](05-training/tiny-gpt.md), with a trainable PyTorch model (`s2a.gpt`) and a [tiny GPT lab](labs/tiny-gpt.ipynb).
- CI now installs PyTorch and smoke-tests every notebook.
- Topic page: [The transformer block](04-architectures/transformer.md), with a NumPy forward pass of a modern transformer (`s2a.transformer`) and a [transformer block lab](labs/transformer-block.ipynb).
- Topic page: [The language-modeling objective](03-foundations/lm-objective.md), with loss, perplexity and a bigram model (`s2a.lm`) and a [language-modeling lab](labs/lm-objective.ipynb). Completes the Foundations layer.
- Topic page: [Embeddings & positions](03-foundations/embeddings-positions.md), with RoPE and sinusoidal encodings (`s2a.positions`) and a [positions lab](labs/positions.ipynb).
- Interactive [KV-cache calculator](https://ankitrgupta1.github.io/silicon-to-agents/widgets/kv-cache.html) that runs in the browser.
- Hidden answers in the *Check yourself* sections, and in the topic template.
- Site build check on every pull request.
- Topic page: [Tokenization](03-foundations/tokenization.md), with a from-scratch byte-level BPE tokenizer (`s2a.bpe`) and a [tokenizer lab](labs/tokenizer.ipynb).
- Repository scaffold: nine stack layers, prerequisites and cross-cutting sections.
- Three learning pathways: Fundamentals, Builder, Practitioner.
- Topic template and AGENTS.md conventions.
- First topic page: [Attention](03-foundations/attention.md).
- KV-cache calculator (`s2a.kv_cache`) with tests and a Colab-ready notebook.
- Website built with Jupyter Book 2 and deployed to GitHub Pages.
- CI for tests, plus a weekly link check.
- Topic page: [KV cache](06-inference/kv-cache.md).
- Licenses: MIT for code, CC BY 4.0 for written content.

### Changed

- After an independent review: seventeen more diagrams redrawn, so the smallest text in any of them is 10 px on a laptop (it was 5.6), arrows that stay visible inside panels in dark mode, corrections to the new pictures, how to read a model's `config.json` on the [transformer page](04-architectures/transformer.md), and self-test questions that match what the pages teach.
- On phones and small tablets, the contents list shows only a page's main sections, in two columns, so the first sentence is on the first screen.
- Layer overview pages rewritten: why the layer matters, what it takes from the layer below and gives to the one above, a reading order with the question each page answers, a self-test, and what isn't covered yet. The cross-cutting page now follows one question (cost, quality, safety, speed) through the stack. Pages and labs in the sidebar are in reading order, and two missing labs (context engineering, evals and LLMOps) are on the site.
- Thirteen wide diagrams redrawn top to bottom so their text is readable on the page (it was 6.7–9 px), and the pale grey labels on dashed boxes are darker everywhere.
- [Builder](pathways/builder.md) and [Practitioner](pathways/practitioner.md) paths link to the pages that now exist; only data and scaling laws, post-training and state-space models are still marked planned.
- AGENTS.md: after fixing what a design reviewer found, the same reviewer checks the fixes before the pull request.
- [KV cache](06-inference/kv-cache.md): new section on prefix caching in practice (exact matching, prompt layout, pricing, preemption, cache-aware routing, long contexts) and two more *Check yourself* questions.
- Layer overview pages are named after their layer (e.g. `00-hardware/hardware.md`) so site URLs are readable, like `/hardware`.
- GitHub Actions updated to their Node 24 versions.

### Fixed

- About twenty links that opened a layer overview now open the page they name (for example, disaggregation and the roofline).
- Site rendering: diagram labels were cut off at the bottom on every page because the article's line spacing leaked into them; wide diagrams now keep a readable size on phones and scroll sideways; the stack explorer keeps your place when you switch theme; four pages no longer slide sideways on phones.

