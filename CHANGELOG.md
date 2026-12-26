# Changelog

All notable changes to this knowledge base. Releases use calendar versioning (`vYYYY.MM`) and the [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) format.

## Unreleased

### Added

- Animated diagrams, batch 5: [RDMA](00-hardware/interconnects.md) (normal copies against the card writing straight into GPU memory), plus one tool call and the agent loop, built ready for their pages (in #41 and #14).
- Animated diagrams, batch 4: [InfiniBand credit flow](00-hardware/interconnects.md) (with a lossy link for contrast), [kernel fusion](01-systems/kernels-and-compilers.md) (memory trips and time) and [cache-aware routing](06-inference/kv-cache.md) (miss, hit, recompute when swamped). New helpers `s2a.kv_cache.pick_replica` and `s2a.roofline.prefill_lower_bound`, with tests.
- Animated diagrams, batch 3: [prefill then decode and batching](06-inference/fundamentals.md) (one weight read for the whole prompt vs one per token; one read shared by a batch, users joining and leaving) and [speculative decoding](06-inference/speculative-decoding.md) (two rounds: a mismatch, then all kept plus a bonus), with numbers from `s2a.roofline` and `s2a.speculative`.
- Three more animated diagrams: [expert parallelism](02-distributed/parallelism.md) (a hot GPU makes the others wait; EPLB evens it), [one MoE layer](04-architectures/moe.md) (top-2 routing, routed afresh each layer) and [disaggregated serving](06-inference/disaggregation.md) (who prefills where, the KV hand-off, the planner resizing pools), with numbers from `s2a.parallel`, `s2a.moe` and `s2a.disagg`.
- Animated architecture diagrams: `s2a.flowsvg` draws diagrams where packets travel along the arrows (one SVG each, plays on GitHub and the site, light and dark, a still diagram with numbered steps when motion is off), with specs in `s2a.diagrams`. First three: the [request path](06-inference/request-lifecycle.md) and [tensor and pipeline parallelism](02-distributed/parallelism.md).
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

- [KV cache](06-inference/kv-cache.md): new section on prefix caching in practice (exact matching, prompt layout, pricing, preemption, cache-aware routing, long contexts) and two more *Check yourself* questions.
- Layer overview pages are named after their layer (e.g. `00-hardware/hardware.md`) so site URLs are readable, like `/hardware`.
- GitHub Actions updated to their Node 24 versions.
