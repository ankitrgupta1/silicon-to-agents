# 06 · Inference

Running a trained model fast and cheaply: from a single forward pass to serving at cluster scale.

## Topics

| Topic | What it covers | Status |
|---|---|---|
| [Inference fundamentals](fundamentals.md) | Prefill vs decode, the roofline, batching, TTFT and throughput, context limits | **draft** |
| [KV cache](kv-cache.md) | Sizing math, PagedAttention, prefix caching, KV quantization and offload | **draft** |
| [Quantization](quantization.md) | INT vs FP formats, block scaling (NVFP4, MX), GPTQ/AWQ, KV-cache quantization, checking quality | **draft** |
| [Speculative decoding](speculative-decoding.md) | Draft models, Medusa, EAGLE, multi-token prediction heads, n-gram lookup | **draft** |
| [Serving engines](serving-engines.md) | vLLM, SGLang, TensorRT-LLM, Dynamo, cache-sharing security, benchmarking (llama.cpp/Ollama, MLX planned) | **draft** |
| [Disaggregated serving](disaggregation.md) | Splitting prefill and decode, KV transfer, conditional disaggregation, xPyD, chunked prefill | **draft** |
| [Inference cost and product decisions](inference-cost.md) | API vs self-hosting, knowing your app, model selection and small eval sets, cost per token and utilization, pricing models, latency percentiles, SLOs and goodput | **draft** |
| [Life of a request](request-lifecycle.md) | End to end from app to GPU: gateway, router, Kubernetes pods and nodes, the engine queue, continuous batching and chunked prefill, streaming | **draft** |
| [Running inference in production](production.md) | Autoscaling on engine metrics, cold starts, scale to zero, multi-region capacity and failover, canary deploys, observability, what managed APIs expose, client code | **draft** |
| [Other modalities](other-modalities.md) | Vision language models, embeddings, speech recognition, text to speech, image and video generation: what changes for inference | **draft** |

## Try it

- [Interactive KV-cache calculator](https://ankitrgupta1.github.io/silicon-to-agents/widgets/kv-cache.html) (in your browser)
- [KV-cache calculator notebook](../calculators/kv-cache.ipynb) (Python)

## Start here

- vLLM's PagedAttention paper; the FlashAttention papers (B, P)
- *How to Scale Your Model*, "All About Transformer Inference" chapter (P)
