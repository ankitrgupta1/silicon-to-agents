# 06 · Inference

Running a trained model fast and cheaply: from a single forward pass to serving at cluster scale.

## Topics

| Topic | What it covers | Status |
|---|---|---|
| Inference fundamentals | Prefill vs decode, batching, TTFT and throughput, sampling, structured output | planned |
| [KV cache](kv-cache.md) | Sizing math, PagedAttention, prefix caching, KV quantization and offload | **draft** |
| Quantization | GPTQ, AWQ, FP8/FP4, GGUF | planned |
| Speculative decoding | Draft models, Medusa, EAGLE, multi-token prediction heads | planned |
| [Serving engines](serving-engines.md) | vLLM, SGLang, TensorRT-LLM, Dynamo, cache-sharing security, benchmarking (llama.cpp/Ollama, MLX planned) | **draft** |
| Disaggregated serving | Splitting prefill and decode; KV-aware routing | planned |
| Inference cost | Tokens per dollar, latency targets | planned |

## Try it

- [Interactive KV-cache calculator](https://ankitrgupta1.github.io/silicon-to-agents/widgets/kv-cache.html) (in your browser)
- [KV-cache calculator notebook](../calculators/kv-cache.ipynb) (Python)

## Start here

- vLLM's PagedAttention paper; the FlashAttention papers (B, P)
- *How to Scale Your Model*, "All About Transformer Inference" chapter (P)
