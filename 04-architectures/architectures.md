# 04 · Architectures

What the network is: how the building blocks are arranged, and the alternatives to the standard transformer.

## Topics

| Topic | What it covers | Status |
|---|---|---|
| [The transformer block](transformer.md) | Residual stream, pre-norm RMSNorm, GQA + RoPE, SwiGLU, where the parameters live | **draft** |
| [Mixture-of-Experts](moe.md) | Routing, shared experts, load balancing, how experts specialise | **draft** |
| [Efficient attention](efficient-attention.md) | Sliding window, linear and gated attention, compressed attention, multi-latent attention, hybrids and which models use them | **draft** |
| State-space models | Mamba, RWKV and other recurrent alternatives in depth (linear attention, Gated DeltaNet and hybrids are in [Efficient attention](efficient-attention.md)) | planned |
| Other directions | Diffusion LMs, recurrent depth, byte-level models, long context | planned |
| Multimodal | Vision encoders, connectors, native multimodal models | planned |

## Start here

- Vaswani et al., *Attention Is All You Need* (2017) (P)
- Sebastian Raschka, *The Big LLM Architecture Comparison* and the LLM Architecture Gallery (B, P)
