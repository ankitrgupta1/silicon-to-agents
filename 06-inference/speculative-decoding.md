---
id: inference.speculative-decoding
title: Speculative Decoding
layer: 06-inference
pathways: [practitioner]
level: intermediate
prereqs: [inference.fundamentals, inference.kv-cache]
status: evolving
last_reviewed: 2026-12-26
review_every_days: 120
---

# Speculative Decoding

## TL;DR

A cheap guesser proposes the next few tokens; the big model checks them all in one forward pass and keeps the ones it agrees with. Because decode is memory-bound, checking four tokens costs about the same as producing one, so each trip through the weights can yield several tokens. With greedy decoding the output is exactly what the big model would have written alone. It helps most at small batch sizes and on predictable text.

## Intuition

In decode, the big model fetches all its weights to write one token, and the compute units mostly sit idle. Speculative decoding puts that idle compute to work.

Say the text so far is "The cat sat on". A guesser quickly proposes "the", "mat", "and", "purred". The big model runs those four guesses through in one pass. If it would have written "the mat while…", it keeps "the" and "mat", replaces "and" with its own "while", and throws away "purred". One pass, three tokens.

## How it works

### Why checking is cheap: every position predicts

When a model processes several tokens in one pass, it produces a next-token prediction **at every position**, not only the last. In ordinary prefill we use only the final one. Verification is a mini-prefill over just the guessed tokens (everything earlier is already in the [KV cache](kv-cache.md)):

1. Feed the guesses through the big model in one pass. Its output at each position says what it would have chosen there.
2. Compare those choices with the guesses, left to right, and keep guesses up to the first mismatch.
3. At the mismatch, use the big model's own token. If every guess matched, you also get one free "bonus" token after the last guess.

So each pass yields between 1 and k + 1 tokens for k guesses. The checking is done by the big model itself plus a simple comparison in the serving engine; nothing is learned at this point. With sampling (temperature > 0), a rejection-sampling rule accepts or replaces guesses so the output has *exactly* the big model's distribution ([Leviathan et al.](https://arxiv.org/abs/2211.17192); [Chen et al.](https://arxiv.org/abs/2302.01318)).

> **A caution on the book's analogy.** *Inference Engineering* compares checking a guess to checking a sudoku: easy compared with solving it. Per position, checking costs the same compute as generating. The saving is that k + 1 positions share one read of the weights.

![Animated: text so far, The cat sat on. A guesser proposes four tokens, the mat and purred. The big model checks all four in one pass and gives its own pick at each position: the mat while it slept. The engine keeps the and mat, which match, adds the big model's while at the first mismatch, and drops purred: three tokens from one pass. In round two the guesses it was fast asleep all match, so the pass gives five tokens including a bonus full stop](images/speculative-decoding.svg)

*Two rounds of speculative decoding. The big model only ever writes tokens it agrees with, so with greedy decoding the output is identical; each pass yields between 1 and k + 1 tokens (`s2a.speculative.greedy_verify`).*

> **Try it:** [Speculative decoding, step by step](https://ankitrgupta1.github.io/silicon-to-agents/widgets/speculative-decoding.html) — step through three rounds of the cat example, then drag the acceptance rate, draft length and draft cost to see the speedup and the best k.

### Where the guesses come from

| Guesser | How it works | Needs training? |
|---|---|---|
| **Draft model** | A smaller model of the same family (same tokenizer) generates k tokens one by one. The book's rule of thumb: at least 10× smaller; in practice often a few billion parameters | No, but fine-tuning or distillation raises acceptance |
| **[Medusa](https://arxiv.org/abs/2401.10774) heads** | Extra small output heads on the big model's top-layer hidden state; head 1 predicts the token after next, head 2 the one after that, and so on | Yes, only the heads; the big model stays frozen |
| **[EAGLE](https://arxiv.org/abs/2401.15077)** | One small layer that takes the big model's top-layer features and chains out guesses autoregressively | Yes, only the extra layer |
| **Multi-token prediction (MTP)** | The model is trained with modules that predict several tokens ahead, which can be reused as the guesser (e.g. [DeepSeek-V3](https://arxiv.org/abs/2412.19437)) | Built in during pretraining |
| **N-gram / prompt lookup** | Copy what followed the last few tokens earlier in the context; great for code edits and quoting documents ([lookahead decoding](https://arxiv.org/abs/2402.02057) is a related draft-free method) | No |

**What "reading the hidden state" means.** The big model is a stack of layers. At the top, each position holds a long vector (thousands of numbers) summarising everything so far: topic, grammar, where the sentence is heading. Normally only the final output layer reads it, to pick the next token. Medusa heads and EAGLE are extra small readers of that same vector, trained to guess tokens further ahead. They see the same context as the big model; they just answer a different question. Training them means running lots of text through the frozen big model, recording its hidden states and the tokens it went on to produce, and fitting only the small add-on to predict them.

**The live loop, with heads.** Each pass (1) checks the previous round's guesses and (2) produces fresh hidden states from which the heads make the next round's guesses, at almost no extra cost.

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart LR
  CTX["Context tokens"]:::neutral --> BIG
  subgraph BIG["Big model · frozen weights"]
    direction TB
    LY["Transformer layers 1…N"]:::compute --> HS["Top-layer hidden state<br/>summary of everything so far"]:::compute
  end
  HS --> LM["Normal output head<br/>→ token t+1"]:::compute
  HS --> M1["Medusa head 1<br/>→ guess for t+2"]:::net
  HS --> M2["Medusa head 2<br/>→ guess for t+3"]:::net
  HS --> EG["or: EAGLE layer<br/>chains guesses t+2, t+3, …"]:::net
  M1 & M2 & EG --> NEXT["Guesses verified in the<br/>big model's next pass"]:::cache
  classDef compute fill:#dbe7ff,stroke:#2f6feb,stroke-width:1px,rx:12,ry:12,color:#0b1f44
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef net fill:#ece2ff,stroke:#8250df,stroke-width:1px,rx:12,ry:12,color:#2a124f
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
  classDef idle fill:#f6f8fa,stroke:#c1c8cf,stroke-width:1px,rx:12,ry:12,color:#8c959f,stroke-dasharray:4 3
  style BIG fill:#f6f8fa,stroke:#d1d9e0,color:#59636e,rx:16,ry:16
```

*Heads-based speculation. Only the small add-ons (violet) are trained; they read the big model's own hidden state, so guessing costs almost nothing extra.*

### How much faster: acceptance rate

The **acceptance rate** a is the share of guesses the big model keeps. If each guess is accepted independently with probability a, the expected tokens per big-model pass with k guesses is

$$
\mathbb{E}[\text{tokens per pass}] = \frac{1 - a^{k+1}}{1 - a}
$$

and the speedup is that divided by the cost of a round, `k × (draft step cost) + 1` ([Leviathan et al.](https://arxiv.org/abs/2211.17192)). Guesses get less reliable deeper into the sequence, and one rejection discards all later guesses, so short, high-acceptance drafts win.

### When it stops helping

- **Large batches.** The trick spends idle compute. At high batch sizes compute is already busy serving other users, so verification costs real time and rejected guesses are pure waste. Engines turn speculation down or off as load rises.
- **Unpredictable text.** High temperature and creative writing have many plausible next tokens, so acceptance drops. Code edits, structured output and factual answers are easier to guess.
- **Domain mismatch.** A guesser trained mostly on one kind of text guesses worse on another.
- It only speeds up decode (TPS); it does nothing for time to first token.

## Code

[`s2a.speculative`](../src/s2a/speculative.py): greedy verification (the "cat sat on" example is a test), expected tokens per pass, speedup and best draft length for a given acceptance rate and draft cost, and n-gram (prompt lookup) proposals.

```python
from s2a.speculative import greedy_verify, expected_tokens_per_pass, speedup

greedy_verify(["the", "mat", "and", "purred"], ["the", "mat", "while", "it", "slept"])
# -> ['the', 'mat', 'while']
expected_tokens_per_pass(0.8, 4)   # ~3.4 tokens per pass
speedup(0.8, 4, draft_cost=0.05)   # ~2.8x
```

Interactive widget: [Speculative decoding, step by step](https://ankitrgupta1.github.io/silicon-to-agents/widgets/speculative-decoding.html). Lab notebook: planned.

## Numbers that matter

From `s2a.speculative`, assuming independent acceptance and a draft step costing 5% of a big-model pass:

| Acceptance rate | Best k | Tokens per pass | Speedup |
|---|---|---|---|
| 0.6 | 4 | 2.3 | ~1.9× |
| 0.8 | 8 | 4.3 | ~3.1× |
| 0.9 | 13 | 7.7 | ~4.7× |

The model's "best k" is optimistic: it assumes every guess is equally likely to be accepted. Real speedups are lower and favour shorter drafts: verification is not perfectly free, acceptance falls with depth, and batching eats the spare compute.

## Current consensus (as of 2026-12)

- EAGLE-style heads and built-in MTP modules are the common choices in production engines (vLLM, SGLang, TensorRT-LLM); separate draft models remain the zero-training option.
- N-gram/prompt-lookup speculation is cheap and widely enabled for coding and editing workloads.
- Speculation is tuned per workload and switched off at high load.

## What changed

- 2026-12-26: the round-by-round diagram is now animated: guesses checked in one big-model pass, kept up to the first mismatch, and a bonus token when all match.
- 2026-12: First version, written from study sessions on *Inference Engineering* (Kiely, 2026), with gaps filled in.
- 2026-12: Added diagrams and an interactive widget.
- 2026-12: Added an architecture diagram and restyled the diagrams.

## Open questions

- How should engines choose k and turn speculation on or off dynamically as batch size and acceptance change?

## Resources

- Philip Kiely, *Inference Engineering* (Baseten Books, 2026), section 5.2 (B, P)
- Leviathan, Kalman & Matias, [*Fast Inference from Transformers via Speculative Decoding*](https://arxiv.org/abs/2211.17192) (2022) (P)
- Chen et al., [*Accelerating Large Language Model Decoding with Speculative Sampling*](https://arxiv.org/abs/2302.01318) (2023) (P)
- Cai et al., [*Medusa*](https://arxiv.org/abs/2401.10774) (2024) (P)
- Li et al., [*EAGLE*](https://arxiv.org/abs/2401.15077) (2024) (P)
- Fu et al., [*Break the Sequential Dependency of LLM Inference Using Lookahead Decoding*](https://arxiv.org/abs/2402.02057) (2024) (P)

## Check yourself

Try each one before opening the answer.

**1. Who checks the guessed tokens, and how?**

<details>
<summary>Answer</summary>

The big model itself. It runs all the guessed tokens through in one pass, which gives its own prediction at every position. The engine compares those with the guesses and keeps them up to the first mismatch, then uses the big model's token at that point (or a bonus token if all matched). The guesser (draft model or heads) only proposes.

</details>

**2. Why does speculative decoding stop helping when the batch gets very large?**

<details>
<summary>Answer</summary>

It works by using compute that sits idle while decode waits on memory. With a large batch, that compute is already busy with other users' tokens, so checking extra guesses costs real time and wrong guesses waste it. Engines switch it off under heavy load.

</details>

**3. What is the acceptance rate, and what kind of text has a low one?**

<details>
<summary>Answer</summary>

The share of guesses the big model keeps. It sets the speedup: high acceptance means several tokens per pass, low acceptance means wasted guessing. Creative or random text, especially at high temperature, has many plausible next tokens and is hard to guess; code edits and factual answers are easy.

</details>
