# Prerequisites

The maths and PyTorch the rest of the stack assumes. This isn't a layer of the stack: it's where the Fundamentals path begins.

## Why start here

Almost everything a language model does is one of four ideas: multiply matrices, turn scores into probabilities, measure how wrong they were, and nudge the weights. Learn those four well and most formulas later on are just combinations of them. If you already know them, read the *Check yourself* questions at the end of each page and skip ahead.

```mermaid
flowchart BT
  A["<b>03 · Foundations</b><br/>tokens, embeddings, attention"]:::neutral
  H["<b>Prerequisites</b><br/>vectors, probability, gradients, PyTorch"]:::here
  H -- "gives: the maths behind every formula" --> A
  classDef here fill:#dbe7ff,stroke:#2f6feb,stroke-width:2px,rx:12,ry:12,color:#0b1f44
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
```

*Prerequisites is where the climb starts: this is what it gives to the layers above.*

## Read in this order

1. **[Linear algebra](linear-algebra.md)**\
   Why is a language model mostly matrix multiplication? Try it: [lab](../labs/linear-algebra.ipynb).
2. **[Probability and information](probability.md)**\
   How do you score a model's guess? Try it: [lab](../labs/probability.ipynb).
3. **[Calculus and backprop](backprop.md)**\
   How does a model know which weights to change? Try it: [lab](../labs/backprop.ipynb).
4. **[Python and PyTorch](pytorch.md)**\
   How do those ideas look in code? Try it: [lab](../labs/pytorch-basics.ipynb).

## You've got it when you can

- say what shape comes out when you multiply an `(n, d)` matrix by a `(d, k)` matrix, and why
- explain cross-entropy as "average surprise"
- walk a small expression backward and get each gradient by hand

## Not covered yet

| Topic | What it will cover | Status |
|---|---|---|
| Optimization | SGD, momentum, Adam and AdamW, learning-rate schedules (AdamW in brief is in [Train a tiny GPT](../05-training/tiny-gpt.md)) | planned |
| ML basics | MLPs, overfitting, regularization, train, validation and test splits | planned |

## Go deeper

- [*Essence of Linear Algebra*](https://www.3blue1brown.com/topics/linear-algebra) and [*Neural Networks*](https://www.3blue1brown.com/topics/neural-networks), 3Blue1Brown: short videos, the best place to get the pictures
- [*Neural Networks: Zero to Hero*](https://karpathy.ai/zero-to-hero.html), Andrej Karpathy: builds backprop from nothing, in code
- [*Mathematics for Machine Learning*](https://mml-book.github.io/), Deisenroth, Faisal and Ong: a free textbook when you want the full treatment
