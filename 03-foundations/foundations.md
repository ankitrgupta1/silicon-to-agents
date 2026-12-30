# 03 · Foundations

The core ideas inside every language model: turning text into tokens and vectors, letting tokens look at each other, and learning by guessing the next one.

## Why this layer matters

These four pages follow a piece of text into the model and back out: text becomes tokens, tokens become vectors, vectors share information through attention, and the result is a guess about the next token. Everything above this layer rearranges, speeds up or makes use of those four steps.

```mermaid
flowchart BT
  A["<b>04 · Architectures</b><br/>blocks and variants"]:::neutral
  H["<b>03 · Foundations</b><br/>tokens, vectors, attention, loss"]:::here
  B["<b>02 · Distributed</b><br/>many GPUs"]:::neutral
  H -- "gives: the parts to build with" --> A
  B -- "gives: somewhere to run big matrices" --> H
  classDef here fill:#dbe7ff,stroke:#2f6feb,stroke-width:2px,rx:12,ry:12,color:#0b1f44
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
```

*Where Foundations sits: what it takes from the layer below and gives to the layer above.*

## Read in this order

1. **[Tokenization](tokenization.md)**\
   What does the model actually read? Try it: [lab](../labs/tokenizer.ipynb).
2. **[Embeddings and positions](embeddings-positions.md)**\
   How do words become numbers that keep their meaning and order? Try it: [lab](../labs/positions.ipynb).
3. **[Attention](attention.md)**\
   How does a token find the other tokens that matter to it? Try it: [pick a word](https://ankitrgupta1.github.io/silicon-to-agents/widgets/attention.html) · [lab](../labs/transformer-block.ipynb).
4. **[The language-modeling objective](lm-objective.md)**\
   What is the model trained to do, and how is it scored? Try it: [lab](../labs/lm-objective.ipynb).

## You've got it when you can

- explain why the same text costs a different number of tokens in two languages
- work out one attention output by hand for three tokens
- turn a loss of 2.0 into a perplexity and say what it means

## Go deeper

- [*Let's build GPT*](https://www.youtube.com/watch?v=kCc8FmEb1nY), Andrej Karpathy: a transformer written live, line by line
- [*Build a Large Language Model (From Scratch)*](https://github.com/rasbt/LLMs-from-scratch), Sebastian Raschka: the same journey as a book, with code
