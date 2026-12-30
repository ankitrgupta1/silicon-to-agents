"""Record the run shown in the "Train a tiny GPT" picture.

Same setup as labs/tiny-gpt.ipynb (seed, model, data, optimizer, 2,000 steps), pausing at a few
steps to measure the held-out loss and take a sample. Measuring draws random batches too, so the
training batches aren't the exact ones the lab sees. Needs PyTorch; takes about five minutes on two CPU cores.
Paste the output into TINY_RUN in src/s2a/diagrams_apps.py. Different PyTorch versions or
hardware can change the exact letters.

    python tools/record_tiny_run.py path/to/tinyshakespeare.txt
"""
import sys

import torch

from s2a.gpt import GPT, estimate_loss, generate, train
from s2a.transformer import TransformerConfig

torch.manual_seed(0)
text = open(sys.argv[1], encoding="utf-8").read()
chars = sorted(set(text))
to_id = {c: i for i, c in enumerate(chars)}
data = torch.tensor([to_id[c] for c in text])
split = int(0.9 * len(data))
train_data, val_data = data[:split], data[split:]
model = GPT(TransformerConfig(vocab_size=len(chars), d_model=128, n_layers=4, n_heads=4, n_kv_heads=2, d_ff=344))
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
done = 0
for step in [0, 100, 250, 500, 1000, 1500, 2000]:
    if step > done:
        train(model, train_data, steps=step - done, batch_size=32, context=64, optimizer=optimizer)
        done = step
    loss = estimate_loss(model, val_data, context=64)
    rng = torch.get_rng_state()                     # sampling must not disturb the training run
    torch.manual_seed(1)
    sample = "".join(chars[i] for i in generate(model, [to_id["\n"]], 90, context=64, temperature=0.7))
    torch.set_rng_state(rng)
    print((step, round(loss, 3), sample.strip().splitlines()), flush=True)
