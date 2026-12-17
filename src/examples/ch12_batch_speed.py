"""Benchmark 32 sequences processed sequentially versus as one parallel batch (Chapter 12)."""
from pathlib import Path
import sys
import time
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.ch09_gpt_model import GPT
from src.utils.config import GPTConfig

cfg = GPTConfig()
torch.manual_seed(42)
model = GPT(cfg)
batch = torch.randint(0, cfg.vocab_size, (32, cfg.block_size))

with torch.no_grad():
    t0 = time.perf_counter()
    for row in batch:
        model(row.unsqueeze(0))
    one_at_a_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    model(batch)
    as_one_batch = time.perf_counter() - t0

print(f"32 sequences, one at a time : {one_at_a_time:.3f} s")
print(f"the same 32 as one batch    : {as_one_batch:.3f} s")
print(f"batching is {one_at_a_time / as_one_batch:.1f}x faster on this machine")
