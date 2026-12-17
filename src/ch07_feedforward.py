"""Implement the position-wise feed-forward network, GELU, and LayerNorm (Chapter 8)."""
from pathlib import Path
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.config import GPTConfig

config = GPTConfig()


class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        C = config.n_embd
        self.net = nn.Sequential(
            nn.Linear(C, 4 * C),
            nn.GELU(),
            nn.Linear(4 * C, C),
            nn.Dropout(config.dropout),
        )

    def forward(self, x):
        return self.net(x)


if __name__ == "__main__":
    torch.manual_seed(42)
    print("Chapter 8: Feed-Forward Layer and Layer Norm\n")
    ff = FeedForward()
    print(f"FeedForward parameters: {sum(p.numel() for p in ff.parameters()):,}")
    print(f"  (C={config.n_embd} -> 4C={4 * config.n_embd} -> C={config.n_embd})")

    x = torch.randn(2, 10, config.n_embd)
    out = ff(x)
    print(f"\nInput  shape: {x.shape}\nOutput shape: {out.shape}   (same shape as input)")

    print("\n--- GELU activation ---")
    print("GELU is like ReLU (zeros out negatives) but with a smooth curve.")
    sample = torch.tensor([-3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0])
    print(f"\n  Input : {sample.tolist()}")
    print(f"  GELU  : {[round(v, 3) for v in F.gelu(sample).tolist()]}")
    print(f"  ReLU  : {F.relu(sample).tolist()}")

    print("\n--- Layer Normalization ---")
    print("LayerNorm re-centers and re-scales values at each position.")
    ln = nn.LayerNorm(config.n_embd)
    x_single = torch.randn(config.n_embd) * 10 + 5
    x_normed = ln(x_single)
    print(f"\nBefore LayerNorm: mean={x_single.mean():.2f}, std={x_single.std():.2f}")
    print(f"After  LayerNorm: mean={x_normed.mean():.4f}, std={x_normed.std():.4f}")
    print("(After normalization: mean ~0, std ~1)\n\nFeed-forward and LayerNorm done! Ready for Chapter 9.")
