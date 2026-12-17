"""Implement single-head scaled dot-product self-attention with a causal mask (Chapter 6)."""
from pathlib import Path
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.config import GPTConfig

config = GPTConfig()
HEAD_SIZE = config.n_embd // config.n_heads


class SingleHeadAttention(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.head_size = head_size
        C = config.n_embd
        self.query = nn.Linear(C, head_size, bias=False)
        self.key = nn.Linear(C, head_size, bias=False)
        self.value = nn.Linear(C, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(config.block_size, config.block_size)))
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        B, T, C = x.shape
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)
        scale = HEAD_SIZE ** -0.5
        scores = q @ k.transpose(-2, -1) * scale

        scores = scores.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        weights = F.softmax(scores, dim=-1)
        self.last_weights = weights.detach()
        weights = self.dropout(weights)
        out = weights @ v
        return out


if __name__ == "__main__":
    torch.manual_seed(42)
    print("Chapter 6: Self-Attention (Single Head)\n")
    print(f"Config: n_embd={config.n_embd}, head_size={HEAD_SIZE}")

    head = SingleHeadAttention(HEAD_SIZE)
    print(f"SingleHeadAttention parameters: {sum(p.numel() for p in head.parameters()):,}")

    B, T = 2, 10
    x = torch.randn(B, T, config.n_embd)
    out = head(x)
    print(f"\nInput shape : {x.shape}\nOutput shape: {out.shape}   (B, T, head_size)")

    print("\n--- Attention weights (what token 5 attends to) ---")
    print("Token 5 attends to tokens 0..5 (future tokens masked):")
    for i, wi in enumerate(head.last_weights[0, 5].tolist()):
        print(f"  token {i}: {wi:.3f}  {'#' * int(wi * 30)}".rstrip())
    print("\nSelf-attention done! Ready for Chapter 7.")
