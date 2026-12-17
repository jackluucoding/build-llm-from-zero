"""Run multiple attention heads in parallel, concatenate, and project (Chapter 7)."""
from pathlib import Path
import sys
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.config import GPTConfig
from src.ch05_self_attention import SingleHeadAttention

config = GPTConfig()


class MultiHeadAttention(nn.Module):
    def __init__(self):
        super().__init__()
        head_size = config.n_embd // config.n_heads
        self.heads = nn.ModuleList([SingleHeadAttention(head_size) for _ in range(config.n_heads)])
        self.proj = nn.Linear(config.n_embd, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        head_outputs = [h(x) for h in self.heads]
        out = torch.cat(head_outputs, dim=-1)
        out = self.dropout(self.proj(out))
        return out


if __name__ == "__main__":
    torch.manual_seed(42)
    print("Chapter 7: Multi-Head Attention\n")
    mha = MultiHeadAttention()
    head_size = config.n_embd // config.n_heads
    print(f"Config: n_heads={config.n_heads}, head_size={head_size}")
    print(f"MultiHeadAttention total parameters: {sum(p.numel() for p in mha.parameters()):,}")
    print(f"  From {config.n_heads} heads: {sum(p.numel() for h in mha.heads for p in h.parameters()):,}")
    print(f"  From output proj : {sum(p.numel() for p in mha.proj.parameters()):,}")

    x = torch.randn(2, 10, config.n_embd)
    out = mha(x)
    print(f"\nInput  shape: {x.shape}\nOutput shape: {out.shape}   (same shape as input!)")

    print("\n--- Comparing one head vs multi-head ---")
    single_head = SingleHeadAttention(head_size)
    with torch.no_grad():
        single_out, multi_out = single_head(x), mha(x)
    print(f"Single head output  shape: {single_out.shape}  (head_size=32)")
    print(f"Multi-head output   shape: {multi_out.shape}  (C=128)")
    ratio = multi_out.shape[-1] // single_out.shape[-1]
    print(f"\nMulti-head output has {ratio}x more channels - it sees {config.n_heads} perspectives at once.")
    print("\nMulti-head attention done! Ready for Chapter 8.")
