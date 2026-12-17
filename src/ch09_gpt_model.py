"""Assemble the complete GPT language model architecture (Chapter 10)."""
from pathlib import Path
import sys
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.config import GPTConfig
from src.ch08_transformer_block import TransformerBlock

config = GPTConfig()


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.blocks = nn.Sequential(*[
            TransformerBlock() for _ in range(cfg.n_layers)
        ])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)

    def forward(self, token_ids):
        B, T = token_ids.shape
        assert T <= self.cfg.block_size, f"Sequence length {T} exceeds block_size {self.cfg.block_size}"
        tok_emb = self.token_emb(token_ids)
        positions = torch.arange(T, device=token_ids.device)
        pos_emb = self.pos_emb(positions)
        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        return logits


if __name__ == "__main__":
    torch.manual_seed(42)
    print("Chapter 10: The Full GPT Model\n")
    model = GPT(config)
    total_params = sum(p.numel() for p in model.parameters())
    print("Model parameter breakdown:")
    print(f"  Token embedding  : {model.token_emb.weight.numel():>10,}")
    print(f"  Position embedding: {model.pos_emb.weight.numel():>9,}")
    print(f"  {config.n_layers} Transformer blocks: {sum(p.numel() for p in model.blocks.parameters()):>9,}")
    print(f"  LM head          : {sum(p.numel() for p in model.lm_head.parameters()):>10,}")
    print(f"  LayerNorm (final): {sum(p.numel() for p in model.ln_f.parameters()):>10,}")
    print(f"  ---\n  TOTAL            : {total_params:>10,}")

    B, T = 2, 10
    token_ids = torch.randint(0, config.vocab_size, (B, T))
    logits = model(token_ids)
    print(f"\nInput  shape: {token_ids.shape}   (B, T)")
    print(f"Output shape: {logits.shape}  (B, T, vocab_size)")
    print(f"\nAt each position, model outputs {config.vocab_size} scores.\nThe highest score = best guess for next character.")

    print("\nFirst position logits (top 5 scores):")
    top5 = logits[0, 0].topk(5)
    for score, idx in zip(top5.values.tolist(), top5.indices.tolist()):
        print(f"  token {idx:2d}: {score:.3f}")
    print("\nNote: these are random (untrained model).\n\nFull GPT model done! Ready for Chapter 11.")
