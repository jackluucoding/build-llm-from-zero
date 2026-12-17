"""Combine token embeddings and positional embeddings into model inputs (Chapter 5)."""
from pathlib import Path
import sys
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.config import GPTConfig

config = GPTConfig()

if __name__ == "__main__":
    torch.manual_seed(42)
    print("Chapter 5: Embeddings\n\n--- 1. The embedding table ---")
    token_emb = nn.Embedding(config.vocab_size, config.n_embd)
    print(f"Embedding table shape: {token_emb.weight.shape}")
    print(f"  vocab_size = {config.vocab_size}  (one row per character)")
    print(f"  n_embd     = {config.n_embd}  (numbers per character)")

    print("\n--- 2. Looking up embeddings ---")
    B, T = 2, 5
    token_ids = torch.tensor([[3, 14, 7, 2, 50], [10, 22, 45, 1, 8]])
    token_embeddings = token_emb(token_ids)
    print(f"Input token_ids shape : {token_ids.shape}")
    print(f"Token embeddings shape: {token_embeddings.shape}\n  (B={B}, T={T}, C={config.n_embd})")
    print(f"\nFirst token's embedding (first 8 values): {token_embeddings[0, 0, :8].tolist()}")

    print("\n--- 3. Positional embeddings ---")
    pos_emb = nn.Embedding(config.block_size, config.n_embd)
    positions = torch.arange(T)
    position_embeddings = pos_emb(positions)
    print(f"Position indices: {positions.tolist()}\nPosition embeddings shape: {position_embeddings.shape}")

    print("\n--- 4. Combining token + position embeddings ---")
    x = token_embeddings + position_embeddings
    print(f"Final x shape: {x.shape}\n  (B={B}, T={T}, C={config.n_embd})")
    print(f"\nThis tensor x is the input to the transformer blocks.\nEach of the {B*T} slots has {config.n_embd} numbers describing it.")

    print("\n--- Summary ---")
    tok_p, pos_p = config.vocab_size * config.n_embd, config.block_size * config.n_embd
    print(f"Token embedding parameters  : {config.vocab_size} x {config.n_embd} = {tok_p:,}")
    print(f"Position embedding parameters: {config.block_size} x {config.n_embd} = {pos_p:,}")
    print(f"Total embedding parameters   : {tok_p + pos_p:,}\n\nEmbeddings done! Ready for Chapter 6.")
