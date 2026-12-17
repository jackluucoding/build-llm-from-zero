"""Compute causal cross-entropy loss on shifted targets and sample autoregressively (Chapter 11)."""
from pathlib import Path
import sys
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.config import GPTConfig
from src.ch09_gpt_model import GPT

config = GPTConfig()


def generate(model, start_ids, max_new_tokens):
    model.eval()
    context = start_ids.clone()
    for _ in range(max_new_tokens):
        logits = model(context[:, -config.block_size:])
        probs = F.softmax(logits[:, -1, :], dim=-1)
        context = torch.cat([context, torch.multinomial(probs, num_samples=1)], dim=1)
    return context


if __name__ == "__main__":
    torch.manual_seed(42)
    print("Chapter 11: Causal Language Modeling and Generation\n")

    print("--- 1. Constructing input/target pairs ---")
    example_ids = torch.tensor([20, 17, 30, 30, 33, 1, 35, 53, 56, 30])
    x = example_ids[:-1]
    y = example_ids[1:]
    print(f"Sequence: {example_ids.tolist()}\nInput  x: {x.tolist()}\nTarget y: {y.tolist()}")
    print("At each position i, x[i] predicts y[i].")

    print("\n--- 2. Computing cross-entropy loss ---")
    model = GPT(config)
    B, T_len = 4, 20
    token_ids = torch.randint(0, config.vocab_size, (B, T_len))
    targets = torch.randint(0, config.vocab_size, (B, T_len))
    logits = model(token_ids)
    loss = F.cross_entropy(
        logits.view(B * T_len, config.vocab_size),
        targets.view(B * T_len)
    )
    print(f"Logits shape : {logits.shape}\nTargets shape: {targets.shape}")
    print(f"Loss (random model): {loss.item():.4f}")
    print(f"Expected loss for random: {torch.log(torch.tensor(config.vocab_size)):.4f}")

    print("\n--- 3. Text generation ---\nWe extend a starting sequence one token at a time.")
    output_ids = generate(model, torch.zeros((1, 1), dtype=torch.long), max_new_tokens=50)
    print(f"\nGenerated IDs (first 10): {output_ids[0, :10].tolist()}\nOutput shape: {output_ids.shape}")
    print("After training (Chapter 13), this will produce real text!\n\nCausal LM done! Ready for Chapter 12.")
