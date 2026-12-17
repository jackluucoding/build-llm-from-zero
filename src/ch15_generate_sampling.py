"""Control randomness and tail risk with temperature scaling and top-k sampling (Chapter 16)."""
from pathlib import Path
import sys
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils import load_trained_gpt, load_vocab


def generate(model, prompt, encode, decode, cfg, max_new_tokens=200, temperature=1.0, top_k=None):
    ids = torch.tensor([encode(prompt)], dtype=torch.long)
    for _ in range(max_new_tokens):
        logits = model(ids[:, -cfg.block_size:])[:, -1, :]
        logits = logits / temperature
        if top_k is not None:
            threshold = logits.topk(top_k).values[:, -1, None]
            logits = logits.masked_fill(logits < threshold, float("-inf"))
        probs   = F.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        ids     = torch.cat([ids, next_id], dim=1)
    return decode(ids[0].tolist())


if __name__ == "__main__":
    torch.manual_seed(42)
    print("Chapter 16: Temperature and Top-k Sampling\n")
    _, _, _, encode, decode = load_vocab()
    model, cfg, ckpt = load_trained_gpt("model.pt")
    print(f"Model loaded (trained {ckpt['step']} steps)\n")

    prompt, n_tokens = "JULIET:\n", 150
    print(f"Prompt: {repr(prompt)}\nGenerating {n_tokens} characters each...\n")
    configs = [
        (0.5, 40, "temp=0.5, top_k=40"),
        (0.8, 40, "temp=0.8, top_k=40"),
        (1.0, 40, "temp=1.0, top_k=40"),
        (1.5, 40, "temp=1.5, top_k=40"),
        (1.0, None, "temp=1.0, no top_k"),
    ]
    with torch.no_grad():
        for temp, k, label in configs:
            print("---", label, "---")
            print(generate(model, prompt, encode, decode, cfg, n_tokens, temp, k) + "\n")
    print("--- Sweet spot ---\ntemperature=0.8 to 1.0 and top_k=40 usually gives the best results.")
