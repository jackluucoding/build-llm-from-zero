"""Compare deterministic greedy decoding against stochastic sampling (Chapter 15)."""
from pathlib import Path
import sys
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils import load_trained_gpt, load_vocab


def generate_greedy(model, prompt, encode, decode, cfg, max_new_tokens=200):
    ids = torch.tensor([encode(prompt)], dtype=torch.long)
    for _ in range(max_new_tokens):
        ctx     = ids[:, -cfg.block_size:]
        logits  = model(ctx)
        next_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        ids     = torch.cat([ids, next_id], dim=1)
    return decode(ids[0].tolist())


def generate_sample(model, prompt, encode, decode, cfg, max_new_tokens=200):
    ids = torch.tensor([encode(prompt)], dtype=torch.long)
    for _ in range(max_new_tokens):
        ctx    = ids[:, -cfg.block_size:]
        logits = model(ctx)
        probs  = F.softmax(logits[:, -1, :], dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        ids = torch.cat([ids, next_id], dim=1)
    return decode(ids[0].tolist())


if __name__ == "__main__":
    torch.manual_seed(42)
    print("Chapter 15: Greedy Decoding vs Sampling\n")
    _, _, _, encode, decode = load_vocab()
    model, cfg, ckpt = load_trained_gpt("model.pt")
    print(f"\nModel loaded: trained for {ckpt['step']} steps, val loss = {ckpt['val_loss']:.4f}")

    prompt = "ROMEO:\n"
    print(f"\nPrompt: {repr(prompt)}\nGenerating 200 characters each...\n")
    with torch.no_grad():
        greedy_text = generate_greedy(model, prompt, encode, decode, cfg, max_new_tokens=200)
        sample_text = generate_sample(model, prompt, encode, decode, cfg, max_new_tokens=200)

    print(f"--- GREEDY (always picks highest-score token) ---\n{greedy_text}")
    print(f"\n--- SAMPLING (picks randomly from distribution) ---\n{sample_text}")
    print("\n--- Observations ---\nGreedy tends to be more repetitive.")
    print("Sampling is more varied but can make unexpected choices.\nFor better output, see Chapter 16 (temperature and top-k).")
