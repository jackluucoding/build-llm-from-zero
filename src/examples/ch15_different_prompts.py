"""Sample text continuations from two different speaker prompts (Chapter 15)."""
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils import load_trained_gpt, load_vocab
from src.ch14_generate_greedy import generate_sample

torch.manual_seed(42)
_, _, _, encode_fn, decode_fn = load_vocab()
model, cfg, _ = load_trained_gpt("model.pt")

print("--- Prompt: 'KING:\\n' ---")
print(generate_sample(model, "KING:\n", encode_fn, decode_fn, cfg, 50))
print("\n--- Prompt: 'JULIET:\\n' ---")
print(generate_sample(model, "JULIET:\n", encode_fn, decode_fn, cfg, 50))
