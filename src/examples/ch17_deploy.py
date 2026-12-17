"""Load the saved checkpoint and continue a user prompt (Chapter 17)."""
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils import load_trained_gpt, load_vocab
from src.ch15_generate_sampling import generate

torch.manual_seed(42)
_, _, _, encode_fn, decode_fn = load_vocab()
model, cfg, _ = load_trained_gpt("model_final.pt", fallback="model.pt")

prompt = "USER: What is the news?\n"
print(f"--- Prompt: {repr(prompt)} ---")
print(generate(model, prompt, encode_fn, decode_fn, cfg, max_new_tokens=100, temperature=0.8, top_k=40))
