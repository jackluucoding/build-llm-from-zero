"""Show how near-zero temperature (0.1) collapses sampling toward greedy decoding (Chapter 16)."""
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils import load_trained_gpt, load_vocab
from src.ch15_generate_sampling import generate

torch.manual_seed(42)
_, _, _, encode_fn, decode_fn = load_vocab()
model, cfg, _ = load_trained_gpt("model.pt")

prompt = "JULIET:\n"
print(f"--- Prompt: {repr(prompt)} ---\nGenerating with T=0.1...")
output = generate(model, prompt, encode_fn, decode_fn, cfg, max_new_tokens=40, temperature=0.1, top_k=40)
print(output + "...\n")
