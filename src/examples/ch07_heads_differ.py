"""Inspect how the trained model's four attention heads weigh 'JULIET: O Romeo' (Chapter 7)."""
from pathlib import Path
import sys
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils import load_trained_gpt, load_vocab

PROMPT = "JULIET: O Romeo"
_, _, _, encode, _ = load_vocab()
model, _, _ = load_trained_gpt("model.pt")

ids = torch.tensor([encode(PROMPT)])
x = model.blocks[0].ln1(model.token_emb(ids) + model.pos_emb(torch.arange(ids.shape[1])))

print(f'Prompt: "{PROMPT}"\n\nAttention paid by the last character, one row per head:')
print("          " + "".join(f"{c if c != ' ' else '_':>5}" for c in PROMPT))

sharpest = []
for h, head in enumerate(model.blocks[0].attn.heads):
    with torch.no_grad():
        scores = head.query(x) @ head.key(x).transpose(-2, -1) * head.head_size ** -0.5
        weights = F.softmax(scores, dim=-1)[0, -1]
    print(f"  head {h}: " + "".join(f"{w:5.2f}" for w in weights.tolist()))
    sharpest.append(f"{h}->'{PROMPT[weights.argmax()]}' ({weights.max():.2f})")

print("\nSharpest focus per head: " + "  ".join(sharpest))
