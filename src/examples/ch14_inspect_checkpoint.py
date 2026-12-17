"""Inspect the dictionary keys stored inside checkpoints/model.pt (Chapter 14)."""
from pathlib import Path
import torch

checkpoint_path = Path(__file__).resolve().parents[2] / "checkpoints" / "model.pt"
checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
print("Keys in checkpoint:", list(checkpoint.keys()))
print("Training step:", checkpoint.get("step"))
