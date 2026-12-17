"""Encode short business phrases into integer token IDs (Chapter 4)."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils import load_vocab

_, _, _, encode, _ = load_vocab()
print("Demo: Encoding short business phrases")
phrases = [
    "invoice",
    "URGENT!",
    "Hello."
]
for p in phrases:
    print(f"{repr(p):<15} -> {encode(p)}")
