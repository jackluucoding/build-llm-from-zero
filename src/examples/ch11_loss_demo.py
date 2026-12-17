"""Compare cross-entropy loss across blind, confident-right, and confident-wrong guesses (Chapter 11)."""
import torch
import torch.nn.functional as F

target = torch.tensor([0])
scenarios = [
    ("Scenario 1: Guessing blindly (50% / 50%)", [[0.0, 0.0]]),
    ("\nScenario 2: Confident and right (88% for 'A')", [[2.0, 0.0]]),
    ("\nScenario 3: Confident and wrong (88% for 'B')", [[0.0, 2.0]]),
]
logits_right = torch.tensor([[2.0, 0.0]])

for title, raw in scenarios:
    logits = logits_right if "Confident and right" in title else torch.tensor(raw)
    print(f"{title}\nLoss: {F.cross_entropy(logits, target).item():.4f}")
