"""Demonstrate how a sliding window extracts overlapping (input, target) pairs (Chapter 12)."""
import torch

data = torch.tensor([10, 20, 30, 40, 50, 60, 70])
block_size = 3
print(f"Data: {data.tolist()}\nBlock size: {block_size}\n")

for i in range(len(data) - block_size):
    x = data[i : i + block_size]
    y = data[i + 1 : i + block_size + 1]
    print(f"Example {i + 1}:\n  Input  : {x.tolist()}\n  Target : {y.tolist()}")
