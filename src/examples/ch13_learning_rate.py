"""Compare three learning rates starting from identical seeded weights (Chapter 13)."""
from pathlib import Path
import sys
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.ch09_gpt_model import GPT
from src.ch11_dataloader import train_dataset
from src.utils.config import GPTConfig, TrainConfig

STEPS = 150
for lr in (3e-3, 3e-4, 3e-5):
    torch.manual_seed(42)
    model = GPT(GPTConfig())
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loader = iter(DataLoader(train_dataset, batch_size=TrainConfig().batch_size, shuffle=True))
    first = last = None
    for _ in range(STEPS):
        x, y = next(loader)
        loss = F.cross_entropy(model(x).view(-1, GPTConfig().vocab_size), y.view(-1))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        first = loss.item() if first is None else first
        last = loss.item()
    print(f"lr={lr:<8g} start {first:.2f}  after {STEPS} steps {last:.2f}")
