"""Train the GPT model with Adam and cross-entropy gradient descent (Chapter 13)."""
import os
from pathlib import Path
import sys
import time
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.config import GPTConfig, TrainConfig
from src.ch09_gpt_model import GPT
from src.ch11_dataloader import train_dataset, val_dataset

gpt_cfg, train_cfg = GPTConfig(), TrainConfig()


@torch.no_grad()
def estimate_val_loss(model, val_loader, device="cpu"):
    model.eval()
    it = iter(val_loader)
    losses = [
        F.cross_entropy(model(x.to(device)).view(-1, gpt_cfg.vocab_size), y.to(device).view(-1)).item()
        for x, y in (next(it) for _ in range(min(50, len(val_loader))))
    ]
    model.train()
    return sum(losses) / len(losses)


def get_batch(loader, loader_iter, device="cpu"):
    try:
        x, y = next(loader_iter)
    except StopIteration:
        loader_iter = iter(loader)
        x, y = next(loader_iter)
    return x.to(device), y.to(device), loader_iter


if __name__ == "__main__":
    print("Chapter 13: The Training Loop\n")
    torch.manual_seed(42)
    device = "cpu"
    steps = int(os.environ.get("LLM_BOOK_STEPS", train_cfg.max_iters))
    eval_every = int(os.environ.get("LLM_BOOK_EVAL_INTERVAL", train_cfg.eval_interval))

    model = GPT(gpt_cfg).to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Training on     : {device}\nSteps           : {steps:,}")
    print(f"Batch size      : {train_cfg.batch_size}\nBlock size      : {gpt_cfg.block_size}")

    optimizer = torch.optim.Adam(model.parameters(), lr=train_cfg.learning_rate)
    train_loader = DataLoader(train_dataset, batch_size=train_cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=train_cfg.batch_size, shuffle=False)
    train_iter = iter(train_loader)

    print(f"\nStarting training... (eval every {eval_every} steps)")
    start_time, train_losses, val_loss = time.time(), [], float("inf")

    for step in range(1, steps + 1):
        x, y, train_iter = get_batch(train_loader, train_iter, device)
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, gpt_cfg.vocab_size), y.view(-1))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        train_losses.append(loss.item())

        if step % eval_every == 0 or step == 1:
            val_loss = estimate_val_loss(model, val_loader, device)
            rec = train_losses[-eval_every:]
            elapsed = time.time() - start_time
            eta = (elapsed / step) * (steps - step)
            print(f"step {step:5d}/{steps} | train loss: {sum(rec)/len(rec):.4f} | "
                  f"val loss: {val_loss:.4f} | elapsed: {elapsed:.0f}s | ETA: {eta:.0f}s")

    os.makedirs(train_cfg.checkpoint_dir, exist_ok=True)
    ckpt_path = os.path.join(train_cfg.checkpoint_dir, "model.pt")
    torch.save({"model_state": model.state_dict(), "gpt_cfg": gpt_cfg, "step": steps, "val_loss": val_loss}, ckpt_path)
    print(f"\nTraining complete! Total time: {time.time() - start_time:.0f}s\nCheckpoint saved to: {ckpt_path}")
    print("Ready for Chapter 14 (checkpointing) and Chapter 15 (generation)!")
