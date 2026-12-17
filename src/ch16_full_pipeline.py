"""Compose all modules into one end-to-end training and generation pipeline (Chapter 17)."""
import os
from pathlib import Path
import sys
import time
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils import load_vocab
from src.utils.config import GPTConfig, TrainConfig
from src.utils.download_data import download_shakespeare
from src.ch09_gpt_model import GPT
from src.ch11_dataloader import TextDataset
from src.ch12_train import estimate_val_loss, get_batch
from src.ch15_generate_sampling import generate

gpt_cfg, train_cfg = GPTConfig(), TrainConfig()
CKPT_PATH = os.path.join(train_cfg.checkpoint_dir, "model_final.pt")

if __name__ == "__main__":
    print("Chapter 17: Building an LLM from Zero -- Full Pipeline\n")
    torch.manual_seed(42)
    steps = int(os.environ.get("LLM_BOOK_STEPS", train_cfg.max_iters))
    eval_every = int(os.environ.get("LLM_BOOK_EVAL_INTERVAL", train_cfg.eval_interval))

    print("[1/7] Downloading dataset...")
    text = download_shakespeare().read_text(encoding="utf-8")

    print("\n[2/7] Tokenizing...")
    chars, _, _, encode, decode = load_vocab(text)
    data = torch.tensor(encode(text), dtype=torch.long)
    split = int(0.9 * len(data))
    train_data, val_data = data[:split], data[split:]
    print(f"      {len(data):,} tokens, vocab={len(chars)}, train={len(train_data):,}, val={len(val_data):,}")

    print("\n[3/7] Creating DataLoaders...")
    train_loader = DataLoader(TextDataset(train_data, gpt_cfg.block_size), batch_size=train_cfg.batch_size, shuffle=True)
    val_loader = DataLoader(TextDataset(val_data, gpt_cfg.block_size), batch_size=train_cfg.batch_size, shuffle=False)
    train_iter = iter(train_loader)
    print(f"      {len(train_loader):,} train batches, {len(val_loader):,} val batches")

    print("\n[4/7] Building model...")
    model = GPT(gpt_cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=train_cfg.learning_rate)
    print(f"      {sum(p.numel() for p in model.parameters()):,} parameters")

    print(f"\n[5/7] Training for {steps} steps...\n      Logging every {eval_every} steps\n")
    start, recent_losses, val_loss = time.time(), [], float("inf")
    for step in range(1, steps + 1):
        x, y, train_iter = get_batch(train_loader, train_iter)
        loss = F.cross_entropy(model(x).view(-1, len(chars)), y.view(-1))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        recent_losses.append(loss.item())
        if step % eval_every == 0 or step == 1:
            val_loss = estimate_val_loss(model, val_loader)
            rec = recent_losses[-eval_every:]
            elapsed = time.time() - start
            print(f"step {step:5d} | train: {sum(rec)/len(rec):.4f} | val: {val_loss:.4f} | "
                  f"elapsed: {elapsed:.0f}s | ETA: {(elapsed / step) * (steps - step):.0f}s")
    print(f"      Training done in {time.time() - start:.0f}s")

    print("\n[6/7] Saving checkpoint...")
    os.makedirs(train_cfg.checkpoint_dir, exist_ok=True)
    torch.save({"model_state": model.state_dict(), "gpt_cfg": gpt_cfg, "step": steps, "val_loss": val_loss}, CKPT_PATH)
    print(f"      Saved to: {CKPT_PATH}\n\n[7/7] Generating text...\n")
    model.eval()
    print("GENERATED TEXT (temperature=0.8, top_k=40):\n")
    with torch.no_grad():
        print(generate(model, "ROMEO:\n", encode, decode, gpt_cfg, max_new_tokens=400, temperature=0.8, top_k=40))
    print("\nCongratulations! You just built and trained an LLM from zero.")
