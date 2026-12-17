"""Slice text with a sliding context window and group examples into batches (Chapter 12)."""
from pathlib import Path
import sys
import torch
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils import load_vocab, load_text
from src.utils.config import GPTConfig, TrainConfig

gpt_cfg, train_cfg = GPTConfig(), TrainConfig()
text = load_text()
chars, char_to_id, id_to_char, _, _ = load_vocab(text)
data = torch.tensor([char_to_id[c] for c in text], dtype=torch.long)
split = int(0.9 * len(data))
train_data, val_data = data[:split], data[split:]


class TextDataset(Dataset):
    def __init__(self, data, block_size):
        self.data = data
        self.block_size = block_size

    def __len__(self):
        return len(self.data) - self.block_size

    def __getitem__(self, idx):
        x = self.data[idx     : idx + self.block_size]
        y = self.data[idx + 1 : idx + self.block_size + 1]
        return x, y


train_dataset = TextDataset(train_data, gpt_cfg.block_size)
val_dataset = TextDataset(val_data, gpt_cfg.block_size)
train_loader = DataLoader(train_dataset, batch_size=train_cfg.batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=train_cfg.batch_size, shuffle=False)

if __name__ == "__main__":
    torch.manual_seed(42)
    print("Chapter 12: Dataset and DataLoader\n")
    print(f"Data loaded: {len(data):,} total tokens\n  Train : {len(train_data):,} tokens\n  Val   : {len(val_data):,} tokens")
    print(f"\nDataset sizes:\n  Train examples: {len(train_dataset):,}\n  Val   examples: {len(val_dataset):,}")
    print(f"\nDataLoader config:\n  Batch size  : {train_cfg.batch_size}\n  Train batches per epoch: {len(train_loader):,}")

    print("\n--- Inspecting one batch ---")
    x_batch, y_batch = next(iter(train_loader))
    print(f"x_batch shape: {x_batch.shape}  (batch_size, block_size)")
    print(f"y_batch shape: {y_batch.shape}  (batch_size, block_size)")
    dec = lambda ids: "".join(id_to_char[i.item()] for i in ids)
    print(f"\nFirst example in batch:\n  x (input)  : {repr(dec(x_batch[0]))[:60]}...")
    print(f"  y (target) : {repr(dec(y_batch[0]))[:60]}...\n  (y is x shifted by 1 character)")
    print("\nDataLoader ready! Ready for Chapter 13.")
