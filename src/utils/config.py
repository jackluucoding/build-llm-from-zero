"""Central hyperparameters for the model and training loop (used across chapters)."""
from dataclasses import dataclass


@dataclass
class GPTConfig:
    vocab_size: int = 65
    block_size: int = 128
    n_embd: int = 128
    n_heads: int = 4
    n_layers: int = 4
    dropout: float = 0.1


@dataclass
class TrainConfig:
    batch_size: int = 32
    learning_rate: float = 3e-4
    max_iters: int = 3000
    eval_interval: int = 300
    checkpoint_dir: str = "checkpoints"
    val_split: float = 0.1


gpt_config = GPTConfig()
train_config = TrainConfig()

if __name__ == "__main__":
    print("=== GPT Model Config ===")
    for k, v in gpt_config.__dict__.items():
        print(f"  {k}: {v}")
    print("\n=== Training Config ===")
    for k, v in train_config.__dict__.items():
        print(f"  {k}: {v}")
    assert gpt_config.n_embd % gpt_config.n_heads == 0
    head_size = gpt_config.n_embd // gpt_config.n_heads
    print(f"\nhead_size = {gpt_config.n_embd} / {gpt_config.n_heads} = {head_size} (OK)")
