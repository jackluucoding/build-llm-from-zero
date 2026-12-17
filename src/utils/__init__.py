"""Shared helpers that keep chapter scripts short and focused on concepts."""
from pathlib import Path
import torch

SRC_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = SRC_DIR.parent
DATA_PATH = SRC_DIR / "data" / "shakespeare.txt"
CKPT_DIR = ROOT_DIR / "checkpoints"


def load_text() -> str:
    if not DATA_PATH.exists():
        raise SystemExit("shakespeare.txt missing. Run: python src/utils/download_data.py")
    return DATA_PATH.read_text(encoding="utf-8")


def load_vocab(text: str | None = None):
    raw = load_text() if text is None else text
    chars = sorted(set(raw))
    c2i = {c: i for i, c in enumerate(chars)}
    i2c = {i: c for i, c in enumerate(chars)}
    enc = lambda s: [c2i[c] for c in s if c in c2i]
    dec = lambda ids: "".join(i2c[i] for i in ids)
    return chars, c2i, i2c, enc, dec


def load_trained_gpt(filename: str = "model.pt", fallback: str | None = None):
    from src.ch09_gpt_model import GPT
    path = CKPT_DIR / filename
    if not path.exists() and fallback:
        path = CKPT_DIR / fallback
    if not path.exists():
        raise SystemExit(f"Checkpoint not found at {path}. Train first: python src/ch12_train.py")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = GPT(ckpt["gpt_cfg"])
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt["gpt_cfg"], ckpt
