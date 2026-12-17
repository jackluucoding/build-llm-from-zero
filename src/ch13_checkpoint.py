"""Save and restore a trained GPT model checkpoint in evaluation mode (Chapter 14)."""
import os
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.config import GPTConfig
from src.ch09_gpt_model import GPT

CHECKPOINT_PATH = "checkpoints/model.pt"

if __name__ == "__main__":
    torch.manual_seed(42)
    print("Chapter 14: Saving and Loading Checkpoints\n\n--- 1. Check if a checkpoint exists ---")
    if not os.path.exists(CHECKPOINT_PATH):
        cfg = GPTConfig()
        os.makedirs("checkpoints", exist_ok=True)
        torch.save({"model_state": GPT(cfg).state_dict(), "gpt_cfg": cfg, "step": 0, "val_loss": float("inf")}, CHECKPOINT_PATH)

    print(f"\n--- 2. Load the checkpoint ---\nLoading checkpoint from: {CHECKPOINT_PATH}")
    checkpoint = torch.load(
        CHECKPOINT_PATH, map_location="cpu", weights_only=False
    )
    step     = checkpoint["step"]
    val_loss = checkpoint["val_loss"]
    cfg      = checkpoint["gpt_cfg"]
    print(f"  Trained for  : {step} steps\n  Val loss     : {val_loss:.4f}")
    print(f"  Model config : {cfg.n_layers} layers, {cfg.n_embd} embd, {cfg.n_heads} heads")

    print("\n--- 3. Rebuild the model from the checkpoint ---")
    model = GPT(cfg)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    print(f"\nModel rebuilt successfully: {sum(p.numel() for p in model.parameters()):,} parameters loaded")

    print("\n--- 4. Verify the model works ---")
    dummy_ids = torch.zeros((1, 10), dtype=torch.long)
    with torch.no_grad():
        logits = model(dummy_ids)
    print(f"Input shape : {dummy_ids.shape}\nOutput shape: {logits.shape}   (looks good!)")

    print("\n--- 5. Show checkpoint file size ---")
    print(f"\nCheckpoint file size: {os.path.getsize(CHECKPOINT_PATH) / (1024 * 1024):.2f} MB\n(Small enough to share by email!)")
    print("\nCheckpointing done! Ready for Chapter 15.")
