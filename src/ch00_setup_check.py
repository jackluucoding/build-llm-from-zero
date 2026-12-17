"""Verify Python, PyTorch, and dataset setup before starting Chapter 2 (Chapter 1)."""
from pathlib import Path
import sys


def check(label, fn):
    try:
        res = fn()
        print(f"[OK] {label}" + (f": {res}" if res else ""))
        return True
    except Exception as e:
        print(f"[FAIL] {label}: {e}")
        return False


def check_python():
    v = sys.version_info
    if (v.major, v.minor) < (3, 10):
        raise RuntimeError(f"Python 3.10+ required, found {v.major}.{v.minor}")
    return f"{v.major}.{v.minor}.{v.micro}"


def check_torch():
    import torch
    assert torch.tensor([1.0, 2.0, 3.0]).sum().item() == 6.0
    return torch.__version__


def check_dataset():
    p = Path(__file__).resolve().parent / "data" / "shakespeare.txt"
    if not p.exists():
        p = Path("src/data/shakespeare.txt")
    if not p.exists():
        raise FileNotFoundError("shakespeare.txt missing. Run: python src/utils/download_data.py")
    return f"{len(p.read_text(encoding='utf-8')):,} characters"


def check_tensor_math():
    import torch
    assert (torch.randn(3, 4) @ torch.randn(4, 5)).shape == (3, 5)


if __name__ == "__main__":
    print("Chapter 1: Checking your environment...\n")
    ok = all([
        check("Python", check_python),
        check("PyTorch", check_torch),
        check("NumPy", lambda: __import__("numpy").__version__),
        check("Requests", lambda: __import__("requests").__version__),
        check("Shakespeare dataset found", check_dataset),
        check("Quick tensor test passed", check_tensor_math),
    ])
    print("\nAll checks passed! You are ready to start Chapter 2." if ok else "\nSome checks failed. See Chapter 1.")
