"""Verify or download Tiny Shakespeare against its SHA-256 fingerprint (Chapter 1)."""
import hashlib
from pathlib import Path
import requests

DATA_URL = "https://raw.githubusercontent.com/jackluucoding/build-llm-from-zero/main/src/data/shakespeare.txt"
SHA256 = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "shakespeare.txt"
ROOT = DATA_PATH.parents[2]


def fingerprint(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def download_shakespeare() -> Path:
    rel = DATA_PATH.relative_to(ROOT).as_posix()
    if DATA_PATH.exists() and fingerprint(DATA_PATH) == SHA256:
        print(f"Dataset ready: {rel} ({DATA_PATH.stat().st_size // 1024} KB)")
        return DATA_PATH
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"Fetching the dataset...\n  Source : {DATA_URL}\n  Saving : {rel}")
    resp = requests.get(DATA_URL, timeout=60)
    resp.raise_for_status()
    DATA_PATH.write_bytes(resp.content)
    if fingerprint(DATA_PATH) != SHA256:
        raise SystemExit("Downloaded file does not match expected SHA-256 fingerprint.")
    print(f"  Done! ({DATA_PATH.stat().st_size // 1024} KB)")
    return DATA_PATH


if __name__ == "__main__":
    text = download_shakespeare().read_text(encoding="utf-8")
    print(f"\nDataset statistics:\n  Total characters : {len(text):,}\n  Unique characters: {len(set(text))}")
    print(f"\nFirst 200 characters:\n{'-' * 40}\n{text[:200]}\n{'-' * 40}")
