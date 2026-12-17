"""Build a character-level vocabulary, encoder, decoder, and train/val split (Chapter 4)."""
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils import load_text


def build_vocab(text):
    chars = sorted(set(text))
    char_to_id = {ch: i for i, ch in enumerate(chars)}
    id_to_char = {i: ch for i, ch in enumerate(chars)}
    return chars, char_to_id, id_to_char


def encode(text, char_to_id):
    return [char_to_id[ch] for ch in text]


def decode(ids, id_to_char):
    return "".join([id_to_char[i] for i in ids])


if __name__ == "__main__":
    print("Chapter 4: Tokenization\n")
    text = load_text()
    print(f"Loaded {len(text):,} characters from shakespeare.txt\nFirst 100 chars: {repr(text[:100])}")

    print("\n--- Building the vocabulary ---")
    chars, char_to_id, id_to_char = build_vocab(text)
    print(f"Unique characters ({len(chars)} total):\n  " + "".join(chars))

    print("\n--- Testing encode / decode ---")
    sample = "Hello, World!"
    encoded = encode(sample, char_to_id)
    decoded = decode(encoded, id_to_char)
    print(f"Original : {repr(sample)}\nEncoded  : {encoded}\nDecoded  : {repr(decoded)}")
    print(f"Round-trip matches: {sample == decoded}")

    print("\n--- Encoding the full dataset ---")
    data = torch.tensor(encode(text, char_to_id), dtype=torch.long)
    print(f"Full dataset as tensor: shape={data.shape}, dtype={data.dtype}")
    print(f"First 20 token IDs: {data[:20].tolist()}")
    print(f"Decoded back: {repr(decode(data[:20].tolist(), id_to_char))}")

    print("\n--- Splitting into train and validation sets ---")
    split = int(0.9 * len(data))
    train_data, val_data = data[:split], data[split:]
    print(f"Training tokens  : {len(train_data):,}\nValidation tokens: {len(val_data):,}")
    print("\nTokenizer ready! Ready for Chapter 5.")
