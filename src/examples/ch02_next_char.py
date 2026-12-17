"""Count the five most frequent characters following 'the ' in Tiny Shakespeare (Chapter 2)."""
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils import load_text

text = load_text()
prefix = "the "
counts = Counter(
    text[i + len(prefix)]
    for i in range(len(text) - len(prefix))
    if text[i : i + len(prefix)].lower() == prefix
)

print(f"What follows '{prefix}' in Shakespeare?")
for char, count in counts.most_common(5):
    shown = repr(char) if char in (" ", "\n") else char
    print(f"'{shown}': {count} times")
