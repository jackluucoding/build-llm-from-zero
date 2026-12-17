"""Plot how temperature reshapes a softmax probability distribution (Chapter 16)."""
import matplotlib.pyplot as plt
import numpy as np

logits = np.array([2.5, 1.8, 0.5, -1.0, -2.5])
labels = ["A", "B", "C", "D", "E"]
fig, axes = plt.subplots(1, 3, figsize=(6.5, 3.5), dpi=300)
fig.patch.set_facecolor("white")

for ax, T in zip(axes, [0.5, 1.0, 2.0]):
    exp_l = np.exp(logits / T - np.max(logits / T))
    ax.bar(labels, exp_l / np.sum(exp_l), color="#00695C")
    ax.set_ylim(0, 1.0)
    ax.set_title(f"T = {T}")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

plt.tight_layout()
plt.savefig("ch16_temperature.png")
print("Saved chart: ch16_temperature.png")
