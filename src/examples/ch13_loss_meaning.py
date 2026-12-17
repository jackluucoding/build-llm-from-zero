"""Convert cross-entropy loss values back into probability on the right character (Chapter 13)."""
import math

VOCAB = 65
for name, loss in [("random guessing", math.log(VOCAB)), ("step 1", 4.3280), ("step 300", 2.7016), ("step 3000", 1.7357)]:
    prob = math.exp(-loss)
    print(f"{name:<16} loss {loss:.2f} -> {prob:6.1%} on the right character")
