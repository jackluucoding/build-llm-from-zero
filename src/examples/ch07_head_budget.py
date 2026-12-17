"""Verify that splitting 128 channels across 4 heads adds zero QKV parameters (Chapter 7)."""
C, n_heads = 128, 4
head_size = C // n_heads
four_heads = n_heads * 3 * C * head_size
one_head = 3 * C * C

print(f"{n_heads} heads of {head_size}: {four_heads:,} numbers")
print(f"1 head of {C}  : {one_head:,} numbers")
print(f"Same budget: {four_heads == one_head}")
