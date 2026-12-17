"""Demonstrate automatic differentiation (autograd) nudging one weight toward a target (Chapter 13)."""
import torch

weight = torch.tensor([2.0], requires_grad=True)
x, target = torch.tensor([3.0]), torch.tensor([12.0])
print(f"Initial weight: {weight.item():.2f}")

for step in range(3):
    output = weight * x
    loss = (output - target) ** 2
    loss.backward()
    print(f"Step {step + 1}: Output={output.item():.2f}, Loss={loss.item():.2f}, Gradient={weight.grad.item():.2f}")
    with torch.no_grad():
        weight -= 0.05 * weight.grad
        weight.grad.zero_()

print(f"Final weight: {weight.item():.2f}")
