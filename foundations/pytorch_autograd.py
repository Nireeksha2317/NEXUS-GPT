
import torch

print("========== NEXUS GPT - AUTOGRAD ==========")

# Create a parameter
weight = torch.tensor(2.0, requires_grad=True)

# Input
x = torch.tensor(3.0)

# Forward propagation
prediction = weight * x

# Expected output
target = torch.tensor(10.0)

# Calculate loss
loss = (prediction - target) ** 2

print("Prediction:", prediction.item())
print("Loss:", loss.item())

# Automatically calculate gradients
loss.backward()

print("Gradient:", weight.grad.item())
