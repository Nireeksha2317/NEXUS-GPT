
import torch

# Create trainable parameter
weight = torch.tensor(2.0, requires_grad=True)

# Input and target
x = torch.tensor(3.0)
target = torch.tensor(10.0)

# Create optimizer
optimizer = torch.optim.SGD([weight], lr=0.01)

print("========== NEXUS GPT OPTIMIZER ==========")

for epoch in range(10):

    # Forward propagation
    prediction = weight * x

    # Calculate loss
    loss = (prediction - target) ** 2

    # Clear previous gradients
    optimizer.zero_grad()

    # Backpropagation
    loss.backward()

    # Update weight
    optimizer.step()

    print(
        f"Epoch: {epoch}, "
        f"Loss: {loss.item():.4f}, "
        f"Weight: {weight.item():.4f}"
    )

print("\nTraining completed!")
