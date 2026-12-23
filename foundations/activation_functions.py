
import torch
import torch.nn as nn

print("========== NEXUS GPT: ACTIVATION FUNCTIONS ==========")

# Input values
x = torch.tensor([
    -3.0,
    -2.0,
    -1.0,
    0.0,
    1.0,
    2.0,
    3.0
])

# Create activation functions
relu = nn.ReLU()
gelu = nn.GELU()

# Apply activations
relu_output = relu(x)
gelu_output = gelu(x)

print("\nOriginal input:")
print(x)

print("\nReLU output:")
print(relu_output)

print("\nGELU output:")
print(gelu_output)

print("\n========== COMPARISON ==========")

for i in range(len(x)):

    print(
        f"Input: {x[i].item():5.1f} | "
        f"ReLU: {relu_output[i].item():8.4f} | "
        f"GELU: {gelu_output[i].item():8.4f}"
    )
