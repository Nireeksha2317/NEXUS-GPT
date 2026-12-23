
import torch
import torch.nn as nn

print("========== NEXUS GPT: LAYER NORMALIZATION ==========")

# Create input with two tokens and four features each
x = torch.tensor([
    [100.0, 2.0, 500.0, 1.0],
    [10.0, 20.0, 30.0, 40.0]
])

print("\nOriginal input:")
print(x)

# Create LayerNorm
layer_norm = nn.LayerNorm(normalized_shape=4)

# Apply normalization
normalized = layer_norm(x)

print("\nNormalized output:")
print(normalized)

# Calculate mean and variance for each token
print("\nMean of each token:")
print(normalized.mean(dim=-1))

print("\nVariance of each token:")
print(normalized.var(dim=-1, unbiased=False))

# Count trainable parameters
total_parameters = sum(
    p.numel()
    for p in layer_norm.parameters()
    if p.requires_grad
)

print("\nTrainable parameters:", total_parameters)
