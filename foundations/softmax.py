import torch
import torch.nn as nn


print("========== NEXUS GPT: SOFTMAX ==========")

# Example logits
logits = torch.tensor([2.0, 1.0, 0.1])

print("\nOriginal logits:")
print(logits)

# Create Softmax
softmax = nn.Softmax(dim=-1)

# Convert logits into probabilities
probabilities = softmax(logits)

print("\nProbabilities:")
print(probabilities)

print("\nProbability sum:")
print(probabilities.sum())

# Find the most probable token
predicted_token = torch.argmax(probabilities)

print("\nPredicted token index:")
print(predicted_token.item())

print("\nSoftmax completed successfully!")