import torch
import torch.nn as nn


print("========== NEXUS GPT: GREEDY DECODING ==========")

# Example logits from a language model
logits = torch.tensor([
    2.0,
    1.0,
    0.1,
    3.0,
    1.5
])

print("\nOriginal logits:")
print(logits)

# Convert logits into probabilities
probabilities = torch.softmax(logits, dim=-1)

print("\nProbabilities:")
print(probabilities)

# Greedy decoding
predicted_token = torch.argmax(probabilities, dim=-1)

print("\nSelected token index:")
print(predicted_token.item())

print("\nSelected token probability:")
print(probabilities[predicted_token].item())

print("\nGreedy decoding completed successfully!")