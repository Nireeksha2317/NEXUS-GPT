
import numpy as np

# Training data
# We want the neuron to learn: y = 2x

inputs = np.array([1, 2, 3, 4], dtype=float)
actual_outputs = np.array([2, 4, 6, 8], dtype=float)

# Initialize parameters
weight = 0.0
bias = 0.0

# Learning configuration
learning_rate = 0.01
epochs = 1000

print("========== NEXUS GPT TRAINING ==========")

for epoch in range(epochs):

    # Step 1: Forward propagation
    predictions = weight * inputs + bias

    # Step 2: Calculate loss
    loss = np.mean((predictions - actual_outputs) ** 2)

    # Step 3: Calculate gradients
    weight_gradient = np.mean(
        2 * (predictions - actual_outputs) * inputs
    )

    bias_gradient = np.mean(
        2 * (predictions - actual_outputs)
    )

    # Step 4: Update parameters
    weight = weight - learning_rate * weight_gradient
    bias = bias - learning_rate * bias_gradient

    if epoch % 100 == 0:
        print(
            f"Epoch: {epoch}, "
            f"Loss: {loss:.6f}, "
            f"Weight: {weight:.4f}, "
            f"Bias: {bias:.4f}"
        )

print("\n========== TRAINING COMPLETED ==========")

print("Final Weight:", weight)
print("Final Bias:", bias)

# Test the trained model
test_input = 5
prediction = weight * test_input + bias

print("Input:", test_input)
print("Predicted Output:", prediction)
print("Expected Output:", 10)
