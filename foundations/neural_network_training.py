
import numpy as np

# =====================================
# NEXUS GPT - NEURAL NETWORK TRAINING
# =====================================

# Training data
x1 = 1.0
x2 = 2.0
target = 1.0

# Initialize parameters
w1 = 0.1
w2 = 0.2
b1 = 0.0

w3 = 0.3
b2 = 0.0

learning_rate = 0.5
epochs = 1000

print("========== NEXUS GPT TRAINING ==========")

for epoch in range(epochs):

    # 1. FORWARD PROPAGATION

    z1 = x1 * w1 + x2 * w2 + b1

    h = 1 / (1 + np.exp(-z1))

    prediction = h * w3 + b2

    # 2. LOSS CALCULATION

    loss = 0.5 * (prediction - target) ** 2

    # 3. BACKPROPAGATION

    dL_dprediction = prediction - target

    dL_dw3 = dL_dprediction * h
    dL_db2 = dL_dprediction

    dL_dh = dL_dprediction * w3

    dh_dz1 = h * (1 - h)

    dL_dz1 = dL_dh * dh_dz1

    dL_dw1 = dL_dz1 * x1
    dL_dw2 = dL_dz1 * x2
    dL_db1 = dL_dz1

    # 4. UPDATE PARAMETERS

    w1 -= learning_rate * dL_dw1
    w2 -= learning_rate * dL_dw2
    b1 -= learning_rate * dL_db1

    w3 -= learning_rate * dL_dw3
    b2 -= learning_rate * dL_db2

    # 5. DISPLAY TRAINING PROGRESS

    if epoch % 100 == 0:
        print(
            f"Epoch: {epoch}, "
            f"Loss: {loss:.6f}, "
            f"Prediction: {prediction:.6f}"
        )

print("\n========== TRAINING COMPLETED ==========")

# Final prediction
z1 = x1 * w1 + x2 * w2 + b1
h = 1 / (1 + np.exp(-z1))
prediction = h * w3 + b2

final_loss = 0.5 * (prediction - target) ** 2

print("Final Prediction:", prediction)
print("Expected Output:", target)
print("Final Loss:", final_loss)
