
import numpy as np

# =====================================
# NEXUS GPT - BACKPROPAGATION
# =====================================

# Input data
x1 = 1.0
x2 = 2.0

# Expected output
target = 1.0

# Initialize weights and biases
w1 = 0.1
w2 = 0.2
b1 = 0.0

w3 = 0.3
b2 = 0.0

learning_rate = 0.5

# =====================================
# STEP 1: FORWARD PROPAGATION
# =====================================

# Hidden neuron
z1 = x1 * w1 + x2 * w2 + b1

# Sigmoid activation
h = 1 / (1 + np.exp(-z1))

# Output neuron (linear activation)
prediction = h * w3 + b2

# Calculate loss
loss = 0.5 * (prediction - target) ** 2

print("========== FORWARD PASS ==========")
print("Hidden output:", h)
print("Prediction:", prediction)
print("Target:", target)
print("Loss:", loss)


# =====================================
# STEP 2: BACKPROPAGATION
# =====================================

# Output layer gradients
dL_dprediction = prediction - target

dL_dw3 = dL_dprediction * h
dL_db2 = dL_dprediction

# Propagate error to hidden layer
dL_dh = dL_dprediction * w3

# Derivative of sigmoid
dh_dz1 = h * (1 - h)

dL_dz1 = dL_dh * dh_dz1

# Hidden layer gradients
dL_dw1 = dL_dz1 * x1
dL_dw2 = dL_dz1 * x2
dL_db1 = dL_dz1

print("\n========== GRADIENTS ==========")
print("Gradient w1:", dL_dw1)
print("Gradient w2:", dL_dw2)
print("Gradient b1:", dL_db1)
print("Gradient w3:", dL_dw3)
print("Gradient b2:", dL_db2)


# =====================================
# STEP 3: UPDATE PARAMETERS
# =====================================

w1 = w1 - learning_rate * dL_dw1
w2 = w2 - learning_rate * dL_dw2
b1 = b1 - learning_rate * dL_db1

w3 = w3 - learning_rate * dL_dw3
b2 = b2 - learning_rate * dL_db2

print("\n========== UPDATED PARAMETERS ==========")
print("Updated w1:", w1)
print("Updated w2:", w2)
print("Updated b1:", b1)
print("Updated w3:", w3)
print("Updated b2:", b2)
