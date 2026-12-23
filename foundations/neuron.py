
import numpy as np


class Neuron:

    def __init__(self, weights, bias):
        self.weights = np.array(weights, dtype=float)
        self.bias = float(bias)

    def sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    def forward(self, inputs):

        inputs = np.array(inputs, dtype=float)

        weighted_sum = np.dot(inputs, self.weights) + self.bias

        output = self.sigmoid(weighted_sum)

        return weighted_sum, output


neuron = Neuron(
    weights=[0.2, -0.1, 0.4],
    bias=0.1
)

inputs = [0.5, 0.8, 0.2]

z, result = neuron.forward(inputs)

print("========== NEXUS GPT ==========")
print("Inputs:", inputs)
print("Weighted Sum:", z)
print("Neuron Output:", result)
