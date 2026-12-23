import numpy as np
import torch

print("========== NEXUS GPT ENVIRONMENT ==========")

print("NumPy Version:", np.__version__)
print("PyTorch Version:", torch.__version__)

print("CUDA Available:", torch.cuda.is_available())

# Create a sample tensor
x = torch.tensor([1.0, 2.0, 3.0])

print("Sample Tensor:", x)
print("Tensor Sum:", torch.sum(x).item())

print("\nEnvironment setup successful!")