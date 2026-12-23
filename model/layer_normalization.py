
import torch
import torch.nn as nn


class LayerNormalization(nn.Module):

    def __init__(self, embedding_dim, epsilon=1e-5):

        super().__init__()

        self.epsilon = epsilon

        # Learnable scale parameter
        self.gamma = nn.Parameter(
            torch.ones(embedding_dim)
        )

        # Learnable shift parameter
        self.beta = nn.Parameter(
            torch.zeros(embedding_dim)
        )

    def forward(self, x):

        # Calculate mean across feature dimensions
        mean = x.mean(dim=-1, keepdim=True)

        # Calculate variance
        variance = x.var(
            dim=-1,
            keepdim=True,
            unbiased=False
        )

        # Normalize input
        normalized = (
            x - mean
        ) / torch.sqrt(variance + self.epsilon)

        # Apply learnable scale and shift
        output = self.gamma * normalized + self.beta

        return output


if __name__ == "__main__":

    print("========== NEXUS GPT: CUSTOM LAYER NORMALIZATION ==========")

    embedding_dim = 4

    x = torch.tensor([
        [100.0, 2.0, 500.0, 1.0],
        [10.0, 20.0, 30.0, 40.0]
    ])

    print("\nOriginal input:")
    print(x)

    # Create custom LayerNorm
    layer_norm = LayerNormalization(embedding_dim)

    # Forward pass
    output = layer_norm(x)

    print("\nCustom LayerNorm output:")
    print(output)

    print("\nMean:")
    print(output.mean(dim=-1))

    print("\nVariance:")
    print(output.var(dim=-1, unbiased=False))

    print("\nTrainable parameters:",
          sum(p.numel() for p in layer_norm.parameters()))

    print("\nCustom LayerNorm completed successfully!")
