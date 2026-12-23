import torch
import torch.nn as nn


class ResidualConnection(nn.Module):

    def __init__(self, embedding_dim):
        super().__init__()

        self.linear = nn.Linear(
            embedding_dim,
            embedding_dim
        )

    def forward(self, x):

        # Pass input through the layer
        sublayer_output = self.linear(x)

        # Add original input
        output = x + sublayer_output

        return output


if __name__ == "__main__":

    print("========== NEXUS GPT: RESIDUAL CONNECTION ==========")

    embedding_dim = 4

    x = torch.tensor([
        [1.0, 2.0, 3.0, 4.0],
        [5.0, 6.0, 7.0, 8.0]
    ])

    print("\nOriginal input:")
    print(x)

    residual_layer = ResidualConnection(embedding_dim)

    output = residual_layer(x)

    print("\nOutput after residual connection:")
    print(output)

    print("\nInput shape:", x.shape)
    print("Output shape:", output.shape)

    print("\nResidual connection completed successfully!")