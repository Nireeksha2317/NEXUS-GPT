
import torch
import torch.nn as nn


class FeedForward(nn.Module):

    def __init__(self, embedding_dim, hidden_dim):

        super().__init__()

        # First linear layer: expand dimensions
        self.linear1 = nn.Linear(
            embedding_dim,
            hidden_dim
        )

        # GELU activation
        self.activation = nn.GELU()

        # Second linear layer: reduce dimensions
        self.linear2 = nn.Linear(
            hidden_dim,
            embedding_dim
        )

    def forward(self, x):

        x = self.linear1(x)

        x = self.activation(x)

        x = self.linear2(x)

        return x


if __name__ == "__main__":

    print("========== NEXUS GPT: FEED-FORWARD NETWORK ==========")

    # Configuration
    embedding_dim = 128
    hidden_dim = 512

    # Create input: batch=2, tokens=5, dimensions=128
    x = torch.randn(2, 5, embedding_dim)

    print("\nInput shape:", x.shape)

    # Create FFN
    ffn = FeedForward(
        embedding_dim=embedding_dim,
        hidden_dim=hidden_dim
    )

    # Forward pass
    output = ffn(x)

    print("\nOutput shape:", output.shape)

    # Count parameters
    total_parameters = sum(
        p.numel()
        for p in ffn.parameters()
        if p.requires_grad
    )

    print("\nTrainable parameters:", total_parameters)

    print("\nFeed-forward network completed successfully!")
