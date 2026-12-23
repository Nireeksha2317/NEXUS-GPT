import torch
import torch.nn as nn
import math


class SelfAttention(nn.Module):

    def __init__(self, embedding_dim):

        super().__init__()

        self.query_layer = nn.Linear(
            embedding_dim,
            embedding_dim
        )

        self.key_layer = nn.Linear(
            embedding_dim,
            embedding_dim
        )

        self.value_layer = nn.Linear(
            embedding_dim,
            embedding_dim
        )

    def forward(self, x):

        # Generate Q, K and V
        Q = self.query_layer(x)
        K = self.key_layer(x)
        V = self.value_layer(x)

        # Calculate attention scores
        scores = torch.matmul(
            Q,
            K.transpose(-2, -1)
        )

        # Scale scores
        d_k = Q.shape[-1]

        scaled_scores = scores / math.sqrt(d_k)

        # Apply causal mask
        sequence_length = x.shape[-2]

        mask = torch.tril(
            torch.ones(
                sequence_length,
                sequence_length,
                device=x.device,
                dtype=torch.bool
            )
        )

        scaled_scores = scaled_scores.masked_fill(
            ~mask,
            float("-inf")
        )

        # Calculate attention weights
        attention_weights = torch.softmax(
            scaled_scores,
            dim=-1
        )

        # Calculate final output
        output = torch.matmul(
            attention_weights,
            V
        )

        return output, attention_weights

if __name__ == "__main__":

    print("========== NEXUS GPT SELF-ATTENTION ==========")

    # Three tokens, each with four embedding dimensions
    x = torch.tensor([
        [0.2, 0.5, 0.1, 0.8],
        [0.4, 0.3, 0.7, 0.2],
        [0.9, 0.1, 0.4, 0.6]
    ])

    # Create self-attention layer
    attention = SelfAttention(embedding_dim=4)

    # Forward pass
    output, weights = attention(x)

    print("\nInput shape:")
    print(x.shape)

    print("\nAttention weights:")
    print(weights)

    print("\nAttention output:")
    print(output)

    print("\nOutput shape:")
    print(output.shape)