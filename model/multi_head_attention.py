
import torch
import torch.nn as nn
import math


class MultiHeadAttention(nn.Module):

    def __init__(self, embedding_dim, num_heads):

        super().__init__()

        # Store configuration
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads

        # Calculate dimensions per head
        assert embedding_dim % num_heads == 0

        self.head_dim = embedding_dim // num_heads

        # Query, Key and Value projection layers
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

        # Final output projection
        self.output_layer = nn.Linear(
            embedding_dim,
            embedding_dim
        )

    def forward(self, x):

        # Get input dimensions
        batch_size, sequence_length, embedding_dim = x.shape

        # Step 1: Generate Query, Key and Value
        Q = self.query_layer(x)
        K = self.key_layer(x)
        V = self.value_layer(x)

        # Step 2: Split into multiple heads
        Q = Q.view(
            batch_size,
            sequence_length,
            self.num_heads,
            self.head_dim
        )

        K = K.view(
            batch_size,
            sequence_length,
            self.num_heads,
            self.head_dim
        )

        V = V.view(
            batch_size,
            sequence_length,
            self.num_heads,
            self.head_dim
        )

        # Rearrange dimensions
        Q = Q.transpose(1, 2)
        K = K.transpose(1, 2)
        V = V.transpose(1, 2)

        # Step 3: Calculate attention scores
        scores = torch.matmul(
            Q,
            K.transpose(-2, -1)
        )

        # Step 4: Scale attention scores
        scores = scores / math.sqrt(self.head_dim)

        # Step 5: Apply causal mask
        mask = torch.tril(
            torch.ones(
                sequence_length,
                sequence_length,
                dtype=torch.bool,
                device=x.device
            )
        )

        scores = scores.masked_fill(
            ~mask,
            float("-inf")
        )

        # Step 6: Calculate attention weights
        attention_weights = torch.softmax(
            scores,
            dim=-1
        )

        # Step 7: Calculate attention output
        head_outputs = torch.matmul(
            attention_weights,
            V
        )

        # Step 8: Concatenate attention heads
        head_outputs = head_outputs.transpose(1, 2).contiguous()

        concatenated = head_outputs.view(
            batch_size,
            sequence_length,
            self.embedding_dim
        )

        # Step 9: Final output projection
        output = self.output_layer(concatenated)

        return output, attention_weights

if __name__ == "__main__":

    print("========== NEXUS GPT: MULTI-HEAD ATTENTION ==========")

    # Configuration
    batch_size = 2
    sequence_length = 5
    embedding_dim = 8
    num_heads = 2

    # Create input
    x = torch.randn(
        batch_size,
        sequence_length,
        embedding_dim
    )

    print("\nInput shape:", x.shape)

    # Create multi-head attention
    attention = MultiHeadAttention(
        embedding_dim=embedding_dim,
        num_heads=num_heads
    )

    # Forward pass
    output, weights = attention(x)

    print("\nOutput shape:", output.shape)
    print("Attention weights shape:", weights.shape)

    # Count parameters
    total_parameters = sum(
        p.numel()
        for p in attention.parameters()
        if p.requires_grad
    )

    print("\nTrainable parameters:", total_parameters)

    print("\nMulti-head attention completed successfully!")
