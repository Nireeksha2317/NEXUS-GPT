import torch
import torch.nn as nn

from multi_head_attention import MultiHeadAttention
from feed_forward import FeedForward
from layer_normalization import LayerNormalization

class TransformerBlock(nn.Module):

    def __init__(
        self,
        embedding_dim,
        num_heads,
        hidden_dim
    ):

        super().__init__()

        # First Layer Normalization
        self.ln1 = LayerNormalization(embedding_dim)

        # Multi-Head Attention
        self.attention = MultiHeadAttention(
            embedding_dim,
            num_heads
        )

        # Second Layer Normalization
        self.ln2 = LayerNormalization(embedding_dim)

        # Feed-Forward Network
        self.ffn = FeedForward(
            embedding_dim,
            hidden_dim
        )

    def forward(self, x):

        # First sublayer: Multi-Head Attention

        normalized = self.ln1(x)

        attention_output, attention_weights = self.attention(
            normalized
        )

        # First residual connection
        x = x + attention_output


        # Second sublayer: Feed-Forward Network

        normalized = self.ln2(x)

        ffn_output = self.ffn(normalized)

        # Second residual connection
        x = x + ffn_output

        return x, attention_weights
if __name__ == "__main__":

    print("========== NEXUS GPT: TRANSFORMER BLOCK ==========")

    batch_size = 2
    sequence_length = 5
    embedding_dim = 8
    num_heads = 2
    hidden_dim = 32

    # Random input embeddings
    x = torch.randn(
        batch_size,
        sequence_length,
        embedding_dim
    )

    print("\nInput shape:")
    print(x.shape)

    # Create Transformer Block
    transformer = TransformerBlock(
        embedding_dim=embedding_dim,
        num_heads=num_heads,
        hidden_dim=hidden_dim
    )

    # Forward pass
    output, attention_weights = transformer(x)

    print("\nOutput shape:")
    print(output.shape)

    print("\nAttention weights shape:")
    print(attention_weights.shape)

    # Count trainable parameters
    total_parameters = sum(
        p.numel()
        for p in transformer.parameters()
        if p.requires_grad
    )

    print("\nTrainable parameters:", total_parameters)

    print("\nTransformer Block completed successfully!")