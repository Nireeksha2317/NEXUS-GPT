import torch
import torch.nn as nn

from embeddings import TokenEmbedding, PositionalEmbedding
from transformer_block import TransformerBlock
from layer_normalization import LayerNormalization

class GPTModel(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_dim,
        max_sequence_length,
        num_heads,
        hidden_dim,
        num_layers
    ):

        super().__init__()

        # 1. Token Embeddings
        self.token_embedding = TokenEmbedding(
            vocab_size,
            embedding_dim
        )

        # 2. Positional Embeddings
        self.position_embedding = PositionalEmbedding(
            max_sequence_length,
            embedding_dim
        )

        # 3. Multiple Transformer Blocks
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(
                embedding_dim=embedding_dim,
                num_heads=num_heads,
                hidden_dim=hidden_dim
            )
            for _ in range(num_layers)
        ])

        # 4. Final Layer Normalization
        self.final_norm = LayerNormalization(
            embedding_dim
        )
       # 5. Language Model Head
        self.lm_head = nn.Linear(
            embedding_dim,
            vocab_size
        )
    
    def forward(self, token_ids):

        # Get input dimensions
        batch_size, sequence_length = token_ids.shape

        # 1. Token Embeddings
        token_embeddings = self.token_embedding(token_ids)

        # 2. Generate Position IDs
        position_ids = torch.arange(
            sequence_length,
            device=token_ids.device
        )

        # 3. Positional Embeddings
        position_embeddings = self.position_embedding(position_ids)

        # 4. Combine Token and Position Embeddings
        x = token_embeddings + position_embeddings

        # 5. Pass through Transformer Blocks
        for transformer_block in self.transformer_blocks:

            x, attention_weights = transformer_block(x)

        # 6. Final Layer Normalization
        x = self.final_norm(x)

       
        # 7. Generate vocabulary prediction scores
        logits = self.lm_head(x)

        return logits

if __name__ == "__main__":

    print("========== NEXUS GPT: GPT MODEL ==========")

    # Model configuration
    vocab_size = 261
    embedding_dim = 64
    max_sequence_length = 128
    num_heads = 4
    hidden_dim = 256
    num_layers = 2

    # Create GPT Model
    model = GPTModel(
        vocab_size=vocab_size,
        embedding_dim=embedding_dim,
        max_sequence_length=max_sequence_length,
        num_heads=num_heads,
        hidden_dim=hidden_dim,
        num_layers=num_layers
    )

    # Sample batch of token IDs
    token_ids = torch.tensor([
        [10, 25, 42, 18, 30],
        [15, 20, 35, 40, 50]
    ])

    print("\nInput token IDs:")
    print(token_ids)

    print("\nInput shape:")
    print(token_ids.shape)

    # Forward pass
    output = model(token_ids)

    print("\nGPT Model output shape:")
    print(output.shape)

    # Count trainable parameters
    total_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("\nTotal trainable parameters:")
    print(total_parameters)

    print("\nNumber of Transformer Blocks:")
    print(len(model.transformer_blocks))

    print("\nLogits shape:")
    print(output.shape)

    print("\nGPT Model completed successfully!")