
import torch
import torch.nn as nn
import torch.optim as optim


# =====================================================
# REUSABLE TOKEN EMBEDDING CLASS
# =====================================================

class TokenEmbedding(nn.Module):

    def __init__(self, vocab_size, embedding_dim):

        super().__init__()

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim
        )

    def forward(self, token_ids):

        return self.embedding(token_ids)


# =====================================================
# REUSABLE POSITIONAL EMBEDDING CLASS
# =====================================================

class PositionalEmbedding(nn.Module):

    def __init__(self, max_sequence_length, embedding_dim):

        super().__init__()

        self.embedding = nn.Embedding(
            num_embeddings=max_sequence_length,
            embedding_dim=embedding_dim
        )

    def forward(self, position_ids):

        return self.embedding(position_ids)


# =====================================================
# EXPERIMENT 1: BASIC TOKEN EMBEDDINGS
# =====================================================

def basic_embedding_experiment():

    print("\n========== BASIC TOKEN EMBEDDINGS ==========")

    vocab_size = 5
    embedding_dim = 4

    embedding_layer = TokenEmbedding(
        vocab_size=vocab_size,
        embedding_dim=embedding_dim
    )

    token_ids = torch.tensor([0, 2, 4])

    embeddings = embedding_layer(token_ids)

    print("\nToken IDs:")
    print(token_ids)

    print("\nEmbedding vectors:")
    print(embeddings)

    print("\nEmbedding shape:")
    print(embeddings.shape)

    print("\nEmbedding weights:")
    print(embedding_layer.embedding.weight)

    total_parameters = sum(
        p.numel()
        for p in embedding_layer.parameters()
        if p.requires_grad
    )

    print("\nTotal trainable parameters:")
    print(total_parameters)

    print("\nAre embeddings trainable?")
    print(embedding_layer.embedding.weight.requires_grad)


# =====================================================
# EXPERIMENT 2: TRAIN A TOKEN EMBEDDING
# =====================================================

def embedding_training_experiment():

    print("\n========== TOKEN EMBEDDING TRAINING ==========")

    vocab_size = 5
    embedding_dim = 4

    embedding_layer = TokenEmbedding(
        vocab_size=vocab_size,
        embedding_dim=embedding_dim
    )

    # Select token ID 2
    token_id = torch.tensor([2])

    # Define a target embedding
    target = torch.tensor([
        [1.0, 1.0, 1.0, 1.0]
    ])

    optimizer = optim.SGD(
        embedding_layer.parameters(),
        lr=0.1
    )

    before_training = (
        embedding_layer(token_id).detach().clone()
    )

    print("\nEmbedding before training:")
    print(before_training)

    for epoch in range(10):

        optimizer.zero_grad()

        predicted = embedding_layer(token_id)

        loss = torch.mean((predicted - target) ** 2)

        loss.backward()

        optimizer.step()

        print(
            f"Epoch {epoch + 1}, "
            f"Loss: {loss.item():.4f}"
        )

    after_training = embedding_layer(token_id).detach()

    print("\nEmbedding after training:")
    print(after_training)

    print("\nTarget embedding:")
    print(target)


# =====================================================
# EXPERIMENT 3: TOKEN + POSITIONAL EMBEDDINGS
# =====================================================

def positional_embedding_experiment():

    print("\n========== TOKEN + POSITIONAL EMBEDDINGS ==========")

    vocab_size = 100
    embedding_dim = 4
    max_sequence_length = 10

    token_embedding_layer = TokenEmbedding(
        vocab_size=vocab_size,
        embedding_dim=embedding_dim
    )

    position_embedding_layer = PositionalEmbedding(
        max_sequence_length=max_sequence_length,
        embedding_dim=embedding_dim
    )

    # Sample input
    token_ids = torch.tensor([10, 25, 42, 18])

    positions = torch.arange(len(token_ids))

    # Look up embeddings
    token_embeddings = token_embedding_layer(token_ids)

    position_embeddings = position_embedding_layer(positions)

    # Combine embeddings
    final_embeddings = (
        token_embeddings + position_embeddings
    )

    print("\nToken IDs:")
    print(token_ids)

    print("\nPosition IDs:")
    print(positions)

    print("\nToken embeddings:")
    print(token_embeddings)

    print("\nPosition embeddings:")
    print(position_embeddings)

    print("\nFinal embeddings:")
    print(final_embeddings)

    print("\nFinal embedding shape:")
    print(final_embeddings.shape)

    # Same token at different positions
    same_token = torch.tensor([10, 10])

    different_positions = torch.tensor([0, 1])

    same_token_embeddings = token_embedding_layer(same_token)

    different_position_embeddings = (
        position_embedding_layer(different_positions)
    )

    combined = (
        same_token_embeddings + different_position_embeddings
    )

    print("\n========== SAME TOKEN, DIFFERENT POSITIONS ==========")

    print("\nSame token IDs:")
    print(same_token)

    print("\nToken embeddings:")
    print(same_token_embeddings)

    print("\nCombined embeddings:")
    print(combined)

    print("\nAre final embeddings equal?")
    print(torch.equal(combined[0], combined[1]))


# =====================================================
# MAIN EXECUTION
# =====================================================

if __name__ == "__main__":

    print("========== NEXUS GPT: EMBEDDING SYSTEM ==========")

    basic_embedding_experiment()

    embedding_training_experiment()

    positional_embedding_experiment()

    print("\nEmbedding experiments completed successfully!")
