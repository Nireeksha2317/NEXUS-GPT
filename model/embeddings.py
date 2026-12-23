
import torch
import torch.nn as nn


# ==========================================
# STEP 1: DEFINE VOCABULARY AND EMBEDDING SIZE
# ==========================================

vocab_size = 5
embedding_dim = 4


# ==========================================
# STEP 2: CREATE EMBEDDING LAYER
# ==========================================

embedding_layer = nn.Embedding(
    num_embeddings=vocab_size,
    embedding_dim=embedding_dim
)


# ==========================================
# STEP 3: CREATE SAMPLE TOKEN IDs
# ==========================================

token_ids = torch.tensor([0, 2, 4])


# ==========================================
# STEP 4: LOOK UP TOKEN EMBEDDINGS
# ==========================================

embeddings = embedding_layer(token_ids)


# ==========================================
# STEP 5: DISPLAY RESULTS
# ==========================================

print("Token IDs:")
print(token_ids)

print("\nEmbedding vectors:")
print(embeddings)

print("\nEmbedding shape:")
print(embeddings.shape)


# ==========================================
# STEP 6: INSPECT EMBEDDING PARAMETERS
# ==========================================

print("\nEmbedding weights:")

print(embedding_layer.weight)

print("\nTotal trainable parameters:")

print(embedding_layer.weight.numel())

print("\nAre embeddings trainable?")

print(embedding_layer.weight.requires_grad)


# ==========================================
# STEP 7: TRAIN AN EMBEDDING
# ==========================================

import torch.optim as optim

# Select token ID 2
token_id = torch.tensor([2])

# Define a target embedding
target = torch.tensor([[1.0, 1.0, 1.0, 1.0]])

# Create optimizer
optimizer = optim.SGD(
    embedding_layer.parameters(),
    lr=0.1
)

# Get embedding before training
before_training = embedding_layer(token_id).detach().clone()

print("\nEmbedding before training:")
print(before_training)

# Training loop
for epoch in range(10):

    # Clear old gradients
    optimizer.zero_grad()

    # Retrieve embedding
    predicted = embedding_layer(token_id)

    # Calculate loss
    loss = torch.mean((predicted - target) ** 2)

    # Calculate gradients
    loss.backward()

    # Update embedding weights
    optimizer.step()

    print(f"Epoch {epoch + 1}, Loss: {loss.item():.4f}")


# Get embedding after training
after_training = embedding_layer(token_id).detach()

print("\nEmbedding after training:")
print(after_training)

print("\nTarget embedding:")
print(target)
