
import torch
import torch.nn as nn


# ==========================================
# STEP 1: CONFIGURATION
# ==========================================

vocab_size = 100
embedding_dim = 4
max_sequence_length = 10


# ==========================================
# STEP 2: CREATE TOKEN EMBEDDINGS
# ==========================================

token_embedding_layer = nn.Embedding(
    vocab_size,
    embedding_dim
)


# ==========================================
# STEP 3: CREATE POSITION EMBEDDINGS
# ==========================================

position_embedding_layer = nn.Embedding(
    max_sequence_length,
    embedding_dim
)


# ==========================================
# STEP 4: SAMPLE INPUT
# ==========================================

token_ids = torch.tensor([10, 25, 42, 18])

positions = torch.arange(len(token_ids))


# ==========================================
# STEP 5: LOOK UP BOTH EMBEDDINGS
# ==========================================

token_embeddings = token_embedding_layer(token_ids)

position_embeddings = position_embedding_layer(positions)


# ==========================================
# STEP 6: COMBINE EMBEDDINGS
# ==========================================

final_embeddings = token_embeddings + position_embeddings


# ==========================================
# STEP 7: DISPLAY RESULTS
# ==========================================

print("Token IDs:")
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



# ==========================================
# STEP 8: SAME TOKEN AT DIFFERENT POSITIONS
# ==========================================

same_token = torch.tensor([10, 10])

different_positions = torch.tensor([0, 1])

same_token_embeddings = token_embedding_layer(same_token)

different_position_embeddings = position_embedding_layer(
    different_positions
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
