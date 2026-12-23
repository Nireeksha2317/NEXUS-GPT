
import torch
import math


def causal_attention_mask(sequence_length):

    mask = torch.tril(
        torch.ones(sequence_length, sequence_length)
    )

    return mask

def scaled_dot_product_attention(Q, K, V, causal=False):

    d_k = Q.shape[-1]

    # Calculate similarity scores
    scores = torch.matmul(Q, K.transpose(-2, -1))

    # Scale scores
    scaled_scores = scores / math.sqrt(d_k)

    # Apply causal masking when requested
    if causal:
        mask = causal_attention_mask(Q.shape[-2])

        mask = mask.to(
            device=scaled_scores.device,
            dtype=torch.bool
        )

        scaled_scores = scaled_scores.masked_fill(
            mask == 0,
            float("-inf")
        )

    # Calculate attention weights
    attention_weights = torch.softmax(scaled_scores, dim=-1)

    # Calculate attention output
    output = torch.matmul(attention_weights, V)

    return output, attention_weights
# ==========================================
# STEP 1: CREATE QUERY AND KEY VECTORS
# ==========================================

query = torch.tensor([1.0, 0.0, 1.0])

keys = torch.tensor([
    [1.0, 0.0, 1.0],
    [0.0, 1.0, 0.0],
    [1.0, 1.0, 0.0]
])


# ==========================================
# STEP 2: CALCULATE SIMILARITY SCORES
# ==========================================

scores = torch.matmul(keys, query)


# ==========================================
# STEP 3: DISPLAY RESULTS
# ==========================================

print("Query vector:")
print(query)

print("\nKey vectors:")
print(keys)

print("\nQuery-Key similarity scores:")
print(scores)


# ==========================================
# STEP 4: APPLY SOFTMAX
# ==========================================

import torch.nn.functional as F

attention_weights = F.softmax(scores, dim=0)


# ==========================================
# STEP 5: DISPLAY ATTENTION WEIGHTS
# ==========================================

print("\nAttention weights:")
print(attention_weights)

print("\nSum of attention weights:")
print(attention_weights.sum())


# ==========================================
# STEP 6: CREATE VALUE VECTORS
# ==========================================

values = torch.tensor([
    [1.0, 0.0],
    [0.0, 2.0],
    [3.0, 1.0]
])


# ==========================================
# STEP 7: CALCULATE ATTENTION OUTPUT
# ==========================================

attention_output = torch.matmul(
    attention_weights,
    values
)


# ==========================================
# STEP 8: DISPLAY RESULTS
# ==========================================

print("\nValue vectors:")
print(values)

print("\nFinal attention output:")
print(attention_output)


# ==========================================
# STEP 9: SCALED DOT-PRODUCT ATTENTION
# ==========================================

import math

# Key vector dimension
d_k = query.shape[0]

# Scale the similarity scores
scaled_scores = scores / math.sqrt(d_k)

# Apply Softmax to scaled scores
scaled_attention_weights = torch.softmax(
    scaled_scores,
    dim=0
)

# Calculate scaled attention output
scaled_attention_output = torch.matmul(
    scaled_attention_weights,
    values
)


# ==========================================
# STEP 10: DISPLAY RESULTS
# ==========================================

print("\nKey dimension:")
print(d_k)

print("\nScaled similarity scores:")
print(scaled_scores)

print("\nScaled attention weights:")
print(scaled_attention_weights)

print("\nScaled attention output:")
print(scaled_attention_output)


print("\n========== REUSABLE ATTENTION FUNCTION ==========")

query_batch = query.unsqueeze(0)

output, weights = scaled_dot_product_attention(
    query_batch,
    keys,
    values
)

print("Attention weights:")
print(weights)

print("\nAttention output:")
print(output)

print("\n========== MULTIPLE QUERIES ==========")

queries = torch.tensor([
    [1.0, 0.0, 1.0],
    [0.0, 1.0, 0.0],
    [1.0, 1.0, 0.0]
])

output, weights = scaled_dot_product_attention(
    queries,
    keys,
    values
)

print("Attention weights:")
print(weights)

print("\nAttention output:")
print(output)

print("\nOutput shape:")
print(output.shape)

print("\n========== CAUSAL ATTENTION MASK ==========")

mask = causal_attention_mask(4)

print("Causal mask:")
print(mask)
print("\n========== CAUSAL SELF-ATTENTION ==========")

causal_output, causal_weights = scaled_dot_product_attention(
    queries,
    keys,
    values,
    causal=True
)

print("Causal attention weights:")
print(causal_weights)

print("\nCausal attention output:")
print(causal_output)
