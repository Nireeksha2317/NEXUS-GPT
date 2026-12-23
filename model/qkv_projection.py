import torch
import torch.nn as nn

class QKVProjection(nn.Module):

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

        query = self.query_layer(x)
        key = self.key_layer(x)
        value = self.value_layer(x)

        return query, key, value

# One token embedding with 4 dimensions
token_embedding = torch.tensor([
    [0.2, 0.5, 0.1, 0.8]
])

# Query projection layer
query_layer = nn.Linear(
    in_features=4,
    out_features=4
)

# Generate Query vector
query = query_layer(token_embedding)

print("Original token embedding:")
print(token_embedding)

print("\nGenerated Query vector:")
print(query)

print("\nQuery shape:")
print(query.shape)

print("\nLearnable Query weights:")
print(query_layer.weight)

print("\nLearnable Query bias:")
print(query_layer.bias)

# Key projection layer
key_layer = nn.Linear(
    in_features=4,
    out_features=4
)

# Value projection layer
value_layer = nn.Linear(
    in_features=4,
    out_features=4
)

# Generate Key and Value vectors
key = key_layer(token_embedding)
value = value_layer(token_embedding)

print("\nGenerated Key vector:")
print(key)

print("\nGenerated Value vector:")
print(value)

print("\nKey shape:")
print(key.shape)

print("\nValue shape:")
print(value.shape)

print("\n========== QKV PROJECTION CLASS ==========")

qkv = QKVProjection(embedding_dim=4)

Q, K, V = qkv(token_embedding)

print("Query:")
print(Q)

print("\nKey:")
print(K)

print("\nValue:")
print(V)

print("\nShapes:")
print("Q:", Q.shape)
print("K:", K.shape)
print("V:", V.shape)

print("\nTotal trainable parameters:")

total_parameters = sum(
    parameter.numel()
    for parameter in qkv.parameters()
    if parameter.requires_grad
)

print(total_parameters)