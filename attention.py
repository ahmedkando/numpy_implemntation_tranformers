"""Causal multi-head self-attention in NumPy, with hand-written gradients."""

from __future__ import annotations

import numpy as np

from layers import Linear, Parameter, softmax, softmax_backward


class SelfAttention:
    """One attention head. Input and output are ``(batch, seq_len, head_dim)``."""

    def __init__(self, head_dim: int, rng: np.random.Generator) -> None:
        self.head_dim = head_dim
        std = np.sqrt(1.0 / head_dim)
        self.W_q = Parameter(rng.standard_normal((head_dim, head_dim)) * std)  # query weights
        self.W_k = Parameter(rng.standard_normal((head_dim, head_dim)) * std)  # key weights
        self.W_v = Parameter(rng.standard_normal((head_dim, head_dim)) * std)  # value weights

    def parameters(self) -> list[Parameter]:
        return [self.W_q, self.W_k, self.W_v]

    def forward(self, x: np.ndarray) -> np.ndarray:
        seq_len = x.shape[1]
        Q = x @ self.W_q.data  # (batch, seq_len, head_dim)
        K = x @ self.W_k.data
        V = x @ self.W_v.data

        # Attention scores: how well each query lines up with each key.
        self.scale = 1.0 / np.sqrt(self.head_dim)
        scores = Q @ K.transpose(0, 2, 1) * self.scale  # (batch, seq_len, seq_len)

        # Causal mask: position i may not look at positions j > i.
        future = np.triu(np.ones((seq_len, seq_len), dtype=bool), k=1)
        scores = np.where(future, -np.inf, scores)

        weights = softmax(scores)  # each row sums to 1; masked entries become exactly 0
        output = weights @ V  # weighted sum of the value vectors

        self.x, self.Q, self.K, self.V, self.weights = x, Q, K, V, weights
        return output

    def backward(self, d_out: np.ndarray) -> np.ndarray:
        # output = weights @ V
        d_weights = d_out @ self.V.transpose(0, 2, 1)
        d_V = self.weights.transpose(0, 2, 1) @ d_out

        # weights = softmax(scores). Masked entries have weight 0, so their gradient is 0 too.
        d_scores = softmax_backward(self.weights, d_weights) * self.scale

        # scores = Q @ K^T * scale
        d_Q = d_scores @ self.K
        d_K = d_scores.transpose(0, 2, 1) @ self.Q

        # Q = x @ W_q (and the same for K and V): sum the weight gradients over the batch.
        self.W_q.grad += np.einsum("bti,btj->ij", self.x, d_Q)
        self.W_k.grad += np.einsum("bti,btj->ij", self.x, d_K)
        self.W_v.grad += np.einsum("bti,btj->ij", self.x, d_V)

        return d_Q @ self.W_q.data.T + d_K @ self.W_k.data.T + d_V @ self.W_v.data.T


class MultiHeadAttention:
    """Several heads in parallel, each on its own slice of the embedding, then mixed by ``W_o``."""

    def __init__(self, embedding_dim: int, num_heads: int, rng: np.random.Generator) -> None:
        # embedding_dim must be divisible by num_heads, otherwise the heads would get different-sized slices.
        if embedding_dim % num_heads != 0:
            raise ValueError("embedding_dim must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads
        self.heads = [SelfAttention(self.head_dim, rng) for _ in range(num_heads)]
        # Final transformation: mixes the concatenated head outputs back into one vector.
        self.W_o = Linear(embedding_dim, embedding_dim, rng)

    def parameters(self) -> list[Parameter]:
        params = [p for head in self.heads for p in head.parameters()]
        return params + self.W_o.parameters()

    def forward(self, x: np.ndarray) -> np.ndarray:
        batch, seq_len, embedding_dim = x.shape
        # Split the embedding into num_heads slices of head_dim.
        split = x.reshape(batch, seq_len, self.num_heads, self.head_dim)
        head_outputs = [head.forward(split[:, :, i, :]) for i, head in enumerate(self.heads)]
        concatenated = np.concatenate(head_outputs, axis=-1)  # back to (batch, seq_len, embedding_dim)
        return self.W_o.forward(concatenated)

    def backward(self, d_out: np.ndarray) -> np.ndarray:
        d_concatenated = self.W_o.backward(d_out)
        batch, seq_len, embedding_dim = d_concatenated.shape
        d_split = d_concatenated.reshape(batch, seq_len, self.num_heads, self.head_dim)
        d_heads = [head.backward(d_split[:, :, i, :]) for i, head in enumerate(self.heads)]
        return np.stack(d_heads, axis=2).reshape(batch, seq_len, embedding_dim)
