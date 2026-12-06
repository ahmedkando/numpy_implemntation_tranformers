"""Basic layers with hand-written forward AND backward passes (NumPy only).

Every layer follows the same pattern:

* ``forward(x)`` computes the output and remembers whatever the backward pass needs.
* ``backward(d_out)`` receives dLoss/dOutput, *adds* dLoss/dParameter into each
  parameter's ``.grad``, and returns dLoss/dInput so the layer before it can
  continue the chain rule.
"""

from __future__ import annotations

import numpy as np


class Parameter:
    """A weight array plus a same-shaped array that accumulates its gradient."""

    def __init__(self, data: np.ndarray) -> None:
        self.data = data
        self.grad = np.zeros_like(data)


def softmax(x: np.ndarray) -> np.ndarray:
    """Softmax over the last axis (subtracting the max for numerical stability)."""
    exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)


def softmax_backward(probabilities: np.ndarray, d_probabilities: np.ndarray) -> np.ndarray:
    """Backward pass of softmax.

    For one row, with p = softmax(s):   dL/ds_i = p_i * (dL/dp_i - sum_j p_j * dL/dp_j)
    """
    inner = np.sum(d_probabilities * probabilities, axis=-1, keepdims=True)
    return probabilities * (d_probabilities - inner)


class Linear:
    """y = x @ W + b, applied to the last axis of x."""

    def __init__(self, in_dim: int, out_dim: int, rng: np.random.Generator, std: float | None = None) -> None:
        std = np.sqrt(1.0 / in_dim) if std is None else std
        self.W = Parameter(rng.standard_normal((in_dim, out_dim)) * std)
        self.b = Parameter(np.zeros(out_dim))

    def parameters(self) -> list[Parameter]:
        return [self.W, self.b]

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.x = x
        return x @ self.W.data + self.b.data

    def backward(self, d_out: np.ndarray) -> np.ndarray:
        # Flatten every leading (batch, position) axis so the gradients are plain matrix products.
        x_flat = self.x.reshape(-1, self.x.shape[-1])
        d_flat = d_out.reshape(-1, d_out.shape[-1])
        self.W.grad += x_flat.T @ d_flat
        self.b.grad += d_flat.sum(axis=0)
        return d_out @ self.W.data.T


class LayerNorm:
    """Normalize each vector to mean 0 / variance 1, then scale (gamma) and shift (beta)."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        self.gamma = Parameter(np.ones(dim))
        self.beta = Parameter(np.zeros(dim))
        self.eps = eps

    def parameters(self) -> list[Parameter]:
        return [self.gamma, self.beta]

    def forward(self, x: np.ndarray) -> np.ndarray:
        mean = x.mean(axis=-1, keepdims=True)
        variance = x.var(axis=-1, keepdims=True)
        self.inv_std = 1.0 / np.sqrt(variance + self.eps)
        self.x_hat = (x - mean) * self.inv_std
        return self.gamma.data * self.x_hat + self.beta.data

    def backward(self, d_out: np.ndarray) -> np.ndarray:
        axes = tuple(range(d_out.ndim - 1))  # everything except the feature axis
        self.gamma.grad += (d_out * self.x_hat).sum(axis=axes)
        self.beta.grad += d_out.sum(axis=axes)

        dim = d_out.shape[-1]
        d_x_hat = d_out * self.gamma.data
        return (self.inv_std / dim) * (
            dim * d_x_hat
            - d_x_hat.sum(axis=-1, keepdims=True)
            - self.x_hat * (d_x_hat * self.x_hat).sum(axis=-1, keepdims=True)
        )


class ReLU:
    def forward(self, x: np.ndarray) -> np.ndarray:
        self.active = x > 0
        return x * self.active

    def backward(self, d_out: np.ndarray) -> np.ndarray:
        return d_out * self.active


class FeedForward:
    """Position-wise MLP: expand 4x, ReLU, project back."""

    def __init__(self, embedding_dim: int, rng: np.random.Generator) -> None:
        self.expand = Linear(embedding_dim, 4 * embedding_dim, rng)
        self.activation = ReLU()
        self.project = Linear(4 * embedding_dim, embedding_dim, rng)

    def parameters(self) -> list[Parameter]:
        return self.expand.parameters() + self.project.parameters()

    def forward(self, x: np.ndarray) -> np.ndarray:
        return self.project.forward(self.activation.forward(self.expand.forward(x)))

    def backward(self, d_out: np.ndarray) -> np.ndarray:
        return self.expand.backward(self.activation.backward(self.project.backward(d_out)))
