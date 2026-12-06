"""Character vocabulary, embeddings, and sinusoidal positional encoding."""

from __future__ import annotations

import numpy as np

from layers import Parameter


class Vocabulary:
    """Maps characters to integer token ids and back."""

    def __init__(self, characters: list[str]) -> None:
        if len(set(characters)) != len(characters):
            raise ValueError("characters must be unique")
        self.characters = list(characters)
        self._char_to_id = {char: index for index, char in enumerate(self.characters)}

    @classmethod
    def from_text(cls, text: str) -> "Vocabulary":
        return cls(sorted(set(text)))

    def __len__(self) -> int:
        return len(self.characters)

    def encode(self, text: str) -> list[int]:
        unknown = sorted({char for char in text if char not in self._char_to_id})
        if unknown:
            raise ValueError(
                f"Characters not in the vocabulary: {unknown!r}. "
                "Use only characters that appear in the training text."
            )
        return [self._char_to_id[char] for char in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.characters[index] for index in ids)


def sinusoidal_positional_encoding(
    seq_len: int,
    embedding_dim: int,
) -> np.ndarray:
    """Return a positional encoding with shape ``(1, seq_len, embedding_dim)``."""
    positions = np.arange(seq_len)[:, None]
    even_dims = np.arange(0, embedding_dim, 2)
    angles = positions / np.power(10000.0, even_dims / embedding_dim)

    encoding = np.zeros((seq_len, embedding_dim))
    encoding[:, 0::2] = np.sin(angles)
    encoding[:, 1::2] = np.cos(angles[:, : embedding_dim // 2])
    return encoding[None, :, :]


class TokenAndPositionEmbedding:
    """Learned character embeddings plus fixed sinusoidal positions."""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        block_size: int,
        rng: np.random.Generator,
    ) -> None:
        self.embedding_dim = embedding_dim
        self.table = Parameter(
            rng.standard_normal((vocab_size, embedding_dim)) * embedding_dim**-0.5
        )
        self.positions = sinusoidal_positional_encoding(block_size, embedding_dim)

    def parameters(self) -> list[Parameter]:
        return [self.table]

    def forward(self, token_ids: np.ndarray) -> np.ndarray:
        self.token_ids = token_ids
        seq_len = token_ids.shape[1]
        scale = np.sqrt(self.embedding_dim)
        return self.table.data[token_ids] * scale + self.positions[:, :seq_len]

    def backward(self, d_out: np.ndarray) -> None:
        scaled = d_out * np.sqrt(self.embedding_dim)
        np.add.at(
            self.table.grad,
            self.token_ids.reshape(-1),
            scaled.reshape(-1, self.embedding_dim),
        )
