"""A character-level decoder-only Transformer implemented in NumPy."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from attention import MultiHeadAttention
from embed import TokenAndPositionEmbedding, Vocabulary
from layers import FeedForward, LayerNorm, Linear, Parameter, softmax


class TransformerBlock:
    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        block_size: int,
        rng: np.random.Generator,
    ) -> None:
        del block_size
        self.ln1 = LayerNorm(embedding_dim)
        self.attention = MultiHeadAttention(embedding_dim, num_heads, rng)
        self.ln2 = LayerNorm(embedding_dim)
        self.feed_forward = FeedForward(embedding_dim, rng)

    def parameters(self) -> list[Parameter]:
        return (
            self.ln1.parameters()
            + self.attention.parameters()
            + self.ln2.parameters()
            + self.feed_forward.parameters()
        )

    def forward(self, x: np.ndarray) -> np.ndarray:
        x = x + self.attention.forward(self.ln1.forward(x))
        return x + self.feed_forward.forward(self.ln2.forward(x))

    def backward(self, d_out: np.ndarray) -> np.ndarray:
        d_feed_forward = self.feed_forward.backward(d_out)
        d_ln2 = self.ln2.backward(d_feed_forward)
        d_x1 = d_out + d_ln2

        d_attention_input = self.attention.backward(d_x1)
        d_ln1 = self.ln1.backward(d_attention_input)
        return d_x1 + d_ln1


class TransformerLanguageModel:
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        num_heads: int,
        num_layers: int,
        block_size: int,
        rng: np.random.Generator,
    ) -> None:
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.embedding = TokenAndPositionEmbedding(
            vocab_size, embedding_dim, block_size, rng
        )
        self.blocks = [
            TransformerBlock(embedding_dim, num_heads, block_size, rng)
            for _ in range(num_layers)
        ]
        self.ln_f = LayerNorm(embedding_dim)
        self.lm_head = Linear(embedding_dim, vocab_size, rng, std=1e-3)

    def parameters(self) -> list[Parameter]:
        params = self.embedding.parameters()
        for block in self.blocks:
            params += block.parameters()
        return params + self.ln_f.parameters() + self.lm_head.parameters()

    def zero_grad(self) -> None:
        for parameter in self.parameters():
            parameter.grad.fill(0.0)

    def forward(
        self,
        token_ids: np.ndarray,
        targets: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float | None]:
        batch_size, seq_len = token_ids.shape
        if seq_len > self.block_size:
            raise ValueError(
                f"sequence length {seq_len} exceeds block size {self.block_size}"
            )

        x = self.embedding.forward(token_ids)
        for block in self.blocks:
            x = block.forward(x)
        x = self.ln_f.forward(x)
        logits = self.lm_head.forward(x)

        loss = None
        if targets is not None:
            if targets.shape != (batch_size, seq_len):
                raise ValueError("targets must have the same shape as token_ids")
            probabilities = softmax(logits)
            flat_targets = targets.reshape(-1)
            rows = np.arange(flat_targets.size)
            chosen = probabilities.reshape(-1, self.vocab_size)[rows, flat_targets]
            loss = float(-np.log(np.clip(chosen, 1e-12, 1.0)).mean())
            self._d_logits = (probabilities.copy())
            flat_d_logits = self._d_logits.reshape(-1, self.vocab_size)
            flat_d_logits[rows, flat_targets] -= 1.0
            flat_d_logits /= batch_size * seq_len

        self._logits = logits
        return logits, loss

    def backward(self) -> None:
        d_out = self.lm_head.backward(self._d_logits)
        d_out = self.ln_f.backward(d_out)
        for block in reversed(self.blocks):
            d_out = block.backward(d_out)
        self.embedding.backward(d_out)

    def generate(
        self,
        prompt_ids: list[int],
        new_tokens: int,
        rng: np.random.Generator,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> list[int]:
        return generate(
            self,
            prompt_ids,
            new_tokens,
            rng,
            temperature=temperature,
            top_k=top_k,
        )


class Adam:
    def __init__(
        self,
        parameters: list[Parameter],
        learning_rate: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        epsilon: float = 1e-8,
    ) -> None:
        self.parameters = parameters
        self.learning_rate = learning_rate
        self.beta1, self.beta2 = betas
        self.epsilon = epsilon
        self.step_count = 0
        self.first_moment = [np.zeros_like(p.data) for p in parameters]
        self.second_moment = [np.zeros_like(p.data) for p in parameters]

    def step(self) -> None:
        self.step_count += 1
        for parameter, first, second in zip(
            self.parameters, self.first_moment, self.second_moment
        ):
            first *= self.beta1
            first += (1.0 - self.beta1) * parameter.grad
            second *= self.beta2
            second += (1.0 - self.beta2) * (parameter.grad * parameter.grad)

            corrected_first = first / (1.0 - self.beta1**self.step_count)
            corrected_second = second / (1.0 - self.beta2**self.step_count)
            parameter.data -= self.learning_rate * corrected_first / (
                np.sqrt(corrected_second) + self.epsilon
            )


def get_batch(
    data: np.ndarray,
    batch_size: int,
    block_size: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    if len(data) <= block_size:
        raise ValueError("data must contain at least block_size + 1 tokens")
    starts = rng.integers(0, len(data) - block_size, size=batch_size)
    inputs = np.stack([data[start : start + block_size] for start in starts])
    targets = np.stack([data[start + 1 : start + block_size + 1] for start in starts])
    return inputs.astype(np.int64), targets.astype(np.int64)


def train(
    model: TransformerLanguageModel,
    data: np.ndarray,
    steps: int,
    batch_size: int,
    block_size: int,
    learning_rate: float,
    rng: np.random.Generator,
    log_interval: int = 100,
) -> None:
    del block_size
    optimizer = Adam(model.parameters(), learning_rate=learning_rate)
    for step in range(1, steps + 1):
        inputs, targets = get_batch(
            data, batch_size, model.block_size, rng
        )
        model.zero_grad()
        _, loss = model.forward(inputs, targets)
        model.backward()
        optimizer.step()
        if log_interval > 0 and (step == 1 or step % log_interval == 0):
            print(f"step {step}: loss {loss:.4f}")


def sample_text(
    model: TransformerLanguageModel,
    vocabulary: Vocabulary,
    prompt: str,
    new_tokens: int,
    temperature: float,
    top_k: int | None,
    rng: np.random.Generator,
) -> str:
    if temperature <= 0:
        raise ValueError("temperature must be positive")

    ids = vocabulary.encode(prompt)
    if not prompt:
        ids = [0]

    for _ in range(new_tokens):
        context = np.array(ids[-model.block_size:], dtype=np.int64)[None, :]
        logits = model.forward(context)[0][0, -1]
        logits = logits / temperature
        logits = logits - np.max(logits)
        probabilities = np.exp(logits)
        probabilities /= probabilities.sum()

        if top_k is not None:
            if top_k <= 0:
                raise ValueError("top_k must be positive")
            indices = np.argsort(probabilities)[-top_k:]
            filtered = np.zeros_like(probabilities)
            filtered[indices] = probabilities[indices]
            probabilities = filtered / filtered.sum()

        ids.append(int(rng.choice(model.vocab_size, p=probabilities)))

    return vocabulary.decode(ids)


def generate(
    model: TransformerLanguageModel,
    prompt_ids: list[int],
    new_tokens: int,
    rng: np.random.Generator,
    temperature: float = 1.0,
    top_k: int | None = None,
) -> list[int]:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if top_k is not None and top_k <= 0:
        raise ValueError("top_k must be positive")

    ids = list(prompt_ids)
    for _ in range(new_tokens):
        context = np.array(ids[-model.block_size:], dtype=np.int64)[None, :]
        logits = model.forward(context)[0][0, -1] / temperature
        probabilities = softmax(logits)
        if top_k is not None:
            indices = np.argsort(probabilities)[-top_k:]
            filtered = np.zeros_like(probabilities)
            filtered[indices] = probabilities[indices]
            probabilities = filtered / filtered.sum()
        ids.append(int(rng.choice(model.vocab_size, p=probabilities)))
    return ids


def save_checkpoint(
    path: str | Path,
    model: TransformerLanguageModel,
    vocabulary: Vocabulary,
) -> None:
    values: dict[str, np.ndarray] = {
        "vocab_size": np.array(model.vocab_size),
        "embedding_dim": np.array(model.embedding.embedding_dim),
        "num_heads": np.array(model.blocks[0].attention.num_heads),
        "num_layers": np.array(len(model.blocks)),
        "block_size": np.array(model.block_size),
        "characters": np.array(vocabulary.characters),
    }
    for index, parameter in enumerate(model.parameters()):
        values[f"parameter_{index}"] = parameter.data
    np.savez(path, **values)


def load_checkpoint(
    path: str | Path,
) -> tuple[TransformerLanguageModel, Vocabulary]:
    with np.load(path, allow_pickle=False) as checkpoint:
        vocab_size = int(checkpoint["vocab_size"])
        embedding_dim = int(checkpoint["embedding_dim"])
        num_heads = int(checkpoint["num_heads"])
        num_layers = int(checkpoint["num_layers"])
        block_size = int(checkpoint["block_size"])
        characters = [str(char) for char in checkpoint["characters"].tolist()]
        rng = np.random.default_rng(0)
        model = TransformerLanguageModel(
            vocab_size,
            embedding_dim,
            num_heads,
            num_layers,
            block_size,
            rng,
        )
        for index, parameter in enumerate(model.parameters()):
            parameter.data[...] = checkpoint[f"parameter_{index}"]
    return model, Vocabulary(characters)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a NumPy character Transformer")
    parser.add_argument("--text-file", type=Path)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--block-size", type=int, default=64)
    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--prompt", default="")
    parser.add_argument("--new-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save", type=Path, default=Path("checkpoint.npz"))
    parser.add_argument("--load", type=Path)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    if args.load:
        model, vocabulary = load_checkpoint(args.load)
        prompt = args.prompt
    else:
        if args.text_file:
            text = args.text_file.read_text(encoding="utf-8")
        else:
            text = (
                "The tiny transformer learns patterns one character at a time. "
                "This example uses only NumPy and hand-written backpropagation. "
                "Repeat this sentence and the model will begin to copy its patterns.\n"
            )
        vocabulary = Vocabulary.from_text(text)
        data = np.array(vocabulary.encode(text), dtype=np.int64)
        model = TransformerLanguageModel(
            len(vocabulary),
            args.embedding_dim,
            args.num_heads,
            args.num_layers,
            args.block_size,
            rng,
        )
        train(
            model,
            data,
            args.steps,
            args.batch_size,
            args.block_size,
            args.learning_rate,
            rng,
        )
        save_checkpoint(args.save, model, vocabulary)
        prompt = args.prompt

    if not prompt:
        prompt = vocabulary.characters[0]
    output = sample_text(
        model,
        vocabulary,
        prompt,
        args.new_tokens,
        args.temperature,
        args.top_k,
        rng,
    )
    print(output)


if __name__ == "__main__":
    main()
