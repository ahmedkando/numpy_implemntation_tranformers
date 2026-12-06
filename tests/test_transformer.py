import tempfile
import unittest
from pathlib import Path

import numpy as np

from attention import MultiHeadAttention
from embed import Vocabulary, sinusoidal_positional_encoding
from layers import softmax
from transformer import (
    TransformerLanguageModel,
    get_batch,
    load_checkpoint,
    sample_text,
    save_checkpoint,
    train,
)


class TransformerTests(unittest.TestCase):
    def test_vocabulary_round_trip_and_unknown_character(self) -> None:
        vocabulary = Vocabulary.from_text("hello")
        self.assertEqual(vocabulary.decode(vocabulary.encode("hello")), "hello")
        with self.assertRaises(ValueError):
            vocabulary.encode("z")

    def test_positional_encoding_supports_odd_embedding_dimensions(self) -> None:
        encoding = sinusoidal_positional_encoding(3, 5)
        self.assertEqual(encoding.shape, (1, 3, 5))
        self.assertTrue(np.isfinite(encoding).all())

    def test_positional_encoding_values(self) -> None:
        encoding = sinusoidal_positional_encoding(4, 6)[0]
        self.assertAlmostEqual(encoding[1, 0], np.sin(1.0))  # even column: sin
        self.assertAlmostEqual(encoding[1, 1], np.cos(1.0))  # odd column: cos
        np.testing.assert_allclose(encoding[0, 0::2], 0.0)  # sin(0) = 0
        np.testing.assert_allclose(encoding[0, 1::2], 1.0)  # cos(0) = 1

    def test_softmax_rows_sum_to_one(self) -> None:
        probabilities = softmax(np.random.default_rng(0).standard_normal((3, 5)) * 50)
        np.testing.assert_allclose(probabilities.sum(axis=-1), 1.0)

    def test_causal_attention_does_not_use_future_tokens(self) -> None:
        rng = np.random.default_rng(0)
        attention = MultiHeadAttention(embedding_dim=8, num_heads=2, rng=rng)
        original = rng.standard_normal((1, 4, 8))
        changed_future = original.copy()
        changed_future[:, 2:, :] += 10

        original_output = attention.forward(original)
        changed_output = attention.forward(changed_future)
        np.testing.assert_allclose(original_output[:, :2], changed_output[:, :2])

    def test_attention_rejects_indivisible_head_count(self) -> None:
        with self.assertRaises(ValueError):
            MultiHeadAttention(embedding_dim=10, num_heads=3, rng=np.random.default_rng(0))

    def test_language_model_returns_logits_and_training_loss(self) -> None:
        rng = np.random.default_rng(0)
        model = TransformerLanguageModel(11, 8, 2, 1, block_size=4, rng=rng)
        inputs = rng.integers(0, 11, (2, 4))
        logits, loss = model.forward(inputs, inputs)

        self.assertEqual(logits.shape, (2, 4, 11))
        self.assertIsNotNone(loss)
        self.assertTrue(np.isfinite(loss))
        # An untrained model should be close to guessing uniformly: loss ~ ln(vocab_size).
        self.assertAlmostEqual(loss, np.log(11), delta=0.5)

    def test_hand_written_gradients_match_numerical_gradients(self) -> None:
        """Nudge individual weights and measure the loss change; it must match backward()."""
        rng = np.random.default_rng(1)
        model = TransformerLanguageModel(7, 8, 2, 2, block_size=5, rng=rng)
        # Make every parameter non-trivial so no gradient is accidentally zero.
        for p in model.parameters():
            p.data += rng.standard_normal(p.data.shape) * 0.1
        inputs = rng.integers(0, 7, (3, 5))
        targets = rng.integers(0, 7, (3, 5))

        model.zero_grad()
        model.forward(inputs, targets)
        model.backward()

        epsilon = 1e-6
        for index, p in enumerate(model.parameters()):
            flat = p.data.reshape(-1)
            for position in rng.choice(flat.size, size=min(4, flat.size), replace=False):
                original = flat[position]
                flat[position] = original + epsilon
                loss_plus = model.forward(inputs, targets)[1]
                flat[position] = original - epsilon
                loss_minus = model.forward(inputs, targets)[1]
                flat[position] = original
                numerical = (loss_plus - loss_minus) / (2 * epsilon)
                analytic = p.grad.reshape(-1)[position]
                self.assertAlmostEqual(
                    analytic, numerical, delta=1e-6 + 1e-4 * abs(numerical),
                    msg=f"parameter {index}, element {position}",
                )

    def test_get_batch_targets_are_inputs_shifted_by_one(self) -> None:
        data = np.arange(50)
        inputs, targets = get_batch(data, 3, 8, np.random.default_rng(0))
        self.assertEqual(inputs.shape, (3, 8))
        np.testing.assert_array_equal(targets, inputs + 1)

    def test_generate_extends_prompt_and_rejects_bad_temperature(self) -> None:
        rng = np.random.default_rng(0)
        model = TransformerLanguageModel(7, 8, 2, 1, block_size=4, rng=rng)
        prompt = [0] * 6  # longer than block_size on purpose
        output = model.generate(prompt, 5, rng, temperature=1.0, top_k=3)
        self.assertEqual(len(output), 11)
        with self.assertRaises(ValueError):
            model.generate(prompt, 1, rng, temperature=0)

    def test_training_reduces_loss_and_checkpoint_round_trips(self) -> None:
        rng = np.random.default_rng(0)
        text = "abcabcabcabcabcabcabcabc" * 4
        vocabulary = Vocabulary.from_text(text)
        data = np.array(vocabulary.encode(text))
        model = TransformerLanguageModel(len(vocabulary), 16, 2, 1, block_size=8, rng=rng)

        inputs, targets = get_batch(data, 16, 8, rng)
        before = model.forward(inputs, targets)[1]
        train(model, data, steps=60, batch_size=16, block_size=8, learning_rate=1e-2, rng=rng, log_interval=1000)
        after = model.forward(inputs, targets)[1]
        self.assertLess(after, before)

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.npz"
            save_checkpoint(path, model, vocabulary)
            restored, restored_vocabulary = load_checkpoint(path)
        self.assertEqual(restored_vocabulary.characters, vocabulary.characters)
        np.testing.assert_allclose(model.forward(inputs)[0], restored.forward(inputs)[0])
        self.assertEqual(len(sample_text(restored, vocabulary, "ab", 5, 1.0, None, rng)), 7)


if __name__ == "__main__":
    unittest.main()
