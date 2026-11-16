"""From-scratch CharRNN in NumPy (no PyTorch).

Forward (one window → next-char logits):

    character_ids  [batch, seq_len]
      │
      ▼  Embedding  embedding_weights[character_ids]
    embeddings  [batch, seq_len, embed_size]
      │
      ▼  for timestep = 0 .. seq_len-1:
      │      hidden_t = tanh(
      │          emb_t @ input_to_hidden_weights
      │        + hidden_{t-1} @ hidden_to_hidden_weights
      │        + hidden_bias
      │      )
      │
      ▼  logits = hidden_T @ hidden_to_output_weights + output_bias

Training uses last-timestep cross-entropy + BPTT through the window.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class ParameterGradients:
    """Gradients for every trainable array in ``CharRNN``."""

    embedding_weights: np.ndarray
    input_to_hidden_weights: np.ndarray
    hidden_to_hidden_weights: np.ndarray
    hidden_bias: np.ndarray
    hidden_to_output_weights: np.ndarray
    output_bias: np.ndarray


class CharRNN:
    """Vanilla character RNN with manual forward / backward."""

    vocab_size: int
    embed_size: int
    hidden_size: int
    embedding_weights: np.ndarray
    input_to_hidden_weights: np.ndarray
    hidden_to_hidden_weights: np.ndarray
    hidden_bias: np.ndarray
    hidden_to_output_weights: np.ndarray
    output_bias: np.ndarray

    def __init__(
        self,
        vocab_size: int,
        embed_size: int = 32,
        hidden_size: int = 64,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.vocab_size = vocab_size
        self.embed_size = embed_size
        self.hidden_size = hidden_size
        rng = rng or np.random.default_rng(0)

        # Xavier-ish scale keeps tanh / softmax in a reasonable range.
        def xavier(fan_in: int, fan_out: int) -> np.ndarray:
            scale = np.sqrt(2.0 / (fan_in + fan_out))
            return rng.normal(0.0, scale, size=(fan_in, fan_out)).astype(np.float64)

        self.embedding_weights = rng.normal(
            0.0, 0.01, size=(vocab_size, embed_size)
        ).astype(np.float64)
        self.input_to_hidden_weights = xavier(embed_size, hidden_size)
        self.hidden_to_hidden_weights = xavier(hidden_size, hidden_size)
        self.hidden_bias = np.zeros(hidden_size, dtype=np.float64)
        self.hidden_to_output_weights = xavier(hidden_size, vocab_size)
        self.output_bias = np.zeros(vocab_size, dtype=np.float64)

    @property
    def num_parameters(self) -> int:
        return int(
            self.embedding_weights.size
            + self.input_to_hidden_weights.size
            + self.hidden_to_hidden_weights.size
            + self.hidden_bias.size
            + self.hidden_to_output_weights.size
            + self.output_bias.size
        )

    def forward(
        self,
        character_ids: np.ndarray,
        initial_hidden_state: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Return ``(logits [batch, vocab], cache)`` for last-timestep prediction.

        Args:
            character_ids: character ids ``(batch, seq_len)`` int
            initial_hidden_state: optional ``(batch, hidden_size)``
        """
        if character_ids.ndim != 2:
            raise ValueError(
                f"expected character_ids shape (batch, seq_len), got {character_ids.shape}"
            )
        batch_size, seq_len = character_ids.shape
        if initial_hidden_state is None:
            hidden_state = np.zeros((batch_size, self.hidden_size), dtype=np.float64)
        else:
            hidden_state = initial_hidden_state.astype(np.float64)

        embedding_sequence: list[np.ndarray] = []
        pre_activation_sequence: list[np.ndarray] = []
        hidden_state_sequence: list[np.ndarray] = [hidden_state]

        timestep: int
        for timestep in range(seq_len):
            embedding_at_timestep = self.embedding_weights[
                character_ids[:, timestep]
            ]  # (batch, embed_size)
            pre_activation = (
                embedding_at_timestep @ self.input_to_hidden_weights
                + hidden_state @ self.hidden_to_hidden_weights
                + self.hidden_bias
            )
            hidden_state = np.tanh(pre_activation)
            embedding_sequence.append(embedding_at_timestep)
            pre_activation_sequence.append(pre_activation)
            hidden_state_sequence.append(hidden_state)

        logits = hidden_state @ self.hidden_to_output_weights + self.output_bias
        cache: dict[str, Any] = {
            "character_ids": character_ids,
            "embedding_sequence": embedding_sequence,
            "pre_activation_sequence": pre_activation_sequence,
            "hidden_state_sequence": hidden_state_sequence,
            "logits": logits,
        }
        return logits, cache

    def loss_and_acc(
        self,
        logits: np.ndarray,
        targets: np.ndarray,
    ) -> tuple[float, float, np.ndarray]:
        """Softmax cross-entropy + accuracy; also returns ``logit_gradients``."""
        # Stable softmax
        shifted_logits = logits - logits.max(axis=1, keepdims=True)
        exponentials = np.exp(shifted_logits)
        probabilities = exponentials / exponentials.sum(axis=1, keepdims=True)

        batch_size = targets.shape[0]
        row_indices = np.arange(batch_size)
        loss = float(-np.log(probabilities[row_indices, targets] + 1e-12).mean())
        accuracy = float((probabilities.argmax(axis=1) == targets).mean())

        logit_gradients = probabilities.copy()
        logit_gradients[row_indices, targets] -= 1.0
        logit_gradients /= batch_size
        return loss, accuracy, logit_gradients

    def backward(
        self,
        cache: dict[str, Any],
        logit_gradients: np.ndarray,
    ) -> ParameterGradients:
        """BPTT from last-timestep ``logit_gradients`` into all parameters."""
        character_ids: np.ndarray = cache["character_ids"]
        embedding_sequence: list[np.ndarray] = cache["embedding_sequence"]
        hidden_state_sequence: list[np.ndarray] = cache["hidden_state_sequence"]
        batch_size, seq_len = character_ids.shape

        embedding_gradients = np.zeros_like(self.embedding_weights)
        input_to_hidden_gradients = np.zeros_like(self.input_to_hidden_weights)
        hidden_to_hidden_gradients = np.zeros_like(self.hidden_to_hidden_weights)
        hidden_bias_gradients = np.zeros_like(self.hidden_bias)
        hidden_to_output_gradients = (
            hidden_state_sequence[-1].T @ logit_gradients
        )
        output_bias_gradients = logit_gradients.sum(axis=0)

        # Gradient into final hidden state, then walk backward through time.
        hidden_state_gradients = logit_gradients @ self.hidden_to_output_weights.T

        timestep: int
        for timestep in reversed(range(seq_len)):
            # hidden = tanh(pre)  →  d_pre = d_hidden * (1 - hidden^2)
            hidden_at_timestep = hidden_state_sequence[timestep + 1]
            pre_activation_gradients = hidden_state_gradients * (
                1.0 - hidden_at_timestep * hidden_at_timestep
            )
            embedding_at_timestep = embedding_sequence[timestep]
            previous_hidden_state = hidden_state_sequence[timestep]

            input_to_hidden_gradients += (
                embedding_at_timestep.T @ pre_activation_gradients
            )
            hidden_to_hidden_gradients += (
                previous_hidden_state.T @ pre_activation_gradients
            )
            hidden_bias_gradients += pre_activation_gradients.sum(axis=0)

            embedding_row_gradients = (
                pre_activation_gradients @ self.input_to_hidden_weights.T
            )
            # Scatter embedding grads into rows of the embedding table.
            np.add.at(
                embedding_gradients,
                character_ids[:, timestep],
                embedding_row_gradients,
            )

            # Gradient flowing into the previous hidden state.
            hidden_state_gradients = (
                pre_activation_gradients @ self.hidden_to_hidden_weights.T
            )

        return ParameterGradients(
            embedding_weights=embedding_gradients,
            input_to_hidden_weights=input_to_hidden_gradients,
            hidden_to_hidden_weights=hidden_to_hidden_gradients,
            hidden_bias=hidden_bias_gradients,
            hidden_to_output_weights=hidden_to_output_gradients,
            output_bias=output_bias_gradients,
        )

    def step(self, gradients: ParameterGradients, learning_rate: float) -> None:
        """SGD parameter update."""
        self.embedding_weights -= learning_rate * gradients.embedding_weights
        self.input_to_hidden_weights -= (
            learning_rate * gradients.input_to_hidden_weights
        )
        self.hidden_to_hidden_weights -= (
            learning_rate * gradients.hidden_to_hidden_weights
        )
        self.hidden_bias -= learning_rate * gradients.hidden_bias
        self.hidden_to_output_weights -= (
            learning_rate * gradients.hidden_to_output_weights
        )
        self.output_bias -= learning_rate * gradients.output_bias

    def predict_id(self, character_ids: np.ndarray) -> int:
        """Greedy next-char id for a single window ``(1, T)`` or ``(T,)``."""
        if character_ids.ndim == 1:
            character_ids = character_ids[None, :]
        logits, _ = self.forward(character_ids)
        return int(logits[0].argmax())

    def state_dict(self) -> dict[str, np.ndarray]:
        return {
            "embedding_weights": self.embedding_weights,
            "input_to_hidden_weights": self.input_to_hidden_weights,
            "hidden_to_hidden_weights": self.hidden_to_hidden_weights,
            "hidden_bias": self.hidden_bias,
            "hidden_to_output_weights": self.hidden_to_output_weights,
            "output_bias": self.output_bias,
        }

    def load_state_dict(self, state: dict[str, np.ndarray]) -> None:
        self.embedding_weights = np.asarray(
            state["embedding_weights"], dtype=np.float64
        )
        self.input_to_hidden_weights = np.asarray(
            state["input_to_hidden_weights"], dtype=np.float64
        )
        self.hidden_to_hidden_weights = np.asarray(
            state["hidden_to_hidden_weights"], dtype=np.float64
        )
        self.hidden_bias = np.asarray(state["hidden_bias"], dtype=np.float64)
        self.hidden_to_output_weights = np.asarray(
            state["hidden_to_output_weights"], dtype=np.float64
        )
        self.output_bias = np.asarray(state["output_bias"], dtype=np.float64)
