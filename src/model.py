"""Vanilla RNN: sequence of scalars → next scalar."""

from __future__ import annotations

from typing import Annotated, TypeAlias

import torch
import torch.nn as nn

# Shape aliases.
SequenceBatch: TypeAlias = Annotated[
    torch.Tensor,
    "shape (batch, seq_len, 1) float32 — input window",
]
HiddenState: TypeAlias = Annotated[
    torch.Tensor,
    "shape (num_layers, batch, hidden_size) float32",
]
Prediction: TypeAlias = Annotated[
    torch.Tensor,
    "shape (batch, 1) float32 — next-value prediction",
]


class SimpleRNN(nn.Module):
    """One-layer RNN that predicts the next value from a short window.

    Architecture:

        x  [B, T, 1]
          │
          ▼  nn.RNN(input_size=1, hidden_size, num_layers)
        out [B, T, H]   h_n [L, B, H]
          │
          ▼  take last timestep out[:, -1, :]
        last [B, H]
          │
          ▼  Linear(H → 1)
        y_hat [B, 1]

    The hidden state carries memory across the sequence; the linear head
    maps the final hidden representation to a single next-step value.
    """

    rnn: nn.RNN
    fc: nn.Linear
    hidden_size: int
    num_layers: int

    def __init__(
        self,
        input_size: int = 1,
        hidden_size: int = 32,
        num_layers: int = 1,
        output_size: int = 1,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        # batch_first=True → tensors are (batch, seq, feature).
        self.rnn = nn.RNN(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(
        self,
        x: SequenceBatch,
        h: HiddenState | None = None,
    ) -> tuple[Prediction, HiddenState]:
        """Run the RNN over ``x`` and predict from the last timestep.

        Args:
            x: Input window ``(batch, seq_len, 1)``.
            h: Optional initial hidden state ``(num_layers, batch, hidden)``.
               When ``None``, PyTorch starts from zeros.

        Returns:
            ``(prediction, h_n)`` — next-value prediction and final hidden state.
        """
        out: torch.Tensor
        h_n: HiddenState
        out, h_n = self.rnn(x, h)
        # Last timestep summarizes the whole window.
        last: torch.Tensor = out[:, -1, :]
        prediction: Prediction = self.fc(last)
        return prediction, h_n
