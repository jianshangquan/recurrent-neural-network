"""Vanilla RNN heads: next scalar (sine) or next character (text)."""

from __future__ import annotations

from typing import Annotated, TypeAlias

import torch
import torch.nn as nn

HiddenState: TypeAlias = Annotated[
    torch.Tensor,
    "shape (num_layers, batch, hidden_size) float32",
]


class SimpleRNN(nn.Module):
    """Scalar sequence → next scalar (sine regression).

        x  [B, T, 1]
          │
          ▼  nn.RNN(input_size=1, hidden_size, num_layers)
        out [B, T, H]
          │
          ▼  out[:, -1, :] → Linear(H → 1)
        y_hat [B, 1]
    """

    rnn: nn.RNN
    fc: nn.Linear
    hidden_size: int
    num_layers: int

    def __init__(
        self,
        input_size: int = 1,
        hidden_size: int = 64,
        num_layers: int = 1,
        output_size: int = 1,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.rnn = nn.RNN(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(
        self,
        x: torch.Tensor,
        h: HiddenState | None = None,
    ) -> tuple[torch.Tensor, HiddenState]:
        out: torch.Tensor
        h_n: HiddenState
        out, h_n = self.rnn(x, h)
        prediction = self.fc(out[:, -1, :])
        return prediction, h_n


class CharRNN(nn.Module):
    """Character ids → next-character logits (text).

        ids  [B, T]  long
          │
          ▼  Embedding(vocab → E)
        emb  [B, T, E]
          │
          ▼  nn.RNN(E, H, L)
        out  [B, T, H]
          │
          ▼  out[:, -1, :] → Linear(H → vocab)
        logits [B, vocab]
    """

    embed: nn.Embedding
    rnn: nn.RNN
    fc: nn.Linear
    vocab_size: int
    embed_size: int
    hidden_size: int
    num_layers: int

    def __init__(
        self,
        vocab_size: int,
        embed_size: int = 32,
        hidden_size: int = 64,
        num_layers: int = 1,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_size = embed_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.embed = nn.Embedding(vocab_size, embed_size)
        self.rnn = nn.RNN(
            input_size=embed_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(
        self,
        x: torch.Tensor,
        h: HiddenState | None = None,
    ) -> tuple[torch.Tensor, HiddenState]:
        """``x`` is integer character ids ``(batch, seq_len)``."""
        emb: torch.Tensor = self.embed(x)
        out: torch.Tensor
        h_n: HiddenState
        out, h_n = self.rnn(emb, h)
        logits: torch.Tensor = self.fc(out[:, -1, :])
        return logits, h_n
