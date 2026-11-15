"""From-scratch CharRNN in NumPy (no PyTorch).

Forward (one window → next-char logits):

    ids  [B, T]
      │
      ▼  Embedding  E[ids]
    emb  [B, T, E]
      │
      ▼  for t = 0 .. T-1:
      │      h_t = tanh( emb_t @ W_xh + h_{t-1} @ W_hh + b_h )
      │
      ▼  logits = h_T @ W_hy + b_y     [B, V]

Training uses last-timestep cross-entropy + BPTT through the window.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class Grads:
    """Parameter gradients matching ``CharRNN`` fields."""

    E: np.ndarray
    W_xh: np.ndarray
    W_hh: np.ndarray
    b_h: np.ndarray
    W_hy: np.ndarray
    b_y: np.ndarray


class CharRNN:
    """Vanilla character RNN with manual forward / backward."""

    vocab_size: int
    embed_size: int
    hidden_size: int
    E: np.ndarray
    W_xh: np.ndarray
    W_hh: np.ndarray
    b_h: np.ndarray
    W_hy: np.ndarray
    b_y: np.ndarray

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

        self.E = rng.normal(0.0, 0.01, size=(vocab_size, embed_size)).astype(np.float64)
        self.W_xh = xavier(embed_size, hidden_size)
        self.W_hh = xavier(hidden_size, hidden_size)
        self.b_h = np.zeros(hidden_size, dtype=np.float64)
        self.W_hy = xavier(hidden_size, vocab_size)
        self.b_y = np.zeros(vocab_size, dtype=np.float64)

    @property
    def num_parameters(self) -> int:
        return int(
            self.E.size
            + self.W_xh.size
            + self.W_hh.size
            + self.b_h.size
            + self.W_hy.size
            + self.b_y.size
        )

    def forward(
        self,
        ids: np.ndarray,
        h0: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Return ``(logits [B,V], cache)`` for last-timestep prediction.

        Args:
            ids: character ids ``(batch, seq_len)`` int
            h0: optional initial hidden ``(batch, hidden)``
        """
        if ids.ndim != 2:
            raise ValueError(f"expected ids shape (B, T), got {ids.shape}")
        batch, seq_len = ids.shape
        if h0 is None:
            h = np.zeros((batch, self.hidden_size), dtype=np.float64)
        else:
            h = h0.astype(np.float64)

        emb_seq: list[np.ndarray] = []
        pre_seq: list[np.ndarray] = []
        h_seq: list[np.ndarray] = [h]

        t: int
        for t in range(seq_len):
            emb_t = self.E[ids[:, t]]  # (B, E)
            pre_t = emb_t @ self.W_xh + h @ self.W_hh + self.b_h
            h = np.tanh(pre_t)
            emb_seq.append(emb_t)
            pre_seq.append(pre_t)
            h_seq.append(h)

        logits = h @ self.W_hy + self.b_y
        cache: dict[str, Any] = {
            "ids": ids,
            "emb_seq": emb_seq,
            "pre_seq": pre_seq,
            "h_seq": h_seq,
            "logits": logits,
        }
        return logits, cache

    def loss_and_acc(
        self,
        logits: np.ndarray,
        targets: np.ndarray,
    ) -> tuple[float, float, np.ndarray]:
        """Softmax cross-entropy + accuracy; also returns ``d_logits``."""
        # Stable softmax
        shifted = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(shifted)
        probs = exp / exp.sum(axis=1, keepdims=True)

        batch = targets.shape[0]
        row = np.arange(batch)
        loss = float(-np.log(probs[row, targets] + 1e-12).mean())
        acc = float((probs.argmax(axis=1) == targets).mean())

        d_logits = probs.copy()
        d_logits[row, targets] -= 1.0
        d_logits /= batch
        return loss, acc, d_logits

    def backward(self, cache: dict[str, Any], d_logits: np.ndarray) -> Grads:
        """BPTT from last-timestep ``d_logits`` into all parameters."""
        ids: np.ndarray = cache["ids"]
        emb_seq: list[np.ndarray] = cache["emb_seq"]
        pre_seq: list[np.ndarray] = cache["pre_seq"]
        h_seq: list[np.ndarray] = cache["h_seq"]
        batch, seq_len = ids.shape

        d_E = np.zeros_like(self.E)
        d_W_xh = np.zeros_like(self.W_xh)
        d_W_hh = np.zeros_like(self.W_hh)
        d_b_h = np.zeros_like(self.b_h)
        d_W_hy = h_seq[-1].T @ d_logits
        d_b_y = d_logits.sum(axis=0)

        # Gradient into final hidden state, then walk backward through time.
        d_h = d_logits @ self.W_hy.T

        t: int
        for t in reversed(range(seq_len)):
            # h = tanh(pre)  →  d_pre = d_h * (1 - h^2)
            h_t = h_seq[t + 1]
            d_pre = d_h * (1.0 - h_t * h_t)
            emb_t = emb_seq[t]
            h_prev = h_seq[t]

            d_W_xh += emb_t.T @ d_pre
            d_W_hh += h_prev.T @ d_pre
            d_b_h += d_pre.sum(axis=0)

            d_emb = d_pre @ self.W_xh.T
            # Scatter embedding grads into rows of E.
            np.add.at(d_E, ids[:, t], d_emb)

            d_h = d_pre @ self.W_hh.T  # into previous hidden

        return Grads(
            E=d_E,
            W_xh=d_W_xh,
            W_hh=d_W_hh,
            b_h=d_b_h,
            W_hy=d_W_hy,
            b_y=d_b_y,
        )

    def step(self, grads: Grads, lr: float) -> None:
        """SGD parameter update."""
        self.E -= lr * grads.E
        self.W_xh -= lr * grads.W_xh
        self.W_hh -= lr * grads.W_hh
        self.b_h -= lr * grads.b_h
        self.W_hy -= lr * grads.W_hy
        self.b_y -= lr * grads.b_y

    def predict_id(self, ids: np.ndarray) -> int:
        """Greedy next-char id for a single window ``(1, T)`` or ``(T,)``."""
        if ids.ndim == 1:
            ids = ids[None, :]
        logits, _ = self.forward(ids)
        return int(logits[0].argmax())

    def state_dict(self) -> dict[str, np.ndarray]:
        return {
            "E": self.E,
            "W_xh": self.W_xh,
            "W_hh": self.W_hh,
            "b_h": self.b_h,
            "W_hy": self.W_hy,
            "b_y": self.b_y,
        }

    def load_state_dict(self, state: dict[str, np.ndarray]) -> None:
        self.E = np.asarray(state["E"], dtype=np.float64)
        self.W_xh = np.asarray(state["W_xh"], dtype=np.float64)
        self.W_hh = np.asarray(state["W_hh"], dtype=np.float64)
        self.b_h = np.asarray(state["b_h"], dtype=np.float64)
        self.W_hy = np.asarray(state["W_hy"], dtype=np.float64)
        self.b_y = np.asarray(state["b_y"], dtype=np.float64)
