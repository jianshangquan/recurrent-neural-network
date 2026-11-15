"""Minimal Adam optimizer for NumPy CharRNN parameters."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from model import CharRNN, Grads


@dataclass
class AdamState:
    m: np.ndarray
    v: np.ndarray


class Adam:
    """Adam over the six CharRNN weight arrays."""

    lr: float
    beta1: float
    beta2: float
    eps: float
    t: int
    states: dict[str, AdamState]

    def __init__(
        self,
        model: CharRNN,
        lr: float = 0.01,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0
        self.states = {
            name: AdamState(m=np.zeros_like(value), v=np.zeros_like(value))
            for name, value in model.state_dict().items()
        }

    def step(self, model: CharRNN, grads: Grads) -> None:
        self.t += 1
        pairs = [
            ("E", model.E, grads.E),
            ("W_xh", model.W_xh, grads.W_xh),
            ("W_hh", model.W_hh, grads.W_hh),
            ("b_h", model.b_h, grads.b_h),
            ("W_hy", model.W_hy, grads.W_hy),
            ("b_y", model.b_y, grads.b_y),
        ]
        for name, param, grad in pairs:
            state = self.states[name]
            state.m = self.beta1 * state.m + (1.0 - self.beta1) * grad
            state.v = self.beta2 * state.v + (1.0 - self.beta2) * (grad * grad)
            m_hat = state.m / (1.0 - self.beta1**self.t)
            v_hat = state.v / (1.0 - self.beta2**self.t)
            param -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
