"""Minimal Adam optimizer for NumPy CharRNN parameters."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from model import CharRNN, ParameterGradients


@dataclass
class AdamMomentState:
    first_moment: np.ndarray
    second_moment: np.ndarray


class Adam:
    """Adam over the six CharRNN weight arrays."""

    learning_rate: float
    beta1: float
    beta2: float
    epsilon: float
    step_count: int
    moment_states: dict[str, AdamMomentState]

    def __init__(
        self,
        model: CharRNN,
        lr: float = 0.01,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        self.learning_rate = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = eps
        self.step_count = 0
        self.moment_states = {
            name: AdamMomentState(
                first_moment=np.zeros_like(value),
                second_moment=np.zeros_like(value),
            )
            for name, value in model.state_dict().items()
        }

    def step(self, model: CharRNN, gradients: ParameterGradients) -> None:
        self.step_count += 1
        parameter_gradient_pairs = [
            (
                "embedding_weights",
                model.embedding_weights,
                gradients.embedding_weights,
            ),
            (
                "input_to_hidden_weights",
                model.input_to_hidden_weights,
                gradients.input_to_hidden_weights,
            ),
            (
                "hidden_to_hidden_weights",
                model.hidden_to_hidden_weights,
                gradients.hidden_to_hidden_weights,
            ),
            ("hidden_bias", model.hidden_bias, gradients.hidden_bias),
            (
                "hidden_to_output_weights",
                model.hidden_to_output_weights,
                gradients.hidden_to_output_weights,
            ),
            ("output_bias", model.output_bias, gradients.output_bias),
        ]
        for name, parameter, gradient in parameter_gradient_pairs:
            moment_state = self.moment_states[name]
            moment_state.first_moment = (
                self.beta1 * moment_state.first_moment
                + (1.0 - self.beta1) * gradient
            )
            moment_state.second_moment = (
                self.beta2 * moment_state.second_moment
                + (1.0 - self.beta2) * (gradient * gradient)
            )
            first_moment_corrected = moment_state.first_moment / (
                1.0 - self.beta1**self.step_count
            )
            second_moment_corrected = moment_state.second_moment / (
                1.0 - self.beta2**self.step_count
            )
            parameter -= (
                self.learning_rate
                * first_moment_corrected
                / (np.sqrt(second_moment_corrected) + self.epsilon)
            )
