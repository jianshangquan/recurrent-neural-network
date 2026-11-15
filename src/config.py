"""Paths and hyperparameters."""

from __future__ import annotations

from pathlib import Path
from typing import Final, Literal

import torch

ROOT: Final[Path] = Path(__file__).resolve().parents[1]
SINE_PATH: Final[Path] = ROOT / "dataset" / "sine" / "sine_wave.csv"
TEXT_PATH: Final[Path] = ROOT / "dataset" / "text" / "sample.txt"
OUTPUT_DIR: Final[Path] = ROOT / "output"

# Default task. Override with CLI: ``train --task text``.
TaskName = Literal["sine", "text"]
DEFAULT_TASK: Final[TaskName] = "sine"

# Sequence: look at SEQ_LEN past tokens/values → predict the next one.
SEQ_LEN: Final[int] = 20
HIDDEN_SIZE: Final[int] = 64
NUM_LAYERS: Final[int] = 1
EMBED_SIZE: Final[int] = 32  # text only: character embedding dim

EPOCHS: Final[int] = 100
BATCH_SIZE: Final[int] = 32
LR: Final[float] = 0.01
LOG_EVERY: Final[int] = 10

# How many future steps to roll out when predicting.
PREDICT_STEPS: Final[int] = 100


def ckpt_path(task: TaskName) -> Path:
    """Return ``output/model_sine.pt`` or ``output/model_text.pt``."""
    return OUTPUT_DIR / f"model_{task}.pt"


def data_path(task: TaskName) -> Path:
    """Return the dataset file for ``task``."""
    return SINE_PATH if task == "sine" else TEXT_PATH


def device() -> torch.device:
    """Return preferred compute device: MPS → CUDA → CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
