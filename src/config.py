"""Paths and hyperparameters."""

from __future__ import annotations

from pathlib import Path
from typing import Final

import torch

ROOT: Final[Path] = Path(__file__).resolve().parents[1]
DATA_PATH: Final[Path] = ROOT / "dataset" / "text" / "sample.txt"
OUTPUT_DIR: Final[Path] = ROOT / "output"
CKPT_PATH: Final[Path] = OUTPUT_DIR / "model.pt"

# Sequence: look at SEQ_LEN past characters → predict the next one.
SEQ_LEN: Final[int] = 20
HIDDEN_SIZE: Final[int] = 64
NUM_LAYERS: Final[int] = 1
EMBED_SIZE: Final[int] = 32

EPOCHS: Final[int] = 100
BATCH_SIZE: Final[int] = 32
LR: Final[float] = 0.01
LOG_EVERY: Final[int] = 10

# How many future characters to generate when predicting.
PREDICT_STEPS: Final[int] = 100


def device() -> torch.device:
    """Return preferred compute device: MPS → CUDA → CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
