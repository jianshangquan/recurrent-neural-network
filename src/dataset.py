"""Load sine CSV or plain text and build sliding-window tensors."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, TypeAlias

import torch
from torch.utils.data import DataLoader, TensorDataset

Series: TypeAlias = Annotated[torch.Tensor, "shape [N] float32 — 1D time series"]
CharIds: TypeAlias = Annotated[torch.Tensor, "shape [N] long — character ids"]


@dataclass(frozen=True)
class CharVocab:
    """Character ↔ id maps built from a text corpus."""

    stoi: dict[str, int]
    itos: dict[int, str]

    @property
    def size(self) -> int:
        return len(self.stoi)

    def encode(self, text: str) -> CharIds:
        unknown = self.stoi.get("?", 0)
        return torch.tensor(
            [self.stoi.get(ch, unknown) for ch in text],
            dtype=torch.long,
        )

    def decode(self, ids: list[int] | torch.Tensor) -> str:
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        return "".join(self.itos[int(i)] for i in ids)


def build_char_vocab(text: str) -> CharVocab:
    """Sorted unique characters → contiguous ids."""
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for ch, i in stoi.items()}
    return CharVocab(stoi=stoi, itos=itos)


def load_series(path: Path) -> Series:
    """Return a 1D float32 tensor from a CSV with a ``value`` column."""
    values: list[float] = []
    with path.open(encoding="utf-8", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        for row in reader:
            values.append(float(row["value"]))
    return torch.tensor(values, dtype=torch.float32)


def load_text(path: Path) -> str:
    """Read a UTF-8 text file (used as a character stream)."""
    return path.read_text(encoding="utf-8")


def make_windows(
    series: torch.Tensor,
    seq_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build overlapping windows: ``series[i:i+T] → series[i+T]``.

    Works for float series (sine) or long ids (text).
    """
    if series.ndim != 1:
        raise ValueError(f"expected 1D series, got shape {tuple(series.shape)}")
    if len(series) <= seq_len:
        raise ValueError(
            f"series length {len(series)} must be > seq_len {seq_len}"
        )

    windows: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    for index in range(len(series) - seq_len):
        windows.append(series[index : index + seq_len])
        targets.append(series[index + seq_len])

    x = torch.stack(windows)
    y = torch.stack(targets)
    return x, y


def load_sine_dataloaders(
    path: Path,
    seq_len: int,
    batch_size: int,
    train_ratio: float = 0.8,
) -> tuple[DataLoader, DataLoader, Series]:
    """CSV → float windows ``(B, T, 1)`` / targets ``(B, 1)``."""
    series = load_series(path)
    x, y = make_windows(series, seq_len)
    x = x.unsqueeze(-1)  # [M, T, 1]
    y = y.unsqueeze(-1)  # [M, 1]

    split = int(len(x) * train_ratio)
    train_loader = DataLoader(
        TensorDataset(x[:split], y[:split]),
        batch_size=batch_size,
        shuffle=True,
    )
    test_loader = DataLoader(
        TensorDataset(x[split:], y[split:]),
        batch_size=batch_size,
        shuffle=False,
    )
    return train_loader, test_loader, series


def load_text_dataloaders(
    path: Path,
    seq_len: int,
    batch_size: int,
    train_ratio: float = 0.8,
) -> tuple[DataLoader, DataLoader, CharIds, CharVocab]:
    """Text → char-id windows ``(B, T)`` / next-id targets ``(B,)``."""
    text = load_text(path)
    if not text.strip():
        raise ValueError(f"empty text file: {path}")
    vocab = build_char_vocab(text)
    ids = vocab.encode(text)
    x, y = make_windows(ids, seq_len)

    split = int(len(x) * train_ratio)
    train_loader = DataLoader(
        TensorDataset(x[:split], y[:split]),
        batch_size=batch_size,
        shuffle=True,
    )
    test_loader = DataLoader(
        TensorDataset(x[split:], y[split:]),
        batch_size=batch_size,
        shuffle=False,
    )
    return train_loader, test_loader, ids, vocab


# Back-compat alias used by older sine-only call sites.
load_dataloaders = load_sine_dataloaders
