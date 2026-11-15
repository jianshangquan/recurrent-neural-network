"""Load sine CSV and build sliding-window sequence tensors."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Annotated, TypeAlias

import torch
from torch.utils.data import DataLoader, TensorDataset

# Shape aliases.
Series: TypeAlias = Annotated[torch.Tensor, "shape [N] float32 — 1D time series"]
Windows: TypeAlias = Annotated[
    torch.Tensor,
    "shape [M, seq_len, 1] float32 — input windows",
]
Targets: TypeAlias = Annotated[
    torch.Tensor,
    "shape [M, 1] float32 — next value after each window",
]


def load_series(path: Path) -> Series:
    """Return a 1D float32 tensor from a CSV with a ``value`` column."""
    values: list[float] = []
    with path.open(encoding="utf-8", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        row: dict[str, str | None]
        for row in reader:
            values.append(float(row["value"]))
    return torch.tensor(values, dtype=torch.float32)


def make_windows(series: Series, seq_len: int) -> tuple[Windows, Targets]:
    """Build overlapping windows: ``series[i:i+T] → series[i+T]``.

    For a series of length ``N`` and window ``T``, you get ``N - T`` examples.
    """
    if series.ndim != 1:
        raise ValueError(f"expected 1D series, got shape {tuple(series.shape)}")
    if len(series) <= seq_len:
        raise ValueError(
            f"series length {len(series)} must be > seq_len {seq_len}"
        )

    windows: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    index: int
    for index in range(len(series) - seq_len):
        windows.append(series[index : index + seq_len])
        targets.append(series[index + seq_len].unsqueeze(0))

    x: Windows = torch.stack(windows).unsqueeze(-1)  # [M, T, 1]
    y: Targets = torch.stack(targets)  # [M, 1]
    return x, y


def load_dataloaders(
    path: Path,
    seq_len: int,
    batch_size: int,
    train_ratio: float = 0.8,
) -> tuple[DataLoader, DataLoader, Series]:
    """Load CSV → windows → 80/20 train/test DataLoaders.

    Returns:
        ``(train_loader, test_loader, full_series)`` — full series is kept
        for evaluation plots / seed windows at predict time.
    """
    series: Series = load_series(path)
    x: Windows
    y: Targets
    x, y = make_windows(series, seq_len)

    split: int = int(len(x) * train_ratio)
    train_ds = TensorDataset(x[:split], y[:split])
    test_ds = TensorDataset(x[split:], y[split:])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader, series
