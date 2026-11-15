"""Load plain text and build sliding-window NumPy batches."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class CharVocab:
    """Character ↔ id maps built from a text corpus."""

    stoi: dict[str, int]
    itos: dict[int, str]

    @property
    def size(self) -> int:
        return len(self.stoi)

    def encode(self, text: str) -> np.ndarray:
        unknown = self.stoi.get("?", 0)
        return np.array(
            [self.stoi.get(ch, unknown) for ch in text],
            dtype=np.int64,
        )

    def decode(self, ids: list[int] | np.ndarray) -> str:
        if isinstance(ids, np.ndarray):
            ids = ids.tolist()
        return "".join(self.itos[int(i)] for i in ids)


def build_char_vocab(text: str) -> CharVocab:
    """Sorted unique characters → contiguous ids."""
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for ch, i in stoi.items()}
    return CharVocab(stoi=stoi, itos=itos)


def load_text(path: Path) -> str:
    """Read a UTF-8 text file (used as a character stream)."""
    return path.read_text(encoding="utf-8")


def make_windows(
    series: np.ndarray,
    seq_len: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build overlapping windows: ``series[i:i+T] → series[i+T]``."""
    if series.ndim != 1:
        raise ValueError(f"expected 1D series, got shape {series.shape}")
    if len(series) <= seq_len:
        raise ValueError(
            f"series length {len(series)} must be > seq_len {seq_len}"
        )

    windows = np.stack(
        [series[i : i + seq_len] for i in range(len(series) - seq_len)]
    )
    targets = series[seq_len:]
    return windows.astype(np.int64), targets.astype(np.int64)


@dataclass
class BatchIter:
    """Simple mini-batch iterator over ``(x, y)`` arrays."""

    x: np.ndarray
    y: np.ndarray
    batch_size: int
    shuffle: bool
    rng: np.random.Generator

    def __iter__(self):
        n = len(self.x)
        order = np.arange(n)
        if self.shuffle:
            self.rng.shuffle(order)
        for start in range(0, n, self.batch_size):
            idx = order[start : start + self.batch_size]
            yield self.x[idx], self.y[idx]

    def __len__(self) -> int:
        return int(np.ceil(len(self.x) / self.batch_size))


def load_splits(
    path: Path,
    seq_len: int,
    batch_size: int,
    train_ratio: float = 0.8,
    seed: int = 0,
) -> tuple[BatchIter, BatchIter, np.ndarray, CharVocab]:
    """Text → train/test batch iterators + full ids + vocab."""
    text = load_text(path)
    if not text.strip():
        raise ValueError(f"empty text file: {path}")
    vocab = build_char_vocab(text)
    ids = vocab.encode(text)
    x, y = make_windows(ids, seq_len)

    split = int(len(x) * train_ratio)
    rng = np.random.default_rng(seed)
    train = BatchIter(x[:split], y[:split], batch_size, shuffle=True, rng=rng)
    test = BatchIter(
        x[split:],
        y[split:],
        batch_size,
        shuffle=False,
        rng=np.random.default_rng(seed + 1),
    )
    return train, test, ids, vocab
