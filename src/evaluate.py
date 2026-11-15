"""Held-out next-character loss and accuracy (NumPy)."""

from __future__ import annotations

from dataset import BatchIter
from logger import TrainLogger
from model import CharRNN


def evaluate(
    model: CharRNN,
    test_batches: BatchIter,
    logger: TrainLogger,
) -> tuple[float, float]:
    """Return ``(test_loss, test_accuracy)``."""
    total_loss = 0.0
    total_correct = 0.0
    total_count = 0

    for batch_x, batch_y in test_batches:
        logits, _ = model.forward(batch_x)
        loss, acc, _ = model.loss_and_acc(logits, batch_y)
        n = batch_y.shape[0]
        total_loss += loss * n
        total_correct += acc * n
        total_count += n

    test_loss = total_loss / max(total_count, 1)
    test_acc = total_correct / max(total_count, 1)
    logger()
    logger(f"Test loss:         {test_loss:.6f}")
    logger(f"Test accuracy:     {test_acc:.3f}")
    return test_loss, test_acc
