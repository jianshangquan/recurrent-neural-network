"""Held-out next-character loss and accuracy."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from logger import TrainLogger
from model import CharRNN


@torch.no_grad()
def evaluate(
    model: CharRNN,
    loss_function: nn.CrossEntropyLoss,
    test_loader: DataLoader,
    compute_device: torch.device,
    logger: TrainLogger,
) -> tuple[float, float]:
    """Return ``(test_loss, test_accuracy)`` for next-character prediction."""
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_count = 0

    for batch_x, batch_y in test_loader:
        batch_x = batch_x.to(compute_device)
        batch_y = batch_y.to(compute_device)
        logits, _ = model(batch_x)
        loss = loss_function(logits, batch_y)
        total_loss += float(loss.item()) * batch_y.size(0)
        total_correct += int((logits.argmax(dim=1) == batch_y).sum().item())
        total_count += batch_y.size(0)

    test_loss = total_loss / max(total_count, 1)
    test_acc = total_correct / max(total_count, 1)
    logger()
    logger(f"Test loss:         {test_loss:.6f}")
    logger(f"Test accuracy:     {test_acc:.3f}")
    return test_loss, test_acc
