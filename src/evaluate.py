"""Held-out MSE and a comparison plot of predictions vs targets."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.data import DataLoader

from config import OUTPUT_DIR
from logger import TrainLogger
from model import SimpleRNN


@torch.no_grad()
def evaluate_test(
    model: SimpleRNN,
    loss_function: nn.MSELoss,
    test_loader: DataLoader,
    compute_device: torch.device,
    logger: TrainLogger,
) -> float:
    """Compute test MSE and write ``output/prediction.png``."""
    model.eval()
    total_loss: float = 0.0
    total_count: int = 0
    preds: list[Tensor] = []
    targets: list[Tensor] = []

    batch_x: Tensor
    batch_y: Tensor
    for batch_x, batch_y in test_loader:
        batch_x = batch_x.to(compute_device)
        batch_y = batch_y.to(compute_device)
        prediction: Tensor
        prediction, _ = model(batch_x)
        loss: Tensor = loss_function(prediction, batch_y)
        total_loss += float(loss.item()) * batch_y.size(0)
        total_count += batch_y.size(0)
        preds.append(prediction.cpu())
        targets.append(batch_y.cpu())

    test_mse: float = total_loss / max(total_count, 1)
    all_preds: Tensor = torch.cat(preds).squeeze(-1)
    all_targets: Tensor = torch.cat(targets).squeeze(-1)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_path: Path = OUTPUT_DIR / "prediction.png"
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(all_targets.numpy(), label="actual", linewidth=1.5)
    ax.plot(all_preds.numpy(), label="predicted", linewidth=1.5, alpha=0.85)
    ax.set_title(f"Test next-step prediction (MSE={test_mse:.6f})")
    ax.set_xlabel("test window index")
    ax.set_ylabel("value")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(plot_path, dpi=120)
    plt.close(fig)

    logger()
    logger(f"Test MSE:          {test_mse:.6f}")
    logger(f"Prediction plot:   {plot_path}")
    return test_mse
