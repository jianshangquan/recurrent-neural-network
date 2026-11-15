"""Load checkpoint and roll out multi-step predictions."""

from __future__ import annotations

from typing import TypedDict

import matplotlib.pyplot as plt
import torch
from torch import Tensor

from config import CKPT_PATH, DATA_PATH, OUTPUT_DIR, PREDICT_STEPS, SEQ_LEN, device
from dataset import load_series
from model import SimpleRNN


class RnnCheckpoint(TypedDict):
    """Saved training artifacts needed for inference."""

    model: dict[str, Tensor]
    hidden_size: int
    num_layers: int
    seq_len: int


@torch.no_grad()
def predict(steps: int = PREDICT_STEPS) -> None:
    """Seed from the last training window and generate ``steps`` future values."""
    if not CKPT_PATH.exists():
        raise SystemExit(f"no checkpoint at {CKPT_PATH}; run make train first")
    if not DATA_PATH.exists():
        raise SystemExit(f"missing {DATA_PATH}")

    compute_device: torch.device = device()
    checkpoint: RnnCheckpoint = torch.load(
        CKPT_PATH,
        map_location="cpu",
        weights_only=True,
    )
    seq_len: int = int(checkpoint["seq_len"])
    model: SimpleRNN = SimpleRNN(
        hidden_size=int(checkpoint["hidden_size"]),
        num_layers=int(checkpoint["num_layers"]),
    ).to(compute_device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    series: Tensor = load_series(DATA_PATH)
    # Seed window = last seq_len points of the recorded series.
    window: Tensor = series[-seq_len:].clone()
    generated: list[float] = []

    step: int
    for step in range(steps):
        x: Tensor = window.view(1, seq_len, 1).to(compute_device)
        y_hat: Tensor
        y_hat, _ = model(x)
        next_value: float = float(y_hat.item())
        generated.append(next_value)
        # Slide window: drop oldest, append prediction.
        window = torch.cat([window[1:], torch.tensor([next_value])])

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_path = OUTPUT_DIR / "forecast.png"
    history: Tensor = series[-seq_len * 2 :]  # show a bit of context
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(range(len(history)), history.numpy(), label="history", linewidth=1.5)
    forecast_x = range(len(history), len(history) + steps)
    ax.plot(forecast_x, generated, label="forecast", linewidth=1.5)
    ax.axvline(len(history) - 0.5, color="gray", linestyle="--", linewidth=1)
    ax.set_title(f"Autoregressive forecast ({steps} steps)")
    ax.set_xlabel("time index")
    ax.set_ylabel("value")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(plot_path, dpi=120)
    plt.close(fig)

    preview = ", ".join(f"{v:.3f}" for v in generated[:8])
    suffix = "..." if steps > 8 else ""
    print(f"forecast ({steps} steps): [{preview}{suffix}]")
    print(f"plot: {plot_path}")
