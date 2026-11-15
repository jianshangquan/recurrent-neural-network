"""Load checkpoint and roll out forecasts (sine) or generate text."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import torch
from torch import Tensor

from config import (
    PREDICT_STEPS,
    OUTPUT_DIR,
    TaskName,
    ckpt_path,
    data_path,
    device,
)
from dataset import CharVocab, load_series, load_text
from model import CharRNN, SimpleRNN


def _load_checkpoint(task: TaskName) -> dict[str, Any]:
    path = ckpt_path(task)
    if not path.exists():
        raise SystemExit(f"no checkpoint at {path}; run: make train TASK={task}")
    return torch.load(path, map_location="cpu", weights_only=False)


@torch.no_grad()
def predict_sine(steps: int = PREDICT_STEPS) -> None:
    """Seed from the last sine window and generate ``steps`` future values."""
    path = data_path("sine")
    if not path.exists():
        raise SystemExit(f"missing {path}")

    compute_device = device()
    checkpoint = _load_checkpoint("sine")
    seq_len = int(checkpoint["seq_len"])
    model = SimpleRNN(
        hidden_size=int(checkpoint["hidden_size"]),
        num_layers=int(checkpoint["num_layers"]),
    ).to(compute_device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    series = load_series(path)
    window = series[-seq_len:].clone()
    generated: list[float] = []

    for _ in range(steps):
        x = window.view(1, seq_len, 1).to(compute_device)
        y_hat, _ = model(x)
        next_value = float(y_hat.item())
        generated.append(next_value)
        window = torch.cat([window[1:], torch.tensor([next_value])])

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_path = OUTPUT_DIR / "forecast_sine.png"
    history = series[-seq_len * 2 :]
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


@torch.no_grad()
def predict_text(steps: int = PREDICT_STEPS, seed: str | None = None) -> None:
    """Generate ``steps`` characters from a seed string (or file tail)."""
    path = data_path("text")
    if not path.exists():
        raise SystemExit(f"missing {path}")

    compute_device = device()
    checkpoint = _load_checkpoint("text")
    seq_len = int(checkpoint["seq_len"])
    stoi: dict[str, int] = checkpoint["stoi"]
    itos: dict[int, str] = {int(k): v for k, v in checkpoint["itos"].items()}
    vocab = CharVocab(stoi=stoi, itos=itos)

    model = CharRNN(
        vocab_size=int(checkpoint["vocab_size"]),
        embed_size=int(checkpoint["embed_size"]),
        hidden_size=int(checkpoint["hidden_size"]),
        num_layers=int(checkpoint["num_layers"]),
    ).to(compute_device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    text = load_text(path)
    if seed is None or seed == "":
        seed = text[-seq_len:]
    if len(seed) < seq_len:
        seed = (text[-seq_len:] + seed)[-seq_len:]
    seed = seed[-seq_len:]

    window = vocab.encode(seed).clone()
    generated_ids: list[int] = []

    for _ in range(steps):
        x = window.view(1, seq_len).to(compute_device)
        logits, _ = model(x)
        # Greedy decode (argmax). Swap for multinomial for more variety.
        next_id = int(logits.argmax(dim=1).item())
        generated_ids.append(next_id)
        window = torch.cat([window[1:], torch.tensor([next_id], dtype=torch.long)])

    generated = vocab.decode(generated_ids)
    out_path = OUTPUT_DIR / "forecast_text.txt"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path.write_text(f"SEED:\n{seed}\n\nGENERATED:\n{generated}\n", encoding="utf-8")

    print(f"seed ({seq_len} chars): {seed!r}")
    print(f"generated ({steps} chars): {generated!r}")
    print(f"saved: {out_path}")


def predict(
    task: TaskName = "sine",
    steps: int = PREDICT_STEPS,
    seed: str | None = None,
) -> None:
    """Dispatch to sine forecast or text generation."""
    if task == "sine":
        predict_sine(steps=steps)
    else:
        predict_text(steps=steps, seed=seed)
