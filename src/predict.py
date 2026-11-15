"""Load checkpoint and generate text characters."""

from __future__ import annotations

from typing import Any

import torch

from config import CKPT_PATH, DATA_PATH, OUTPUT_DIR, PREDICT_STEPS, device
from dataset import CharVocab, load_text
from model import CharRNN


def _load_checkpoint() -> dict[str, Any]:
    if not CKPT_PATH.exists():
        raise SystemExit(f"no checkpoint at {CKPT_PATH}; run: make train")
    return torch.load(CKPT_PATH, map_location="cpu", weights_only=False)


@torch.no_grad()
def predict(steps: int = PREDICT_STEPS, seed: str | None = None) -> None:
    """Generate ``steps`` characters from a seed string (or file tail)."""
    if not DATA_PATH.exists():
        raise SystemExit(f"missing {DATA_PATH}")

    compute_device = device()
    checkpoint = _load_checkpoint()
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

    text = load_text(DATA_PATH)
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
    out_path = OUTPUT_DIR / "forecast.txt"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path.write_text(f"SEED:\n{seed}\n\nGENERATED:\n{generated}\n", encoding="utf-8")

    print(f"seed ({seq_len} chars): {seed!r}")
    print(f"generated ({steps} chars): {generated!r}")
    print(f"saved: {out_path}")
