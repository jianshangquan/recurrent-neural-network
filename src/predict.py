"""Load NumPy checkpoint and generate text characters."""

from __future__ import annotations

import numpy as np

from config import CKPT_PATH, DATA_PATH, OUTPUT_DIR, PREDICT_STEPS
from dataset import CharVocab, load_text
from model import CharRNN


def _load_model() -> tuple[CharRNN, CharVocab, int]:
    if not CKPT_PATH.exists():
        raise SystemExit(f"no checkpoint at {CKPT_PATH}; run: make train")

    data = np.load(CKPT_PATH, allow_pickle=True)
    vocab_size = int(data["vocab_size"])
    embed_size = int(data["embed_size"])
    hidden_size = int(data["hidden_size"])
    seq_len = int(data["seq_len"])
    chars = data["chars"]

    stoi = {str(ch): i for i, ch in enumerate(chars.tolist())}
    itos = {i: str(ch) for i, ch in enumerate(chars.tolist())}
    vocab = CharVocab(stoi=stoi, itos=itos)

    model = CharRNN(
        vocab_size=vocab_size,
        embed_size=embed_size,
        hidden_size=hidden_size,
    )
    model.load_state_dict(
        {
            "E": data["E"],
            "W_xh": data["W_xh"],
            "W_hh": data["W_hh"],
            "b_h": data["b_h"],
            "W_hy": data["W_hy"],
            "b_y": data["b_y"],
        }
    )
    return model, vocab, seq_len


def predict(steps: int = PREDICT_STEPS, seed: str | None = None) -> None:
    """Generate ``steps`` characters from a seed string (or file tail)."""
    if not DATA_PATH.exists():
        raise SystemExit(f"missing {DATA_PATH}")

    model, vocab, seq_len = _load_model()
    text = load_text(DATA_PATH)
    if seed is None or seed == "":
        seed = text[-seq_len:]
    if len(seed) < seq_len:
        seed = (text[-seq_len:] + seed)[-seq_len:]
    seed = seed[-seq_len:]

    window = vocab.encode(seed).copy()
    generated_ids: list[int] = []

    for _ in range(steps):
        next_id = model.predict_id(window)
        generated_ids.append(next_id)
        window = np.concatenate([window[1:], np.array([next_id], dtype=np.int64)])

    generated = vocab.decode(generated_ids)
    out_path = OUTPUT_DIR / "forecast.txt"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path.write_text(f"SEED:\n{seed}\n\nGENERATED:\n{generated}\n", encoding="utf-8")

    print(f"seed ({seq_len} chars): {seed!r}")
    print(f"generated ({steps} chars): {generated!r}")
    print(f"saved: {out_path}")
