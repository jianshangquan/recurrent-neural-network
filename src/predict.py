"""Load NumPy checkpoint and generate text characters."""

from __future__ import annotations

import numpy as np

from config import CKPT_PATH, DATA_PATH, OUTPUT_DIR, PREDICT_STEPS
from dataset import CharVocab, load_text
from model import CharRNN


def _load_model() -> tuple[CharRNN, CharVocab, int]:
    if not CKPT_PATH.exists():
        raise SystemExit(f"no checkpoint at {CKPT_PATH}; run: make train")

    checkpoint = np.load(CKPT_PATH, allow_pickle=True)
    vocab_size = int(checkpoint["vocab_size"])
    embed_size = int(checkpoint["embed_size"])
    hidden_size = int(checkpoint["hidden_size"])
    seq_len = int(checkpoint["seq_len"])
    characters = checkpoint["chars"]

    string_to_id = {str(character): index for index, character in enumerate(characters.tolist())}
    id_to_string = {index: str(character) for index, character in enumerate(characters.tolist())}
    vocab = CharVocab(stoi=string_to_id, itos=id_to_string)

    model = CharRNN(
        vocab_size=vocab_size,
        embed_size=embed_size,
        hidden_size=hidden_size,
    )
    model.load_state_dict(
        {
            "embedding_weights": checkpoint["embedding_weights"],
            "input_to_hidden_weights": checkpoint["input_to_hidden_weights"],
            "hidden_to_hidden_weights": checkpoint["hidden_to_hidden_weights"],
            "hidden_bias": checkpoint["hidden_bias"],
            "hidden_to_output_weights": checkpoint["hidden_to_output_weights"],
            "output_bias": checkpoint["output_bias"],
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
        next_character_id = model.predict_id(window)
        generated_ids.append(next_character_id)
        window = np.concatenate(
            [window[1:], np.array([next_character_id], dtype=np.int64)]
        )

    generated = vocab.decode(generated_ids)
    output_path = OUTPUT_DIR / "forecast.txt"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        f"SEED:\n{seed}\n\nGENERATED:\n{generated}\n",
        encoding="utf-8",
    )

    print(f"seed ({seq_len} chars): {seed!r}")
    print(f"generated ({steps} chars): {generated!r}")
    print(f"saved: {output_path}")
