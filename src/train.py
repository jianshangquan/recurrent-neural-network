"""Train NumPy CharRNN on text and save ``output/model.npz``."""

from __future__ import annotations

import platform
import time
from datetime import datetime

import numpy as np

from config import (
    BATCH_SIZE,
    CKPT_PATH,
    DATA_PATH,
    EMBED_SIZE,
    EPOCHS,
    HIDDEN_SIZE,
    LOG_EVERY,
    LR,
    OUTPUT_DIR,
    SEQ_LEN,
)
from dataset import load_splits
from evaluate import evaluate
from logger import TrainLogger, eta, format_elapsed, print_table
from model import CharRNN
from optim import Adam


def train() -> None:
    """Fit ``CharRNN`` with Adam + BPTT (no PyTorch)."""
    if not DATA_PATH.exists():
        raise SystemExit(f"Missing {DATA_PATH}")

    train_batches, test_batches, ids, vocab = load_splits(
        path=DATA_PATH,
        seq_len=SEQ_LEN,
        batch_size=BATCH_SIZE,
    )

    model = CharRNN(
        vocab_size=vocab.size,
        embed_size=EMBED_SIZE,
        hidden_size=HIDDEN_SIZE,
    )
    optimizer = Adam(model, lr=LR)

    log_path = OUTPUT_DIR / "train.log"
    logger = TrainLogger(log_path)
    try:
        print_table(
            "Training setup",
            [
                ("OS", f"{platform.system()} {platform.release()}", platform.platform()),
                ("Backend", "NumPy", "no PyTorch — manual BPTT"),
                ("Data", str(DATA_PATH), "plain text character stream"),
                ("Chars", str(len(ids)), "length of text file"),
                ("Vocab", str(vocab.size), "unique characters"),
                ("Seq length", str(SEQ_LEN), "input window size"),
                ("Train batches", str(len(train_batches)), "shuffled mini-batches"),
                ("Test batches", str(len(test_batches)), "held-out windows"),
                ("Epochs", str(EPOCHS), "full passes over train set"),
                ("Batch size", str(BATCH_SIZE), "windows per step"),
                ("Optimizer", "Adam", f"lr={LR} (NumPy)"),
                ("Loss", "softmax CE", "next-char (last timestep)"),
                ("Log file", str(log_path), "console + file"),
            ],
            log=logger,
        )
        print_table(
            "Model architecture",
            [
                ("Input", f"(B, {SEQ_LEN})", "character ids"),
                ("Embed", f"E={EMBED_SIZE}", "table E[V, E]"),
                ("RNN", f"H={HIDDEN_SIZE}", "hidden=tanh(x@Wih + h@Whh + b)"),
                ("Output", f"Linear(H→{vocab.size})", "logits = hidden @ Who + b"),
                ("Parameters", f"{model.num_parameters:,}", "trainable weights"),
            ],
            log=logger,
        )
        logger()

        train_start = time.perf_counter()
        last_loss = 0.0
        last_acc = 0.0
        for epoch in range(1, EPOCHS + 1):
            epoch_loss = 0.0
            epoch_correct = 0.0
            epoch_count = 0

            for batch_x, batch_y in train_batches:
                logits, cache = model.forward(batch_x)
                loss, acc, logit_gradients = model.loss_and_acc(logits, batch_y)
                gradients = model.backward(cache, logit_gradients)
                optimizer.step(model, gradients)

                n = batch_y.shape[0]
                epoch_loss += loss * n
                epoch_correct += acc * n
                epoch_count += n

            last_loss = epoch_loss / max(epoch_count, 1)
            last_acc = epoch_correct / max(epoch_count, 1)
            if epoch % LOG_EVERY == 0 or epoch == 1:
                elapsed_s = time.perf_counter() - train_start
                logger(
                    f"epoch {epoch:3d}/{EPOCHS} | loss {last_loss:.4f} | "
                    f"acc {last_acc:.3f} | time {format_elapsed(elapsed_s)} | "
                    f"eta {eta(elapsed_s, epoch, EPOCHS)}"
                )

        test_loss, test_acc = evaluate(model, test_batches, logger)

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        # Store vocab as parallel arrays (npz-friendly).
        chars = np.array(
            [vocab.itos[i] for i in range(vocab.size)],
            dtype=object,
        )
        np.savez(
            CKPT_PATH,
            **model.state_dict(),
            vocab_size=np.int64(vocab.size),
            embed_size=np.int64(EMBED_SIZE),
            hidden_size=np.int64(HIDDEN_SIZE),
            seq_len=np.int64(SEQ_LEN),
            chars=chars,
        )

        elapsed_s = time.perf_counter() - train_start
        logger()
        logger("=" * 60)
        logger("Training complete")
        logger("=" * 60)
        logger(f"Completed at:     {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        logger(f"Completed time:   {format_elapsed(elapsed_s)}  ({elapsed_s:.1f}s)")
        logger(f"Final train loss: {last_loss:.4f}  acc={last_acc:.3f}")
        logger(f"Test loss:        {test_loss:.4f}  acc={test_acc:.3f}")
        logger(f"Checkpoint:       {CKPT_PATH}")
        logger("=" * 60)
        logger("Predict with: make predict STEPS=200")
    finally:
        logger.close()
