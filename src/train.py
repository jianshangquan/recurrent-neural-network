"""Train SimpleRNN (sine) or CharRNN (text) and save a checkpoint."""

from __future__ import annotations

import platform
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
from torch import Tensor
from torch.optim import Adam

from config import (
    BATCH_SIZE,
    EMBED_SIZE,
    EPOCHS,
    HIDDEN_SIZE,
    LOG_EVERY,
    LR,
    NUM_LAYERS,
    OUTPUT_DIR,
    SEQ_LEN,
    TaskName,
    ckpt_path,
    data_path,
    device,
)
from dataset import load_sine_dataloaders, load_text_dataloaders
from evaluate import evaluate_sine, evaluate_text
from logger import TableRow, TrainLogger, eta, format_elapsed, print_table
from model import CharRNN, SimpleRNN


def train_sine() -> None:
    """Fit ``SimpleRNN`` on sine windows → ``model_sine.pt``."""
    path = data_path("sine")
    if not path.exists():
        raise SystemExit(f"Missing {path}")

    compute_device = device()
    train_loader, test_loader, series = load_sine_dataloaders(
        path=path,
        seq_len=SEQ_LEN,
        batch_size=BATCH_SIZE,
    )

    model = SimpleRNN(hidden_size=HIDDEN_SIZE, num_layers=NUM_LAYERS).to(compute_device)
    loss_function: nn.MSELoss = nn.MSELoss()
    optimizer = Adam(model.parameters(), lr=LR)
    num_parameters = sum(p.numel() for p in model.parameters())

    log_path = OUTPUT_DIR / "train_sine.log"
    logger = TrainLogger(log_path)
    try:
        print_table(
            "Training setup (sine)",
            [
                ("OS", f"{platform.system()} {platform.release()}", platform.platform()),
                ("Device", str(compute_device), "mps / cuda / cpu"),
                ("Task", "sine", "next-value regression"),
                ("Data", str(path), "sine wave time series"),
                ("Series length", str(len(series)), "raw samples in CSV"),
                ("Seq length", str(SEQ_LEN), "input window size"),
                ("Train batches", str(len(train_loader)), "shuffled mini-batches"),
                ("Test batches", str(len(test_loader)), "held-out windows"),
                ("Epochs", str(EPOCHS), "full passes over train set"),
                ("Batch size", str(BATCH_SIZE), "windows per step"),
                ("Optimizer", "Adam", f"lr={LR}"),
                ("Loss", "MSE", "next-step regression"),
                ("Log file", str(log_path), "console + file"),
            ],
            log=logger,
        )
        print_table(
            "Model architecture",
            [
                ("Input", f"(B, {SEQ_LEN}, 1)", "sliding window"),
                ("RNN", f"H={HIDDEN_SIZE}, L={NUM_LAYERS}", "nn.RNN batch_first"),
                ("Output", "Linear(H→1)", "next scalar"),
                ("Parameters", f"{num_parameters:,}", "trainable weights"),
            ],
            log=logger,
        )
        logger()

        train_start = time.perf_counter()
        last_loss = 0.0
        for epoch in range(1, EPOCHS + 1):
            model.train()
            epoch_loss = 0.0
            epoch_count = 0
            for batch_x, batch_y in train_loader:
                batch_x = batch_x.to(compute_device)
                batch_y = batch_y.to(compute_device)
                prediction, _ = model(batch_x)
                loss = loss_function(prediction, batch_y)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                epoch_loss += float(loss.item()) * batch_y.size(0)
                epoch_count += batch_y.size(0)

            last_loss = epoch_loss / max(epoch_count, 1)
            if epoch % LOG_EVERY == 0 or epoch == 1:
                elapsed_s = time.perf_counter() - train_start
                logger(
                    f"epoch {epoch:3d}/{EPOCHS} | train mse {last_loss:.6f} | "
                    f"time {format_elapsed(elapsed_s)} | "
                    f"eta {eta(elapsed_s, epoch, EPOCHS)}"
                )

        test_mse = evaluate_sine(
            model, loss_function, test_loader, compute_device, logger
        )

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        out = ckpt_path("sine")
        torch.save(
            {
                "task": "sine",
                "model": model.cpu().state_dict(),
                "hidden_size": HIDDEN_SIZE,
                "num_layers": NUM_LAYERS,
                "seq_len": SEQ_LEN,
            },
            out,
        )

        elapsed_s = time.perf_counter() - train_start
        logger()
        logger("=" * 60)
        logger("Training complete (sine)")
        logger("=" * 60)
        logger(f"Completed at:     {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        logger(f"Completed time:   {format_elapsed(elapsed_s)}  ({elapsed_s:.1f}s)")
        logger(f"Final train mse:  {last_loss:.6f}")
        logger(f"Test mse:         {test_mse:.6f}")
        logger(f"Checkpoint:       {out}")
        logger("=" * 60)
        logger("Predict with: make predict TASK=sine STEPS=100")
    finally:
        logger.close()


def train_text() -> None:
    """Fit ``CharRNN`` on character windows → ``model_text.pt``."""
    path = data_path("text")
    if not path.exists():
        raise SystemExit(f"Missing {path}")

    compute_device = device()
    train_loader, test_loader, ids, vocab = load_text_dataloaders(
        path=path,
        seq_len=SEQ_LEN,
        batch_size=BATCH_SIZE,
    )

    model = CharRNN(
        vocab_size=vocab.size,
        embed_size=EMBED_SIZE,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
    ).to(compute_device)
    loss_function: nn.CrossEntropyLoss = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=LR)
    num_parameters = sum(p.numel() for p in model.parameters())

    log_path = OUTPUT_DIR / "train_text.log"
    logger = TrainLogger(log_path)
    try:
        print_table(
            "Training setup (text)",
            [
                ("OS", f"{platform.system()} {platform.release()}", platform.platform()),
                ("Device", str(compute_device), "mps / cuda / cpu"),
                ("Task", "text", "next-character classification"),
                ("Data", str(path), "plain text character stream"),
                ("Chars", str(len(ids)), "length of text file"),
                ("Vocab", str(vocab.size), "unique characters"),
                ("Seq length", str(SEQ_LEN), "input window size"),
                ("Train batches", str(len(train_loader)), "shuffled mini-batches"),
                ("Test batches", str(len(test_loader)), "held-out windows"),
                ("Epochs", str(EPOCHS), "full passes over train set"),
                ("Batch size", str(BATCH_SIZE), "windows per step"),
                ("Optimizer", "Adam", f"lr={LR}"),
                ("Loss", "CrossEntropy", "next-char logits"),
                ("Log file", str(log_path), "console + file"),
            ],
            log=logger,
        )
        print_table(
            "Model architecture",
            [
                ("Input", f"(B, {SEQ_LEN})", "character ids"),
                ("Embed", f"E={EMBED_SIZE}", "nn.Embedding"),
                ("RNN", f"H={HIDDEN_SIZE}, L={NUM_LAYERS}", "nn.RNN batch_first"),
                ("Output", f"Linear(H→{vocab.size})", "next-char logits"),
                ("Parameters", f"{num_parameters:,}", "trainable weights"),
            ],
            log=logger,
        )
        logger()

        train_start = time.perf_counter()
        last_loss = 0.0
        last_acc = 0.0
        for epoch in range(1, EPOCHS + 1):
            model.train()
            epoch_loss = 0.0
            epoch_correct = 0
            epoch_count = 0
            batch_x: Tensor
            batch_y: Tensor
            for batch_x, batch_y in train_loader:
                batch_x = batch_x.to(compute_device)
                batch_y = batch_y.to(compute_device)
                logits, _ = model(batch_x)
                loss = loss_function(logits, batch_y)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                epoch_loss += float(loss.item()) * batch_y.size(0)
                epoch_correct += int((logits.argmax(dim=1) == batch_y).sum().item())
                epoch_count += batch_y.size(0)

            last_loss = epoch_loss / max(epoch_count, 1)
            last_acc = epoch_correct / max(epoch_count, 1)
            if epoch % LOG_EVERY == 0 or epoch == 1:
                elapsed_s = time.perf_counter() - train_start
                logger(
                    f"epoch {epoch:3d}/{EPOCHS} | loss {last_loss:.4f} | "
                    f"acc {last_acc:.3f} | time {format_elapsed(elapsed_s)} | "
                    f"eta {eta(elapsed_s, epoch, EPOCHS)}"
                )

        test_loss, test_acc = evaluate_text(
            model, loss_function, test_loader, compute_device, logger
        )

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        out = ckpt_path("text")
        torch.save(
            {
                "task": "text",
                "model": model.cpu().state_dict(),
                "vocab_size": vocab.size,
                "embed_size": EMBED_SIZE,
                "hidden_size": HIDDEN_SIZE,
                "num_layers": NUM_LAYERS,
                "seq_len": SEQ_LEN,
                "stoi": vocab.stoi,
                "itos": vocab.itos,
            },
            out,
        )

        elapsed_s = time.perf_counter() - train_start
        logger()
        logger("=" * 60)
        logger("Training complete (text)")
        logger("=" * 60)
        logger(f"Completed at:     {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        logger(f"Completed time:   {format_elapsed(elapsed_s)}  ({elapsed_s:.1f}s)")
        logger(f"Final train loss: {last_loss:.4f}  acc={last_acc:.3f}")
        logger(f"Test loss:        {test_loss:.4f}  acc={test_acc:.3f}")
        logger(f"Checkpoint:       {out}")
        logger("=" * 60)
        logger("Predict with: make predict TASK=text STEPS=200")
    finally:
        logger.close()


def train(task: TaskName = "sine") -> None:
    """Dispatch to sine or text training."""
    if task == "sine":
        train_sine()
    else:
        train_text()
