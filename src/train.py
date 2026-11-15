"""Train SimpleRNN on a sine wave and save a checkpoint."""

from __future__ import annotations

import platform
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
from torch import Tensor
from torch.optim import Adam
from torch.utils.data import DataLoader

from config import (
    BATCH_SIZE,
    CKPT_PATH,
    DATA_PATH,
    EPOCHS,
    HIDDEN_SIZE,
    LOG_EVERY,
    LR,
    NUM_LAYERS,
    OUTPUT_DIR,
    SEQ_LEN,
    device,
)
from dataset import load_dataloaders
from evaluate import evaluate_test
from logger import TableRow, TrainLogger, eta, format_elapsed, print_table
from model import SimpleRNN
from predict import RnnCheckpoint


def train() -> None:
    """Fit ``SimpleRNN`` on sine windows and write ``CKPT_PATH`` + train log.

    Pipeline:

    1. Load CSV → sliding windows of length ``SEQ_LEN``
    2. Split 80% train / 20% test
    3. Build RNN + MSE loss + Adam
    4. Train for ``EPOCHS`` (mini-batches)
    5. Evaluate on held-out windows + save plot
    6. Save checkpoint
    """
    if not DATA_PATH.exists():
        raise SystemExit(f"Missing {DATA_PATH}")

    compute_device: torch.device = device()
    train_loader: DataLoader
    test_loader: DataLoader
    train_loader, test_loader, series = load_dataloaders(
        path=DATA_PATH,
        seq_len=SEQ_LEN,
        batch_size=BATCH_SIZE,
    )

    model: SimpleRNN = SimpleRNN(
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
    ).to(compute_device)
    loss_function: nn.MSELoss = nn.MSELoss()
    optimizer: Adam = Adam(model.parameters(), lr=LR)
    num_parameters: int = sum(p.numel() for p in model.parameters())

    training_log_path: Path = OUTPUT_DIR / "train.log"
    logger: TrainLogger = TrainLogger(training_log_path)

    try:
        setup_rows: list[TableRow] = [
            ("OS", f"{platform.system()} {platform.release()}", platform.platform()),
            ("Device", str(compute_device), "mps / cuda / cpu"),
            ("Data", str(DATA_PATH), "sine wave time series"),
            ("Series length", str(len(series)), "raw samples in CSV"),
            ("Seq length", str(SEQ_LEN), "input window size"),
            ("Train batches", str(len(train_loader)), "shuffled mini-batches"),
            ("Test batches", str(len(test_loader)), "held-out windows"),
            ("Epochs", str(EPOCHS), "full passes over train set"),
            ("Batch size", str(BATCH_SIZE), "windows per step"),
            ("Optimizer", "Adam", f"lr={LR}"),
            ("Loss", "MSE", "next-step regression"),
            ("Log every", str(LOG_EVERY), "epochs between progress lines"),
            ("Log file", str(training_log_path), "console + file training log"),
        ]
        print_table("Training setup", setup_rows, log=logger)

        architecture_rows: list[TableRow] = [
            ("Input", f"(B, {SEQ_LEN}, 1)", "sliding window"),
            ("RNN", f"H={HIDDEN_SIZE}, L={NUM_LAYERS}", "nn.RNN batch_first"),
            ("Output", "Linear(H→1)", "next scalar"),
            ("Parameters", f"{num_parameters:,}", "trainable weights"),
        ]
        print_table("Model architecture", architecture_rows, log=logger)
        logger()

        train_start: float = time.perf_counter()
        last_loss: float = 0.0
        epoch: int
        for epoch in range(1, EPOCHS + 1):
            model.train()
            epoch_loss: float = 0.0
            epoch_count: int = 0

            batch_x: Tensor
            batch_y: Tensor
            for batch_x, batch_y in train_loader:
                batch_x = batch_x.to(compute_device)
                batch_y = batch_y.to(compute_device)

                prediction: Tensor
                prediction, _ = model(batch_x)
                loss: Tensor = loss_function(prediction, batch_y)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                epoch_loss += float(loss.item()) * batch_y.size(0)
                epoch_count += batch_y.size(0)

            last_loss = epoch_loss / max(epoch_count, 1)

            if epoch % LOG_EVERY == 0 or epoch == 1:
                elapsed_s: float = time.perf_counter() - train_start
                elapsed: str = format_elapsed(elapsed_s)
                remaining: str = eta(elapsed_s, epoch, EPOCHS)
                logger(
                    f"epoch {epoch:3d}/{EPOCHS} | train mse {last_loss:.6f} | "
                    f"time {elapsed} | eta {remaining}"
                )

        test_mse: float = evaluate_test(
            model=model,
            loss_function=loss_function,
            test_loader=test_loader,
            compute_device=compute_device,
            logger=logger,
        )

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        checkpoint: RnnCheckpoint = {
            "model": model.cpu().state_dict(),
            "hidden_size": HIDDEN_SIZE,
            "num_layers": NUM_LAYERS,
            "seq_len": SEQ_LEN,
        }
        torch.save(checkpoint, CKPT_PATH)

        elapsed_s = time.perf_counter() - train_start
        elapsed = format_elapsed(elapsed_s)
        finished_at: str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        logger()
        logger("=" * 60)
        logger("Training complete")
        logger("=" * 60)
        logger(f"Completed at:     {finished_at}")
        logger(f"Completed time:   {elapsed}  ({elapsed_s:.1f}s)")
        logger(f"Final train mse:  {last_loss:.6f}")
        logger(f"Test mse:         {test_mse:.6f}")
        logger(f"Epochs:           {EPOCHS}")
        logger(f"Checkpoint:       {CKPT_PATH}")
        logger(f"Training log:     {training_log_path}")
        logger("=" * 60)
        logger("Predict with: make predict STEPS=100")
    finally:
        logger.close()
