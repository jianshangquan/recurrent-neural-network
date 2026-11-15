"""CLI entry: ``train`` / ``predict`` with ``--task sine|text``."""

from __future__ import annotations

import argparse
from typing import Literal

from config import DEFAULT_TASK, PREDICT_STEPS, TaskName
from predict import predict
from train import train


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Simple RNN — sine next-step or character-level text",
    )
    subparsers = parser.add_subparsers(dest="cmd", required=True)

    train_parser = subparsers.add_parser("train")
    train_parser.add_argument(
        "--task",
        choices=("sine", "text"),
        default=DEFAULT_TASK,
        help="sine = float series; text = next-character (default: %(default)s)",
    )

    predict_parser = subparsers.add_parser("predict")
    predict_parser.add_argument(
        "--task",
        choices=("sine", "text"),
        default=DEFAULT_TASK,
        help="must match the trained checkpoint task",
    )
    predict_parser.add_argument(
        "--steps",
        type=int,
        default=PREDICT_STEPS,
        help="future steps / characters to generate (default: %(default)s)",
    )
    predict_parser.add_argument(
        "--seed",
        type=str,
        default=None,
        help="text only: optional seed string (default: last seq_len chars of file)",
    )

    args = parser.parse_args()
    command: Literal["train", "predict"] = args.cmd
    task: TaskName = args.task
    if command == "train":
        train(task=task)
    else:
        predict(task=task, steps=int(args.steps), seed=args.seed)


if __name__ == "__main__":
    main()
