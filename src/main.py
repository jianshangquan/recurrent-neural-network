"""CLI entry: ``train`` or ``predict --steps …``."""

from __future__ import annotations

import argparse
from typing import Literal

from config import PREDICT_STEPS
from predict import predict
from train import train


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(
        description="Simple RNN — sine-wave next-step prediction",
    )
    subparsers = parser.add_subparsers(dest="cmd", required=True)
    subparsers.add_parser("train")
    predict_parser: argparse.ArgumentParser = subparsers.add_parser("predict")
    predict_parser.add_argument(
        "--steps",
        type=int,
        default=PREDICT_STEPS,
        help="number of future steps to forecast (default: %(default)s)",
    )

    args: argparse.Namespace = parser.parse_args()
    command: Literal["train", "predict"] = args.cmd
    if command == "train":
        train()
    else:
        predict(steps=int(args.steps))


if __name__ == "__main__":
    main()
