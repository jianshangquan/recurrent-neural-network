"""CLI entry: ``train`` or ``predict --steps …``."""

from __future__ import annotations

import argparse
from typing import Literal

from config import PREDICT_STEPS
from predict import predict
from train import train


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Simple RNN (NumPy) — character-level next-char prediction",
    )
    subparsers = parser.add_subparsers(dest="cmd", required=True)
    subparsers.add_parser("train")

    predict_parser = subparsers.add_parser("predict")
    predict_parser.add_argument(
        "--steps",
        type=int,
        default=PREDICT_STEPS,
        help="characters to generate (default: %(default)s)",
    )
    predict_parser.add_argument(
        "--seed",
        type=str,
        default=None,
        help="optional seed string (default: last seq_len chars of file)",
    )

    args = parser.parse_args()
    command: Literal["train", "predict"] = args.cmd
    if command == "train":
        train()
    else:
        predict(steps=int(args.steps), seed=args.seed)


if __name__ == "__main__":
    main()
