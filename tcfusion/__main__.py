"""Command line entry point for TcFusion."""

import argparse
from pathlib import Path

import torch

from .engine import Config, predict_csv, train_csv
from .models import MODES


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="tcfusion", description="Predict superconducting Tc in kelvin")
    actions = parser.add_subparsers(dest="action", required=True)
    train = actions.add_parser("train", help="Fit one model or compare all three")
    infer = actions.add_parser("predict", help="Apply saved models to unlabeled samples")
    for command in (train, infer):
        command.add_argument("--data", required=True, type=Path, help="UTF-8 CSV file")
        command.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
        command.add_argument("--batch-size", default=192, type=int)
        command.add_argument("--threads", default=2, type=int, help="PyTorch CPU threads")
    train.add_argument("--out", type=Path, required=True, help="New run directory")
    train.add_argument("--model", choices=(*MODES, "all"), default="all")
    train.add_argument("--split-by", choices=("formula", "system"), default="formula")
    train.add_argument("--epochs", type=int, default=60)
    train.add_argument("--seed", type=int, default=2023)
    infer.add_argument("--weights", type=Path, nargs="+", required=True, help="One or more .npz files")
    infer.add_argument("--out", type=Path, required=True, help="New predictions CSV")
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    try:
        if args.action == "train":
            cfg = Config(args.epochs, args.batch_size, args.seed, args.split_by, args.device)
            train_csv(args.data, args.model, args.out, cfg)
        else:
            cfg = Config(batch_size=args.batch_size, device=args.device)
            predict_csv(args.data, args.weights, args.out, cfg)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
