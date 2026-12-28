"""Compare deterministic TTA strategies on the held-out validation split."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import cast

import torch

from common.labels import LABEL_TO_INDEX

from .data import collect_class_samples, stratified_split
from .io import write_json
from .metrics import classification_metrics
from .predict import ExpressionPredictor, TTAMode


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument(
        "--modes",
        default="none,flip,flip_shift,flip_rotate",
        help="Comma-separated TTA modes.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    device = torch.device(
        args.device
        or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    predictor = ExpressionPredictor(args.checkpoint, device)
    class_samples = collect_class_samples(
        args.data_root.resolve(),
        config["data"]["train_dir"],
    )
    _, validation_samples = stratified_split(
        class_samples,
        validation_fraction=float(config["data"]["validation_fraction"]),
        seed=int(config["seed"]),
    )
    paths = [path for path, _ in validation_samples]
    targets = [LABEL_TO_INDEX[label] for _, label in validation_samples]
    results: dict[str, object] = {}
    for raw_mode in args.modes.split(","):
        mode = raw_mode.strip()
        predictions = predictor.predict_paths(
            paths,
            batch_size=args.batch_size,
            tta_mode=cast(TTAMode, mode),
        )
        metrics = classification_metrics(
            targets,
            [LABEL_TO_INDEX[prediction.label] for prediction in predictions],
        )
        results[mode] = metrics
        print(
            f"{mode}: accuracy={metrics['accuracy']:.4f}, "
            f"macro-F1={metrics['macro_f1']:.4f}, "
            f"weighted-F1={metrics['weighted_f1']:.4f}"
        )
    write_json(args.output, results)


if __name__ == "__main__":
    main()
