"""Evaluate one frozen expression model on the official FER-2013 test split."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from common.labels import LABEL_TO_INDEX, LABELS

from .data import collect_class_samples
from .io import save_confusion_matrix, save_prediction_grid, write_json, write_predictions_csv
from .metrics import classification_metrics
from .predict import ExpressionPredictor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("outputs/expression/baseline_cnn/checkpoints/best_model.pt"),
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--test-dir", default="test")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/expression/baseline_cnn/evaluation"),
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", default=None)
    parser.add_argument("--tta", action="store_true", help="Average original and flipped images.")
    parser.add_argument(
        "--tta-mode",
        choices=("none", "flip", "flip_shift", "flip_rotate"),
        default=None,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(
        args.device
        or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    predictor = ExpressionPredictor(args.checkpoint, device)
    checkpoint = torch.load(
        args.checkpoint,
        map_location="cpu",
        weights_only=False,
    )
    checkpoint_config = checkpoint["config"]
    if args.test_dir == "test":
        args.test_dir = checkpoint_config["data"]["test_dir"]
    class_samples = collect_class_samples(
        args.data_root.resolve(),
        args.test_dir,
    )
    paths = [path for label in LABELS for path in class_samples[label]]
    targets = [LABEL_TO_INDEX[label] for label in LABELS for _ in class_samples[label]]
    results = predictor.predict_paths(
        paths,
        batch_size=args.batch_size,
        horizontal_flip_tta=args.tta,
        tta_mode=args.tta_mode,
    )
    predictions = [LABEL_TO_INDEX[result.label] for result in results]
    metrics = classification_metrics(targets, predictions)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "metrics.json", metrics)
    rows = []
    for path, target, result in zip(paths, targets, results, strict=True):
        rows.append(
            {
                "path": path.relative_to(args.data_root.resolve()).as_posix(),
                "target": LABELS[target],
                "prediction": result.label,
                "confidence": f"{result.confidence:.8f}",
                **{
                    label: f"{result.probabilities[index]:.8f}"
                    for index, label in enumerate(LABELS)
                },
            }
        )
    write_predictions_csv(args.output_dir / "predictions.csv", rows)
    save_confusion_matrix(
        metrics["confusion_matrix"],
        args.output_dir / "confusion_matrix.png",
        f"FER-2013 test confusion matrix (accuracy {metrics['accuracy']:.2%})",
    )
    save_prediction_grid(
        [
            (
                path,
                LABELS[target],
                result.label,
                result.confidence,
                target == LABEL_TO_INDEX[result.label],
            )
            for path, target, result in zip(paths, targets, results, strict=True)
        ],
        args.output_dir / "predictions_grid.png",
    )
    print(
        f"accuracy={metrics['accuracy']:.4f}, "
        f"macro-F1={metrics['macro_f1']:.4f}, "
        f"weighted-F1={metrics['weighted_f1']:.4f}"
    )


if __name__ == "__main__":
    main()
