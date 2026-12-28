"""Evaluate original/anonymized expression preservation with one fixed model."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch

from common.labels import LABEL_TO_INDEX

from .io import save_confusion_matrix, write_json, write_predictions_csv
from .metrics import paired_consistency_metrics
from .predict import ExpressionPredictor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--data-root",
        type=Path,
        required=True,
        help="Root used to resolve both original_path and anonymized_path.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", default=None)
    parser.add_argument("--tta", action="store_true", help="Average original and flipped images.")
    parser.add_argument(
        "--tta-mode",
        choices=("none", "flip", "flip_shift", "flip_rotate"),
        default=None,
    )
    return parser.parse_args()


def read_pairs(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    required = {"sample_id", "original_path", "anonymized_path", "label"}
    if rows and not required.issubset(rows[0]):
        missing = sorted(required - set(rows[0]))
        raise ValueError(f"Pair manifest is missing columns: {missing}")
    seen: set[str] = set()
    for index, row in enumerate(rows, start=2):
        sample_id = row["sample_id"]
        if sample_id in seen:
            raise ValueError(f"Duplicate sample_id at line {index}: {sample_id}")
        seen.add(sample_id)
        if row["label"] not in LABEL_TO_INDEX:
            raise ValueError(f"Unknown label at line {index}: {row['label']}")
    if not rows:
        raise ValueError("Pair manifest contains no rows")
    return rows


def resolve(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (root / path)


def main() -> None:
    args = parse_args()
    pairs = read_pairs(args.manifest)
    data_root = args.data_root.resolve()
    original_paths = [resolve(data_root, row["original_path"]) for row in pairs]
    anonymized_paths = [resolve(data_root, row["anonymized_path"]) for row in pairs]
    missing = [
        path
        for path in [*original_paths, *anonymized_paths]
        if not path.is_file()
    ]
    if missing:
        preview = "\n".join(str(path) for path in missing[:10])
        raise FileNotFoundError(
            f"{len(missing)} paired images are missing. First paths:\n{preview}"
        )

    device = torch.device(
        args.device
        or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    predictor = ExpressionPredictor(args.checkpoint, device)
    original_results = predictor.predict_paths(
        original_paths,
        batch_size=args.batch_size,
        horizontal_flip_tta=args.tta,
        tta_mode=args.tta_mode,
    )
    anonymized_results = predictor.predict_paths(
        anonymized_paths,
        batch_size=args.batch_size,
        horizontal_flip_tta=args.tta,
        tta_mode=args.tta_mode,
    )
    targets = [LABEL_TO_INDEX[row["label"]] for row in pairs]
    original_predictions = [LABEL_TO_INDEX[result.label] for result in original_results]
    anonymized_predictions = [
        LABEL_TO_INDEX[result.label] for result in anonymized_results
    ]
    metrics = paired_consistency_metrics(
        targets,
        original_predictions,
        anonymized_predictions,
        [result.confidence for result in original_results],
        [result.confidence for result in anonymized_results],
    )
    metrics["sample_count"] = len(pairs)
    write_json(args.output_dir / "paired_metrics.json", metrics)

    rows = []
    for pair, original, anonymized in zip(
        pairs,
        original_results,
        anonymized_results,
        strict=True,
    ):
        rows.append(
            {
                "sample_id": pair["sample_id"],
                "label": pair["label"],
                "original_path": pair["original_path"],
                "anonymized_path": pair["anonymized_path"],
                "original_prediction": original.label,
                "original_confidence": f"{original.confidence:.8f}",
                "anonymized_prediction": anonymized.label,
                "anonymized_confidence": f"{anonymized.confidence:.8f}",
                "consistent": original.label == anonymized.label,
            }
        )
    write_predictions_csv(args.output_dir / "paired_predictions.csv", rows)
    save_confusion_matrix(
        metrics["original_metrics"]["confusion_matrix"],
        args.output_dir / "confusion_matrix_original.png",
        "Original faces: expression confusion matrix",
    )
    save_confusion_matrix(
        metrics["anonymized_metrics"]["confusion_matrix"],
        args.output_dir / "confusion_matrix_anonymized.png",
        "Anonymized faces: expression confusion matrix",
    )
    print(
        f"consistency={metrics['expression_consistency_rate']:.4f}, "
        f"original accuracy={metrics['original_metrics']['accuracy']:.4f}, "
        f"anonymized accuracy={metrics['anonymized_metrics']['accuracy']:.4f}"
    )


if __name__ == "__main__":
    main()
