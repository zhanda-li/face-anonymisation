"""Tune a two-model FER ensemble on validation data and evaluate it once on test."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from common.labels import LABEL_TO_INDEX, LABELS

from .data import collect_class_samples, stratified_split
from .io import save_confusion_matrix, write_json
from .metrics import classification_metrics
from .predict import ExpressionPredictor, TTAMode


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        action="append",
        required=True,
        metavar="NAME=CHECKPOINT",
        help="Exactly two named model checkpoints.",
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tta-mode", default="flip_shift")
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def parse_models(values: list[str]) -> dict[str, Path]:
    models: dict[str, Path] = {}
    for value in values:
        name, separator, path = value.partition("=")
        if not separator or not name or not path:
            raise ValueError(f"Expected NAME=CHECKPOINT, received: {value}")
        models[name] = Path(path)
    if len(models) != 2:
        raise ValueError("The current ensemble evaluator expects exactly two models")
    return models


def probabilities(
    predictor: ExpressionPredictor,
    paths: list[Path],
    tta_mode: TTAMode,
) -> np.ndarray:
    predictions = predictor.predict_paths(paths, tta_mode=tta_mode)
    return np.asarray(
        [prediction.probabilities for prediction in predictions],
        dtype=np.float64,
    )


def write_predictions(
    path: Path,
    paths: list[Path],
    root: Path,
    targets: list[int],
    probability_rows: np.ndarray,
) -> None:
    predictions = probability_rows.argmax(axis=1)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "path",
                "target",
                "prediction",
                "confidence",
                *LABELS,
            ],
        )
        writer.writeheader()
        for index, image_path in enumerate(paths):
            prediction = int(predictions[index])
            writer.writerow(
                {
                    "path": image_path.relative_to(root).as_posix(),
                    "target": LABELS[targets[index]],
                    "prediction": LABELS[prediction],
                    "confidence": f"{probability_rows[index, prediction]:.8f}",
                    **{
                        label: f"{probability_rows[index, class_index]:.8f}"
                        for class_index, label in enumerate(LABELS)
                    },
                }
            )


def main() -> None:
    args = parse_args()
    models = parse_models(args.model)
    device = torch.device(
        args.device
        or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    root = args.data_root.resolve()
    class_samples = collect_class_samples(root, "train")
    _, validation_samples = stratified_split(
        class_samples,
        0.15,
        args.seed,
    )
    validation_paths = [path for path, _ in validation_samples]
    validation_targets = [LABEL_TO_INDEX[label] for _, label in validation_samples]
    test_classes = collect_class_samples(root, "test")
    test_paths = [
        path
        for label in LABELS
        for path in test_classes[label]
    ]
    test_targets = [
        LABEL_TO_INDEX[label]
        for label in LABELS
        for _ in test_classes[label]
    ]

    names = list(models)
    predictors = [
        ExpressionPredictor(models[name], device)
        for name in names
    ]
    tta_mode: TTAMode = args.tta_mode
    validation_probabilities = [
        probabilities(predictor, validation_paths, tta_mode)
        for predictor in predictors
    ]
    search = []
    for first_weight in np.linspace(0, 1, 21):
        combined = (
            first_weight * validation_probabilities[0]
            + (1 - first_weight) * validation_probabilities[1]
        )
        metrics = classification_metrics(
            validation_targets,
            combined.argmax(axis=1).tolist(),
        )
        search.append(
            {
                "first_model_weight": float(first_weight),
                "second_model_weight": float(1 - first_weight),
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
            }
        )
    best = max(search, key=lambda row: (row["accuracy"], row["macro_f1"]))
    first_weight = float(best["first_model_weight"])
    second_weight = float(best["second_model_weight"])
    print(f"Selected weights: {names[0]}={first_weight:.2f}, {names[1]}={second_weight:.2f}")

    test_probabilities = [
        probabilities(predictor, test_paths, tta_mode)
        for predictor in predictors
    ]
    combined_test = first_weight * test_probabilities[0] + second_weight * test_probabilities[1]
    test_metrics = classification_metrics(
        test_targets,
        combined_test.argmax(axis=1).tolist(),
    )
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "validation_search.json", search)
    write_json(
        output_dir / "ensemble_metrics.json",
        {
            "models": {
                name: str(path) for name, path in models.items()
            },
            "weights": {
                names[0]: first_weight,
                names[1]: second_weight,
            },
            "tta_mode": tta_mode,
            "validation": best,
            "test": test_metrics,
        },
    )
    write_predictions(
        output_dir / "test_predictions.csv",
        test_paths,
        root,
        test_targets,
        combined_test,
    )
    save_confusion_matrix(
        test_metrics["confusion_matrix"],
        output_dir / "confusion_matrix_test.png",
        f"FER-2013 two-model ensemble (accuracy {test_metrics['accuracy']:.2%})",
    )
    print(
        f"Test: accuracy={test_metrics['accuracy']:.4f}, "
        f"macro-F1={test_metrics['macro_f1']:.4f}, "
        f"weighted-F1={test_metrics['weighted_f1']:.4f}"
    )


if __name__ == "__main__":
    main()
