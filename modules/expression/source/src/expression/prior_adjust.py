"""Tune class-prior logit adjustment on validation and evaluate test once."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common.labels import LABEL_TO_INDEX, LABELS

from .data import collect_class_samples
from .io import save_confusion_matrix, write_json, write_predictions_csv
from .metrics import classification_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation-probabilities", type=Path, required=True)
    parser.add_argument("--validation-model", action="append", required=True)
    parser.add_argument("--test-predictions", action="append", required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--first-weight", type=float, default=0.55)
    return parser.parse_args()


def load_cached_test(
    values: list[str],
    root: Path,
    first_weight: float,
) -> tuple[list[Path], np.ndarray]:
    frames = []
    expected_paths: list[str] | None = None
    for value in values:
        name, separator, path = value.partition("=")
        if not separator:
            raise ValueError(f"Expected NAME=CSV, received: {value}")
        frame = pd.read_csv(path)
        paths = frame["path"].tolist()
        if expected_paths is None:
            expected_paths = paths
        elif paths != expected_paths:
            raise ValueError(f"Prediction order mismatch for {name}")
        frames.append(frame[list(LABELS)].to_numpy(dtype=np.float64))
    if len(frames) != 2:
        raise ValueError("Exactly two cached test prediction files are required")
    return (
        [root / path for path in expected_paths or []],
        first_weight * frames[0] + (1 - first_weight) * frames[1],
    )


def write_predictions(
    path: Path,
    root: Path,
    image_paths: list[Path],
    probabilities: np.ndarray,
) -> None:
    targets = [LABEL_TO_INDEX[path.parent.name] for path in image_paths]
    predictions = probabilities.argmax(axis=1)
    rows = []
    for index, image_path in enumerate(image_paths):
        predicted = int(predictions[index])
        rows.append(
            {
                "path": image_path.relative_to(root).as_posix(),
                "target": LABELS[targets[index]],
                "prediction": LABELS[predicted],
                "confidence": f"{probabilities[index, predicted]:.8f}",
                **{
                    label: f"{probabilities[index, class_index]:.8f}"
                    for class_index, label in enumerate(LABELS)
                },
            }
        )
    write_predictions_csv(path, rows)
    return targets


def main() -> None:
    args = parse_args()
    cached = np.load(args.validation_probabilities)
    names = args.validation_model
    if len(names) != 2 or any(name not in cached.files for name in names):
        raise ValueError("Validation cache must contain the two requested model arrays")
    validation_probabilities = (
        args.first_weight * cached[names[0]]
        + (1 - args.first_weight) * cached[names[1]]
    )
    validation_targets = cached["targets"].tolist()
    root = args.data_root.resolve()
    train_classes = collect_class_samples(root, "train")
    train_counts = np.asarray(
        [len(train_classes[label]) for label in LABELS],
        dtype=np.float64,
    )
    train_prior = train_counts / train_counts.sum()
    log_prior = np.log(train_prior + 1e-12)
    search = []
    for gamma in np.linspace(-1.0, 1.0, 81):
        adjusted_logits = np.log(validation_probabilities + 1e-12) - gamma * log_prior
        predictions = adjusted_logits.argmax(axis=1)
        metrics = classification_metrics(validation_targets, predictions.tolist())
        search.append(
            {
                "gamma": float(gamma),
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
            }
        )
    best = max(search, key=lambda row: (row["accuracy"], row["macro_f1"]))

    test_paths, test_probabilities = load_cached_test(
        args.test_predictions,
        root,
        args.first_weight,
    )
    adjusted_test = np.exp(
        np.log(test_probabilities + 1e-12) - float(best["gamma"]) * log_prior
    )
    adjusted_test /= adjusted_test.sum(axis=1, keepdims=True)
    targets = [LABEL_TO_INDEX[path.parent.name] for path in test_paths]
    test_metrics = classification_metrics(targets, adjusted_test.argmax(axis=1).tolist())
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "validation_search.json", search)
    write_json(
        output_dir / "adjusted_metrics.json",
        {
            "selected_gamma": best["gamma"],
            "validation": best,
            "test": test_metrics,
            "train_prior": dict(zip(LABELS, train_prior.tolist(), strict=True)),
        },
    )
    write_predictions(
        output_dir / "test_predictions.csv",
        root,
        test_paths,
        adjusted_test,
    )
    save_confusion_matrix(
        test_metrics["confusion_matrix"],
        output_dir / "confusion_matrix_test.png",
        f"FER-2013 prior-adjusted ensemble (accuracy {test_metrics['accuracy']:.2%})",
    )
    print(
        f"gamma={best['gamma']:.3f}, validation accuracy={best['accuracy']:.4f}, "
        f"test accuracy={test_metrics['accuracy']:.4f}, "
        f"macro-F1={test_metrics['macro_f1']:.4f}"
    )


if __name__ == "__main__":
    main()
