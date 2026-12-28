"""Compare three-model weighted and stacked FER ensembles on validation data."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

from common.labels import LABEL_TO_INDEX, LABELS

from .data import collect_class_samples, stratified_split
from .io import save_confusion_matrix, write_json, write_predictions_csv
from .metrics import classification_metrics
from .predict import ExpressionPredictor, TTAMode


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", required=True, metavar="NAME=PATH")
    parser.add_argument(
        "--test-predictions",
        action="append",
        required=True,
        metavar="NAME=CSV",
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tta-mode", default="flip_shift")
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def parse_named_paths(values: list[str]) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for value in values:
        name, separator, path = value.partition("=")
        if not separator or not name or not path:
            raise ValueError(f"Expected NAME=PATH, received: {value}")
        result[name] = Path(path)
    return result


def prediction_probabilities(
    predictor: ExpressionPredictor,
    paths: list[Path],
    tta_mode: TTAMode,
) -> np.ndarray:
    predictions = predictor.predict_paths(paths, tta_mode=tta_mode)
    return np.asarray(
        [prediction.probabilities for prediction in predictions],
        dtype=np.float64,
    )


def load_test_probabilities(
    name: str,
    path: Path,
    expected_paths: list[str],
) -> np.ndarray:
    frame = pd.read_csv(path)
    if frame["path"].tolist() != expected_paths:
        raise ValueError(f"Test prediction order mismatch for {name}: {path}")
    return frame[list(LABELS)].to_numpy(dtype=np.float64)


def write_result_predictions(
    output_path: Path,
    root: Path,
    paths: list[Path],
    targets: list[int],
    probabilities: np.ndarray,
) -> None:
    predictions = probabilities.argmax(axis=1)
    rows = []
    for index, path in enumerate(paths):
        predicted = int(predictions[index])
        rows.append(
            {
                "path": path.relative_to(root).as_posix(),
                "target": LABELS[targets[index]],
                "prediction": LABELS[predicted],
                "confidence": f"{probabilities[index, predicted]:.8f}",
                **{
                    label: f"{probabilities[index, class_index]:.8f}"
                    for class_index, label in enumerate(LABELS)
                },
            }
        )
    write_predictions_csv(output_path, rows)


def main() -> None:
    args = parse_args()
    checkpoints = parse_named_paths(args.model)
    cached_test = parse_named_paths(args.test_predictions)
    if len(checkpoints) != 3 or set(checkpoints) != set(cached_test):
        raise ValueError("Provide matching names for exactly three models")
    names = list(checkpoints)
    root = args.data_root.resolve()
    class_samples = collect_class_samples(root, "train")
    _, validation_samples = stratified_split(class_samples, 0.15, args.seed)
    validation_paths = [path for path, _ in validation_samples]
    validation_targets = [LABEL_TO_INDEX[label] for _, label in validation_samples]
    test_samples = [
        (path, label)
        for label in LABELS
        for path in collect_class_samples(root, "test")[label]
    ]
    test_paths = [path for path, _ in test_samples]
    test_targets = [LABEL_TO_INDEX[label] for _, label in test_samples]

    device = torch.device(
        args.device
        or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    tta_mode: TTAMode = args.tta_mode
    validation_probabilities = []
    test_probabilities = []
    for name in names:
        print(f"Validation inference: {name}")
        predictor = ExpressionPredictor(checkpoints[name], device)
        validation_probabilities.append(
            prediction_probabilities(predictor, validation_paths, tta_mode)
        )
        test_probabilities.append(
            load_test_probabilities(
                name,
                cached_test[name],
                [path.relative_to(root).as_posix() for path in test_paths],
            )
        )

    weight_candidates = []
    for first in np.arange(0, 1.0001, 0.05):
        for second in np.arange(0, 1.0001 - first, 0.05):
            third = 1 - first - second
            if third < -1e-9:
                continue
            weight_candidates.append((float(first), float(second), float(max(third, 0))))
    weighted_search = []
    for weights in weight_candidates:
        probabilities = sum(
            weight * model_probabilities
            for weight, model_probabilities in zip(
                weights,
                validation_probabilities,
                strict=True,
            )
        )
        metrics = classification_metrics(
            validation_targets,
            probabilities.argmax(axis=1).tolist(),
        )
        weighted_search.append(
            {
                "weights": dict(zip(names, weights, strict=True)),
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
            }
        )
    best_weighted = max(
        weighted_search,
        key=lambda result: (result["accuracy"], result["macro_f1"]),
    )
    weighted_weights = [best_weighted["weights"][name] for name in names]

    x_validation = np.concatenate(
        [
            *validation_probabilities,
            *[np.log(probabilities + 1e-6) for probabilities in validation_probabilities],
        ],
        axis=1,
    )
    x_test = np.concatenate(
        [
            *test_probabilities,
            *[np.log(probabilities + 1e-6) for probabilities in test_probabilities],
        ],
        axis=1,
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
    stacking_search = []
    fitted = {}
    for regularization in (0.01, 0.1, 1.0, 10.0):
        classifier = LogisticRegression(
            C=regularization,
            max_iter=3000,
            random_state=args.seed,
        )
        score = cross_val_score(
            classifier,
            x_validation,
            np.asarray(validation_targets),
            cv=cv,
            scoring="accuracy",
        ).mean()
        classifier.fit(x_validation, validation_targets)
        fitted[regularization] = classifier
        stacking_search.append(
            {
                "C": regularization,
                "validation_accuracy": float(score),
            }
        )
    best_stacking = max(stacking_search, key=lambda result: result["validation_accuracy"])
    stacking_classifier = fitted[float(best_stacking["C"])]
    stacking_test_probabilities = stacking_classifier.predict_proba(x_test)

    weighted_validation_probabilities = sum(
        weight * probabilities
        for weight, probabilities in zip(
            weighted_weights,
            validation_probabilities,
            strict=True,
        )
    )
    weighted_validation_metrics = classification_metrics(
        validation_targets,
        weighted_validation_probabilities.argmax(axis=1).tolist(),
    )
    weighted_test_probabilities = sum(
        weight * probabilities
        for weight, probabilities in zip(
            weighted_weights,
            test_probabilities,
            strict=True,
        )
    )
    weighted_test_metrics = classification_metrics(
        test_targets,
        weighted_test_probabilities.argmax(axis=1).tolist(),
    )
    stacking_test_metrics = classification_metrics(
        test_targets,
        stacking_test_probabilities.argmax(axis=1).tolist(),
    )
    use_stacking = (
        best_stacking["validation_accuracy"]
        > weighted_validation_metrics["accuracy"]
    )
    chosen_probabilities = (
        stacking_test_probabilities
        if use_stacking
        else weighted_test_probabilities
    )
    chosen_metrics = stacking_test_metrics if use_stacking else weighted_test_metrics

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_dir / "validation_probabilities.npz",
        targets=np.asarray(validation_targets),
        **{
            name: probabilities
            for name, probabilities in zip(
                names,
                validation_probabilities,
                strict=True,
            )
        },
    )
    write_json(output_dir / "weighted_search.json", weighted_search)
    write_json(output_dir / "stacking_search.json", stacking_search)
    write_json(
        output_dir / "final_metrics.json",
        {
            "model_order": names,
            "weighted_weights": dict(zip(names, weighted_weights, strict=True)),
            "weighted_validation": weighted_validation_metrics,
            "weighted_test": weighted_test_metrics,
            "stacking_best_C": best_stacking["C"],
            "stacking_validation_accuracy": best_stacking["validation_accuracy"],
            "stacking_test": stacking_test_metrics,
            "selected_method": "stacking" if use_stacking else "weighted",
            "selected_test": chosen_metrics,
        },
    )
    write_result_predictions(
        output_dir / "test_predictions.csv",
        root,
        test_paths,
        test_targets,
        chosen_probabilities,
    )
    save_confusion_matrix(
        chosen_metrics["confusion_matrix"],
        output_dir / "confusion_matrix_test.png",
        f"FER-2013 selected ensemble (accuracy {chosen_metrics['accuracy']:.2%})",
    )
    print(
        f"Selected: {'stacking' if use_stacking else 'weighted'}; "
        f"test accuracy={chosen_metrics['accuracy']:.4f}, "
        f"macro-F1={chosen_metrics['macro_f1']:.4f}"
    )


if __name__ == "__main__":
    main()
