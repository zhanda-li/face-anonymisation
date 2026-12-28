"""在验证集上融合既有 FER 集成与 HSEmotion+FER 模型。

融合系数只在验证集搜索；读取测试概率并计算测试指标发生在选权之后，确保测试集
不参与模型或权重选择。
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from common.labels import LABELS

from .io import save_confusion_matrix, write_json, write_predictions_csv
from .metrics import classification_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-validation", type=Path, required=True)
    parser.add_argument("--baseline-test-predictions", type=Path, required=True)
    parser.add_argument("--hsemotion-probabilities", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--baseline-weights",
        type=float,
        nargs=3,
        default=(0.40, 0.55, 0.05),
        metavar=("SE", "R18", "EFF"),
    )
    return parser.parse_args()


def load_probability_csv(
    path: Path,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    targets: list[int] = []
    probabilities: list[list[float]] = []
    paths: list[str] = []
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            targets.append(LABELS.index(row["target"]))
            probabilities.append([float(row[label]) for label in LABELS])
            paths.append(row["path"])
    return (
        np.asarray(targets, dtype=np.int64),
        np.asarray(probabilities, dtype=np.float32),
        paths,
    )


def select_fusion_weight(
    targets: np.ndarray,
    baseline: np.ndarray,
    hsemotion: np.ndarray,
) -> tuple[float, list[dict[str, float]]]:
    search: list[dict[str, float]] = []
    for weight in np.linspace(0.0, 1.0, 21):
        probabilities = (1.0 - weight) * baseline + weight * hsemotion
        metrics = classification_metrics(targets, probabilities.argmax(axis=1).tolist())
        search.append(
            {
                "hsemotion_weight": float(weight),
                "baseline_weight": float(1.0 - weight),
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
                "weighted_f1": metrics["weighted_f1"],
                "balanced_score": float(
                    0.5 * metrics["accuracy"] + 0.5 * metrics["macro_f1"]
                ),
            }
        )
    best = max(
        search,
        key=lambda row: (row["balanced_score"], row["accuracy"], row["macro_f1"]),
    )
    return float(best["hsemotion_weight"]), search


def main() -> None:
    args = parse_args()
    baseline = np.load(args.baseline_validation)
    baseline_names = ("se_resnet", "resnet18_mixup", "efficientnet_b0")
    baseline_weights = np.asarray(args.baseline_weights, dtype=np.float64)
    if not np.isclose(baseline_weights.sum(), 1.0):
        raise ValueError("Baseline weights must sum to one")
    baseline_validation_targets = baseline["targets"]
    baseline_validation_probabilities = sum(
        weight * baseline[name]
        for weight, name in zip(
            baseline_weights,
            baseline_names,
            strict=True,
        )
    )
    hsemotion = np.load(args.hsemotion_probabilities)
    hsemotion_validation_targets = hsemotion["validation_targets"]
    if not np.array_equal(
        baseline_validation_targets,
        hsemotion_validation_targets,
    ):
        raise ValueError("Validation targets are not aligned")

    # 以下选权完全发生在测试文件读取之前。
    hsemotion_weight, search = select_fusion_weight(
        baseline_validation_targets,
        baseline_validation_probabilities,
        hsemotion["validation_probabilities"],
    )
    baseline_weight = 1.0 - hsemotion_weight
    best_validation = max(
        search,
        key=lambda row: (row["balanced_score"], row["accuracy"], row["macro_f1"]),
    )

    test_targets, baseline_test_probabilities, test_paths = load_probability_csv(
        args.baseline_test_predictions
    )
    hsemotion_test_targets = hsemotion["test_targets"]
    if not (
        np.array_equal(test_targets, hsemotion_test_targets)
        and len(test_paths) == len(hsemotion["test_probabilities"])
    ):
        raise ValueError("Test predictions are not aligned")
    fused_test_probabilities = (
        baseline_weight * baseline_test_probabilities
        + hsemotion_weight * hsemotion["test_probabilities"]
    )
    test_predictions = fused_test_probabilities.argmax(axis=1)
    test_metrics = classification_metrics(
        test_targets.tolist(),
        test_predictions.tolist(),
    )

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(
        output_dir / "fusion_metrics.json",
        {
            "protocol": "验证集选权，测试集只做固定评估",
            "baseline_weights": {
                name: float(weight)
                for name, weight in zip(
                    baseline_names,
                    baseline_weights,
                    strict=True,
                )
            },
            "fused_weights": {
                "existing_three_model_ensemble": baseline_weight,
                "hsemotion_fer": hsemotion_weight,
            },
            "validation": best_validation,
            "test": test_metrics,
        },
    )
    write_json(output_dir / "fusion_validation_search.json", search)
    rows = []
    for index, path in enumerate(test_paths):
        prediction = int(test_predictions[index])
        rows.append(
            {
                "path": path,
                "target": LABELS[int(test_targets[index])],
                "prediction": LABELS[prediction],
                "confidence": f"{fused_test_probabilities[index, prediction]:.8f}",
                **{
                    label: f"{fused_test_probabilities[index, class_index]:.8f}"
                    for class_index, label in enumerate(LABELS)
                },
            }
        )
    write_predictions_csv(output_dir / "test_predictions.csv", rows)
    save_confusion_matrix(
        test_metrics["confusion_matrix"],
        output_dir / "confusion_matrix_test.png",
        f"HSEmotion+FER ensemble (accuracy {test_metrics['accuracy']:.2%})",
    )
    print(
        f"Selected HSEmotion weight={hsemotion_weight:.2f}; "
        f"validation={best_validation['accuracy']:.4f}/"
        f"{best_validation['macro_f1']:.4f}; "
        f"test={test_metrics['accuracy']:.4f}/{test_metrics['macro_f1']:.4f}"
    )


if __name__ == "__main__":
    main()
