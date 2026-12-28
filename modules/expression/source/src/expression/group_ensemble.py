"""按模型家族平均概率，并在验证集选择家族权重。"""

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
    parser.add_argument(
        "--group",
        action="append",
        required=True,
        metavar="GROUP=MEMBER1,MEMBER2",
        help="按家族分组；同一家族内使用等权概率平均。",
    )
    parser.add_argument(
        "--validation-member",
        action="append",
        required=True,
        metavar="MEMBER=NPZ",
    )
    parser.add_argument(
        "--test-member",
        action="append",
        required=True,
        metavar="MEMBER=CSV",
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default=None, help="保留统一 CLI；本脚本只读取缓存。")
    return parser.parse_args()


def parse_assignments(values: list[str]) -> dict[str, str]:
    result: dict[str, str] = {}
    for value in values:
        name, separator, path = value.partition("=")
        if not separator or not name or not path:
            raise ValueError(f"期望 NAME=VALUE，收到：{value}")
        result[name] = path
    return result


def parse_groups(values: list[str]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for value in values:
        name, separator, members = value.partition("=")
        member_names = [member.strip() for member in members.split(",") if member.strip()]
        if not separator or not name or not member_names:
            raise ValueError(f"模型家族至少需要一个成员：{value}")
        groups[name] = member_names
    if not 2 <= len(groups) <= 4:
        raise ValueError("模型家族数量必须为 2 到 4 个")
    return groups


def load_validation_member(path: Path, member_name: str) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path) as data:
        targets = data["targets"]
        # 本项目新缓存使用 probabilities；旧三模型缓存按成员名保存概率矩阵。
        probabilities = data["probabilities"] if "probabilities" in data else data[member_name]
    return np.asarray(probabilities, dtype=np.float64), np.asarray(targets)


def load_test_member(path: Path, expected_paths: list[str]) -> np.ndarray:
    frame = pd.read_csv(path)
    if frame["path"].tolist() != expected_paths:
        raise ValueError(f"测试预测顺序不一致：{path}")
    return frame[list(LABELS)].to_numpy(dtype=np.float64)


def average_members(values: list[np.ndarray]) -> np.ndarray:
    """家族内等权平均，减少从同一模型谱系中挑选偶然最优 checkpoint 的风险。"""
    first_shape = values[0].shape
    if any(value.shape != first_shape for value in values):
        raise ValueError("模型家族成员的预测形状不一致")
    return np.mean(values, axis=0)


def solve_weights(
    groups: dict[str, list[str]],
    validation: dict[str, np.ndarray],
    validation_targets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, object]]]:
    group_names = list(groups)
    family_probabilities = [
        average_members([validation[member] for member in groups[group_name]])
        for group_name in group_names
    ]
    # 使用 0.05 步长的单纯形网格，避免无约束搜索产生不稳定权重。
    candidates: list[tuple[float, ...]] = []
    steps = np.arange(21)
    for indexes in np.ndindex(*([len(steps)] * (len(groups) - 1))):
        used = sum(int(steps[index]) for index in indexes)
        if used > 20:
            continue
        weights = tuple(float(steps[index] / 20) for index in indexes)
        candidates.append((*weights, float((20 - used) / 20)))

    search: list[dict[str, object]] = []
    for weights in candidates:
        probabilities = sum(
            weight * member_probabilities
            for weight, member_probabilities in zip(weights, family_probabilities, strict=True)
        )
        metrics = classification_metrics(
            validation_targets.astype(int).tolist(),
            probabilities.argmax(axis=1).tolist(),
        )
        search.append(
            {
                "weights": dict(zip(group_names, weights, strict=True)),
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
            }
        )
    best = max(search, key=lambda row: (row["accuracy"], row["macro_f1"]))
    best_weights = np.asarray(
        [best["weights"][name] for name in group_names],
        dtype=np.float64,
    )
    return np.stack(family_probabilities), best_weights, search


def main() -> None:
    args = parse_args()
    groups = parse_groups(args.group)
    validation_paths = parse_assignments(args.validation_member)
    test_paths = parse_assignments(args.test_member)
    required_members = {member for members in groups.values() for member in members}
    if required_members != set(validation_paths) or required_members != set(test_paths):
        raise ValueError("模型家族成员必须同时提供验证缓存和测试预测")

    validation: dict[str, np.ndarray] = {}
    reference_targets: np.ndarray | None = None
    for member, path in validation_paths.items():
        probabilities, targets = load_validation_member(Path(path), member)
        if reference_targets is None:
            reference_targets = targets
        elif not np.array_equal(reference_targets, targets):
            raise ValueError(f"验证集目标顺序不一致：{member}")
        validation[member] = probabilities
    if reference_targets is None:
        raise ValueError("没有可用的验证集预测")

    root = args.data_root.resolve()
    class_samples = collect_class_samples(root, "test")
    expected_test_paths = [
        path.relative_to(root).as_posix()
        for label in LABELS
        for path in class_samples[label]
    ]
    test_targets = np.asarray(
        [
            LABEL_TO_INDEX[label]
            for label in LABELS
            for _ in class_samples[label]
        ],
        dtype=np.int64,
    )
    test_members = {
        member: load_test_member(Path(path), expected_test_paths)
        for member, path in test_paths.items()
    }

    family_probabilities, weights, search = solve_weights(
        groups,
        validation,
        reference_targets,
    )
    group_names = list(groups)
    validation_probabilities = sum(
        weight * probabilities
        for weight, probabilities in zip(weights, family_probabilities, strict=True)
    )
    validation_metrics = classification_metrics(
        reference_targets.astype(int),
        validation_probabilities.argmax(axis=1).tolist(),
    )

    test_group_probabilities = []
    for group_name in group_names:
        members = groups[group_name]
        test_group_probabilities.append(
            average_members(
                [test_members[member] for member in members]
            )
        )
    test_probabilities = sum(
        weight * probabilities
        for weight, probabilities in zip(weights, test_group_probabilities, strict=True)
    )
    test_metrics = classification_metrics(
        test_targets.tolist(),
        test_probabilities.argmax(axis=1).tolist(),
    )

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(
        output_dir / "final_metrics.json",
        {
            "groups": groups,
            "group_order": group_names,
            "selected_weights": dict(zip(group_names, weights.tolist(), strict=True)),
            "validation": validation_metrics,
            "test": test_metrics,
        },
    )
    write_json(output_dir / "weight_search.json", search)
    predictions = test_probabilities.argmax(axis=1)
    rows = []
    for index, (path, target, prediction) in enumerate(
        zip(expected_test_paths, test_targets, predictions, strict=True)
    ):
        rows.append(
            {
                "path": path,
                "target": LABELS[int(target)],
                "prediction": LABELS[int(prediction)],
                "confidence": f"{test_probabilities[index, prediction]:.8f}",
                **{
                    label: f"{test_probabilities[index, class_index]:.8f}"
                    for class_index, label in enumerate(LABELS)
                },
            }
        )
    write_predictions_csv(output_dir / "test_predictions.csv", rows)
    save_confusion_matrix(
        test_metrics["confusion_matrix"],
        output_dir / "confusion_matrix_test.png",
        f"FER-2013 group ensemble (accuracy {test_metrics['accuracy']:.2%})",
    )
    print(
        "家族权重："
        + ", ".join(
            f"{name}={weight:.2f}"
            for name, weight in zip(group_names, weights, strict=True)
        )
    )
    print(
        f"Test: accuracy={test_metrics['accuracy']:.4f}, "
        f"macro-F1={test_metrics['macro_f1']:.4f}"
    )


if __name__ == "__main__":
    main()
