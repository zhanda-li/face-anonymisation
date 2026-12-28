"""为固定数据集生成可复用的表情预测缓存。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from common.labels import LABEL_TO_INDEX, LABELS

from .data import collect_class_samples, stratified_split
from .io import write_json, write_predictions_csv
from .metrics import classification_metrics
from .predict import ExpressionPredictor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--split",
        choices=("train", "validation", "test"),
        required=True,
    )
    parser.add_argument("--tta-mode", choices=("none", "flip", "flip_shift", "flip_rotate"), default="flip_shift")
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="当 checkpoint、数据划分和 TTA 设置一致时复用已有缓存。",
    )
    return parser.parse_args()


def checkpoint_signature(path: Path) -> dict[str, Any]:
    """记录轻量文件签名，避免缓存路径不变但 checkpoint 已被替换。"""
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def select_split(
    data_root: Path,
    split: str,
    validation_fraction: float,
    seed: int,
) -> tuple[list[Path], list[int], list[str]]:
    """按项目统一的随机种子生成样本列表和目标标签。"""
    if split == "test":
        class_samples = collect_class_samples(data_root, "test")
        paths = [path for label in LABELS for path in class_samples[label]]
        targets = [
            LABEL_TO_INDEX[label]
            for label in LABELS
            for _ in class_samples[label]
        ]
    else:
        class_samples = collect_class_samples(data_root, "train")
        train_samples, validation_samples = stratified_split(
            class_samples,
            validation_fraction,
            seed,
        )
        samples = train_samples if split == "train" else validation_samples
        paths = [path for path, _ in samples]
        targets = [LABEL_TO_INDEX[label] for _, label in samples]
    relative_paths = [path.relative_to(data_root).as_posix() for path in paths]
    return paths, targets, relative_paths


def cached_result_is_valid(
    metadata_path: Path,
    probabilities_path: Path,
    expected: dict[str, Any],
) -> bool:
    """只在数据范围和模型文件都未变化时复用缓存。"""
    if not metadata_path.is_file() or not probabilities_path.is_file():
        return False
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return metadata == expected


def main() -> None:
    args = parse_args()
    device = torch.device(
        args.device
        or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    checkpoint = args.checkpoint.resolve()
    data_root = args.data_root.resolve()
    paths, targets, relative_paths = select_split(
        data_root,
        args.split,
        args.validation_fraction,
        args.seed,
    )
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    probabilities_path = output_dir / "probabilities.npz"
    metadata_path = output_dir / "metadata.json"
    metadata = {
        "checkpoint": checkpoint_signature(checkpoint),
        "split": args.split,
        "tta_mode": args.tta_mode,
        "seed": args.seed,
        "validation_fraction": args.validation_fraction,
        "sample_count": len(paths),
    }

    if args.resume and cached_result_is_valid(
        metadata_path,
        probabilities_path,
        metadata,
    ):
        with np.load(probabilities_path) as data:
            probabilities = data["probabilities"]
        print(f"复用已有缓存：{probabilities_path}")
    else:
        predictor = ExpressionPredictor(checkpoint, device)
        results = predictor.predict_paths(
            paths,
            batch_size=args.batch_size,
            tta_mode=args.tta_mode,
        )
        probabilities = np.asarray(
            [result.probabilities for result in results],
            dtype=np.float32,
        )
        temporary_path = probabilities_path.with_suffix(".npz.tmp")
        # 先写临时文件再原子替换，避免中断后留下半个 npz。
        with temporary_path.open("wb") as stream:
            np.savez_compressed(
                stream,
                probabilities=probabilities,
                targets=np.asarray(targets, dtype=np.int64),
                paths=np.asarray(relative_paths),
            )
        temporary_path.replace(probabilities_path)
        write_json(metadata_path, metadata)

    predictions = probabilities.argmax(axis=1).tolist()
    metrics = classification_metrics(targets, predictions)
    metrics["checkpoint"] = str(checkpoint)
    metrics["split"] = args.split
    metrics["tta_mode"] = args.tta_mode
    write_json(output_dir / "metrics.json", metrics)

    rows = []
    for index, (path, target, prediction) in enumerate(
        zip(relative_paths, targets, predictions, strict=True)
    ):
        confidence = float(probabilities[index, prediction])
        rows.append(
            {
                "path": path,
                "target": LABELS[target],
                "prediction": LABELS[prediction],
                "confidence": f"{confidence:.8f}",
                **{
                    label: f"{float(probabilities[index, class_index]):.8f}"
                    for class_index, label in enumerate(LABELS)
                },
            }
        )
    write_predictions_csv(output_dir / "predictions.csv", rows)
    print(
        f"{args.split}: accuracy={metrics['accuracy']:.4f}, "
        f"macro-F1={metrics['macro_f1']:.4f}, samples={len(paths)}"
    )


if __name__ == "__main__":
    main()
