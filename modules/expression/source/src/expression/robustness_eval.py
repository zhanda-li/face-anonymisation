"""在固定验证集上比较原图与匿名图表情性能。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from anonymization.transforms import AnonymizationConfig, anonymize_paths

from common.labels import LABEL_TO_INDEX

from .data import collect_class_samples, stratified_split
from .io import write_json
from .metrics import classification_metrics, paired_consistency_metrics
from .predict import ExpressionPredictor, TTAMode
from .predict_cache import checkpoint_signature


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        action="append",
        required=True,
        metavar="NAME=CHECKPOINT",
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tta-mode", default="flip_shift")
    parser.add_argument("--blur-strength", type=float, default=0.010)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", default=None)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def parse_models(values: list[str]) -> dict[str, Path]:
    models: dict[str, Path] = {}
    for value in values:
        name, separator, path = value.partition("=")
        if not separator or not name or not path:
            raise ValueError(f"期望 NAME=CHECKPOINT，收到：{value}")
        models[name] = Path(path).resolve()
    return models


def load_or_predict(
    predictor: ExpressionPredictor,
    paths: list[Path],
    cache_path: Path,
    *,
    tta_mode: TTAMode,
    batch_size: int,
    resume: bool,
) -> np.ndarray:
    if resume and cache_path.is_file():
        with np.load(cache_path) as data:
            cached_paths = data["paths"].tolist()
            if cached_paths == [str(path.resolve()) for path in paths]:
                print(f"复用缓存：{cache_path}")
                return data["probabilities"]

    predictions = predictor.predict_paths(
        paths,
        batch_size=batch_size,
        tta_mode=tta_mode,
    )
    probabilities = np.asarray(
        [prediction.probabilities for prediction in predictions],
        dtype=np.float32,
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache_path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(
            stream,
            probabilities=probabilities,
            paths=np.asarray([str(path.resolve()) for path in paths]),
        )
    temporary.replace(cache_path)
    return probabilities


def main() -> None:
    args = parse_args()
    models = parse_models(args.model)
    root = args.data_root.resolve()
    output_dir = args.output_dir.resolve()
    device = torch.device(
        args.device
        or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    train_classes = collect_class_samples(root, "train")
    _, validation_samples = stratified_split(
        train_classes,
        0.15,
        args.seed,
    )
    original_paths = [path for path, _ in validation_samples]
    targets = [LABEL_TO_INDEX[label] for _, label in validation_samples]

    # 验证集匿名图只生成一次，所有模型共享完全相同的输入。
    anonymized_paths = anonymize_paths(
        original_paths,
        root,
        output_dir / "anonymized_validation",
        AnonymizationConfig("grayscale_blur", args.blur_strength),
    )
    results: dict[str, object] = {}
    for name, checkpoint in models.items():
        predictor = ExpressionPredictor(checkpoint, device)
        model_dir = output_dir / "models" / name
        original_probabilities = load_or_predict(
            predictor,
            original_paths,
            model_dir / "original.npz",
            tta_mode=args.tta_mode,
            batch_size=args.batch_size,
            resume=args.resume,
        )
        anonymized_probabilities = load_or_predict(
            predictor,
            anonymized_paths,
            model_dir / "anonymized.npz",
            tta_mode=args.tta_mode,
            batch_size=args.batch_size,
            resume=args.resume,
        )
        original_predictions = original_probabilities.argmax(axis=1).tolist()
        anonymized_predictions = anonymized_probabilities.argmax(axis=1).tolist()
        original_confidences = original_probabilities.max(axis=1).tolist()
        anonymized_confidences = anonymized_probabilities.max(axis=1).tolist()
        paired = paired_consistency_metrics(
            targets,
            original_predictions,
            anonymized_predictions,
            original_confidences,
            anonymized_confidences,
        )
        results[name] = {
            "checkpoint": checkpoint_signature(checkpoint),
            "original": classification_metrics(targets, original_predictions),
            "anonymized": classification_metrics(targets, anonymized_predictions),
            "consistency_rate": paired["expression_consistency_rate"],
            "mean_confidence_drop": paired["mean_confidence_drop"],
        }
        print(
            f"{name}: original={results[name]['original']['accuracy']:.4f}, "
            f"anonymized={results[name]['anonymized']['accuracy']:.4f}, "
            f"consistency={results[name]['consistency_rate']:.4f}"
        )

    write_json(output_dir / "robustness_metrics.json", results)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
