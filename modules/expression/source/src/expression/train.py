"""Train the FER-2013 expression-recognition baseline."""

from __future__ import annotations

import argparse
import copy
import csv
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from common.labels import INDEX_TO_LABEL, LABELS

from .data import (
    FERFolderDataset,
    build_transforms,
    class_counts,
    collect_class_samples,
    sample_weights,
    stratified_split,
)
from .io import (
    save_confusion_matrix,
    save_prediction_grid,
    save_training_curves,
    write_json,
    write_predictions_csv,
)
from .metrics import classification_metrics
from .model import build_model
from .predict import TTAMode, tta_variants


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/expression/baseline_cnn.yaml"),
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        help="Directory containing train/ and test/. Defaults to AI_PR_DATA_ROOT.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/expression/baseline_cnn"),
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Override the configured device, for example cuda or cpu.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override the configured epoch count for smoke tests.",
    )
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="从已验证 checkpoint 继续训练。",
    )
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise TypeError(f"Configuration must be a mapping: {path}")
    return config


def resolve_data_root(config: dict[str, Any], override: Path | None) -> Path:
    configured = config.get("data", {}).get("root")
    root = override or (Path(configured) if configured else None)
    if root is None:
        environment_root = os.environ.get("AI_PR_DATA_ROOT")
        root = Path(environment_root) if environment_root else None
    if root is None:
        raise ValueError(
            "Dataset root is required. Pass --data-root or set AI_PR_DATA_ROOT."
        )
    root = root.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root does not exist: {root}")
    return root


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str | None) -> torch.device:
    if requested and requested != "auto":
        device = torch.device(requested)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        return device
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_loaders(
    root: Path,
    config: dict[str, Any],
    seed: int,
) -> tuple[DataLoader, DataLoader, DataLoader, dict[str, Any]]:
    data_config = config["data"]
    augmentation = config["augmentation"]
    class_samples = collect_class_samples(root, data_config["train_dir"])
    train_samples, validation_samples = stratified_split(
        class_samples,
        validation_fraction=float(data_config["validation_fraction"]),
        seed=seed,
    )
    test_class_samples = collect_class_samples(root, data_config["test_dir"])
    test_samples = [
        (path, label)
        for label in LABELS
        for path in test_class_samples[label]
    ]

    train_dataset = FERFolderDataset(
        train_samples,
        build_transforms(
            train=True,
            rotation_degrees=float(augmentation["rotation_degrees"]),
            translate=float(augmentation["translate"]),
            scale_min=float(augmentation["scale_min"]),
            scale_max=float(augmentation["scale_max"]),
            horizontal_flip_probability=float(
                augmentation["horizontal_flip_probability"]
            ),
            random_erasing_probability=float(
                augmentation.get("random_erasing_probability", 0.0)
            ),
        ),
    )
    evaluation_transform = build_transforms(train=False)
    validation_dataset = FERFolderDataset(validation_samples, evaluation_transform)
    test_dataset = FERFolderDataset(test_samples, evaluation_transform)

    batch_size = int(config["training"]["batch_size"])
    workers = int(data_config["num_workers"])
    common_loader_args = {
        "batch_size": batch_size,
        "num_workers": workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": workers > 0,
    }
    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        **common_loader_args,
    )
    validation_loader = DataLoader(
        validation_dataset,
        shuffle=False,
        **common_loader_args,
    )
    test_loader = DataLoader(
        test_dataset,
        shuffle=False,
        **common_loader_args,
    )
    stats = {
        "train": class_counts(train_samples).tolist(),
        "validation": class_counts(validation_samples).tolist(),
        "test": class_counts(test_samples).tolist(),
        "train_samples": train_samples,
        "validation_samples": validation_samples,
        "test_samples": test_samples,
    }
    return train_loader, validation_loader, test_loader, stats


def inference_logits(
    model: nn.Module,
    inputs: torch.Tensor,
    tta_mode: TTAMode,
) -> torch.Tensor:
    variants = tta_variants(inputs, tta_mode)
    return torch.stack([model(variant) for variant in variants]).mean(dim=0)


def update_ema(
    ema_model: nn.Module,
    model: nn.Module,
    decay: float,
) -> None:
    with torch.no_grad():
        for ema_parameter, parameter in zip(
            ema_model.parameters(),
            model.parameters(),
            strict=True,
        ):
            ema_parameter.mul_(decay).add_(parameter.detach(), alpha=1 - decay)
        for ema_buffer, buffer in zip(
            ema_model.buffers(),
            model.buffers(),
            strict=True,
        ):
            ema_buffer.copy_(buffer)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    gradient_clip_norm: float | None = None,
    ema_model: nn.Module | None = None,
    ema_decay: float = 0.0,
    tta_mode: TTAMode = "none",
    description: str,
) -> dict[str, Any]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_examples = 0
    targets: list[int] = []
    predictions: list[int] = []
    use_amp = scaler is not None and device.type == "cuda"

    progress = tqdm(
        loader,
        desc=description,
        dynamic_ncols=True,
        disable=not sys.stderr.isatty(),
    )
    for inputs, batch_targets in progress:
        inputs = inputs.to(device, non_blocking=True)
        batch_targets = batch_targets.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            with torch.autocast(
                device_type=device.type,
                enabled=use_amp,
            ):
                logits = inference_logits(
                    model,
                    inputs,
                    tta_mode=tta_mode if not training else "none",
                )
                loss = criterion(logits, batch_targets)
            if training:
                if scaler is not None:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                if gradient_clip_norm:
                    if scaler is not None:
                        scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
                if scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                if ema_model is not None:
                    update_ema(ema_model, model, ema_decay)

        batch_predictions = logits.argmax(dim=1)
        total_loss += float(loss.detach()) * inputs.size(0)
        total_examples += inputs.size(0)
        targets.extend(batch_targets.detach().cpu().tolist())
        predictions.extend(batch_predictions.detach().cpu().tolist())
        progress.set_postfix(loss=f"{total_loss / total_examples:.4f}")

    metrics = classification_metrics(targets, predictions)
    metrics["loss"] = total_loss / total_examples
    metrics["targets"] = targets
    metrics["predictions"] = predictions
    return metrics


def save_split_manifest(
    train_samples: list[tuple[Path, str]],
    validation_samples: list[tuple[Path, str]],
    test_samples: list[tuple[Path, str]],
    root: Path,
    path: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["sample_id", "split", "label", "relative_path"],
        )
        writer.writeheader()
        for split, samples in (
            ("train", train_samples),
            ("validation", validation_samples),
            ("test", test_samples),
        ):
            for index, (image_path, label) in enumerate(samples):
                writer.writerow(
                    {
                        "sample_id": f"{split}_{index:06d}",
                        "split": split,
                        "label": label,
                        "relative_path": image_path.relative_to(root).as_posix(),
                    }
                )


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    seed = int(config["seed"])
    seed_everything(seed)
    data_root = resolve_data_root(config, args.data_root)
    device = resolve_device(args.device or config.get("device"))
    if args.epochs is not None:
        config["training"]["epochs"] = args.epochs
    if args.learning_rate is not None:
        config["training"]["learning_rate"] = args.learning_rate

    output_dir = args.output_dir.resolve()
    for directory in ("metrics", "predictions", "figures", "checkpoints"):
        (output_dir / directory).mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "resolved_config.json", config)

    print(f"PyTorch: {torch.__version__}")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")
    print(f"Dataset: {data_root}")

    data_seed = int(config.get("data_seed", seed))
    train_loader, validation_loader, test_loader, stats = build_loaders(
        data_root,
        config,
        data_seed,
    )
    save_split_manifest(
        stats["train_samples"],
        stats["validation_samples"],
        stats["test_samples"],
        data_root,
        output_dir / "data" / "splits.csv",
    )
    dataset_summary = {
        label: {
            "train": int(stats["train"][index]),
            "validation": int(stats["validation"][index]),
            "test": int(stats["test"][index]),
        }
        for index, label in enumerate(LABELS)
    }
    print(f"Dataset class counts: {dataset_summary}")
    write_json(output_dir / "metrics" / "dataset_summary.json", dataset_summary)

    model_name = config["model"].get("name", "fer_small_cnn")
    model = build_model(model_name, float(config["model"]["dropout"])).to(device)
    if args.resume is not None:
        checkpoint = torch.load(
            args.resume,
            map_location=device,
            weights_only=False,
        )
        model.load_state_dict(checkpoint["model_state"])
        print(f"Resumed model weights from {args.resume}")
    ema_decay = float(config["training"].get("ema_decay", 0.0))
    ema_model = copy.deepcopy(model) if ema_decay > 0 else None
    weights = sample_weights(
        np.asarray(stats["train"]),
        float(config["training"]["class_weight_power"]),
    ).to(device)
    criterion = nn.CrossEntropyLoss(
        weight=weights,
        label_smoothing=float(config["training"]["label_smoothing"]),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"]["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=int(config["training"]["epochs"]),
    )
    use_amp = bool(config["training"]["amp"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

    best_score = float("-inf")
    stale_epochs = 0
    history: list[dict[str, Any]] = []
    checkpoint_path = output_dir / "checkpoints" / "best_model.pt"
    epochs = int(config["training"]["epochs"])
    patience = int(config["training"]["early_stopping_patience"])

    for epoch in range(1, epochs + 1):
        started = time.perf_counter()
        train_metrics = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer=optimizer,
            scaler=scaler,
            gradient_clip_norm=float(config["training"]["gradient_clip_norm"]),
            ema_model=ema_model,
            ema_decay=ema_decay,
            description=f"Train {epoch:02d}/{epochs:02d}",
        )
        with torch.no_grad():
            validation_metrics = run_epoch(
                ema_model or model,
                validation_loader,
                criterion,
                device,
                description=f"Val   {epoch:02d}/{epochs:02d}",
            )
        scheduler.step()

        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "train_macro_f1": train_metrics["macro_f1"],
            "val_loss": validation_metrics["loss"],
            "val_accuracy": validation_metrics["accuracy"],
            "val_macro_f1": validation_metrics["macro_f1"],
            "learning_rate": optimizer.param_groups[0]["lr"],
            "epoch_seconds": time.perf_counter() - started,
        }
        history.append(row)
        write_json(output_dir / "metrics" / "history.json", history)
        score = float(row[config["training"]["monitor_metric"]])
        print(
            f"Epoch {epoch:02d}: train loss={row['train_loss']:.4f}, "
            f"train acc={row['train_accuracy']:.4f}, "
            f"val loss={row['val_loss']:.4f}, "
            f"val acc={row['val_accuracy']:.4f}, "
            f"val macro-F1={row['val_macro_f1']:.4f}"
        )

        if score > best_score:
            best_score = score
            stale_epochs = 0
            torch.save(
                {
                    "model_state": (ema_model or model).state_dict(),
                    "config": config,
                    "labels": list(LABELS),
                    "epoch": epoch,
                    "ema_applied": ema_model is not None,
                    "validation_metrics": {
                        key: value
                        for key, value in validation_metrics.items()
                        if key not in {"targets", "predictions"}
                    },
                },
                checkpoint_path,
            )
            print(f"Saved new best checkpoint at epoch {epoch}: {score:.4f}")
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                print(f"Early stopping after {patience} stale epochs.")
                break

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    evaluation_config = config.get("evaluation", {})
    test_tta_mode: TTAMode = evaluation_config.get(
        "tta_mode",
        "flip" if evaluation_config.get("horizontal_flip_tta", False) else "none",
    )
    with torch.no_grad():
        test_metrics = run_epoch(
            model,
            test_loader,
            criterion,
            device,
            tta_mode=test_tta_mode,
            description="Test",
        )

    test_metrics.pop("targets")
    test_metrics.pop("predictions")
    test_metrics["checkpoint_epoch"] = checkpoint["epoch"]
    test_metrics["checkpoint_validation_macro_f1"] = checkpoint["validation_metrics"][
        "macro_f1"
    ]
    test_metrics["tta_mode"] = test_tta_mode
    write_json(output_dir / "metrics" / "test_metrics.json", test_metrics)

    test_rows = []
    grid_samples = []
    with torch.no_grad():
        for inputs, batch_targets in test_loader:
            inputs = inputs.to(device, non_blocking=True)
            probabilities = torch.softmax(
                inference_logits(
                    model,
                    inputs,
                    tta_mode=test_tta_mode,
                ),
                dim=1,
            ).cpu()
            batch_predictions = probabilities.argmax(dim=1)
            for target, prediction, row_probabilities in zip(
                batch_targets,
                batch_predictions,
                probabilities,
                strict=True,
            ):
                target_index = int(target)
                prediction_index = int(prediction)
                confidence = float(row_probabilities[prediction_index])
                test_rows.append(
                    {
                        "path": test_loader.dataset.samples[len(test_rows)][0]
                        .relative_to(data_root)
                        .as_posix(),
                        "target": INDEX_TO_LABEL[target_index],
                        "prediction": INDEX_TO_LABEL[prediction_index],
                        "confidence": f"{confidence:.8f}",
                        **{
                            label: f"{float(row_probabilities[index]):.8f}"
                            for index, label in enumerate(LABELS)
                        },
                    }
                )
                grid_samples.append(
                    (
                        test_loader.dataset.samples[len(grid_samples)][0],
                        INDEX_TO_LABEL[target_index],
                        INDEX_TO_LABEL[prediction_index],
                        confidence,
                        target_index == prediction_index,
                    )
                )

    write_predictions_csv(
        output_dir / "predictions" / "test_predictions.csv",
        test_rows,
    )
    save_confusion_matrix(
        test_metrics["confusion_matrix"],
        output_dir / "figures" / "confusion_matrix_test.png",
        f"FER-2013 test confusion matrix (accuracy {test_metrics['accuracy']:.2%})",
    )
    save_training_curves(history, output_dir / "figures" / "training_curves.png")
    save_prediction_grid(
        grid_samples,
        output_dir / "figures" / "test_predictions_grid.png",
    )
    print(
        f"Final test: accuracy={test_metrics['accuracy']:.4f}, "
        f"macro-F1={test_metrics['macro_f1']:.4f}, "
        f"weighted-F1={test_metrics['weighted_f1']:.4f}"
    )
    print(f"Artifacts: {output_dir}")


if __name__ == "__main__":
    main()
