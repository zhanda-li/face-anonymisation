"""训练 FER+ 软标签辅助的 HSEmotion 表情模型。

训练协议固定 ``data_seed=42``，验证集只用于 checkpoint、软标签权重和 TTA
选择；官方测试集仅在最终 ``evaluate`` 阶段运行一次。
"""

from __future__ import annotations

import argparse
import copy
import random
import sys
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import yaml
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

from common.labels import INDEX_TO_LABEL, LABEL_TO_INDEX, LABELS

from .data import class_counts, collect_class_samples, sample_weights, stratified_split
from .ferplus import (
    attach_soft_targets,
    load_ferplus_votes,
    load_manifest,
)
from .io import (
    save_confusion_matrix,
    save_training_curves,
    write_json,
    write_predictions_csv,
)
from .metrics import classification_metrics
from .model import FERHSEMotionB0, build_model, load_hsemotion_backbone
from .predict import TTAMode, tta_variants

Stage = Literal["head", "finetune", "evaluate"]
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class FERPlusDataset(Dataset[tuple[torch.Tensor, int, torch.Tensor]]):
    """返回 RGB 图像、原始 FER hard label 与 FER+ 七类软标签。"""

    def __init__(
        self,
        samples: list[tuple[Path, str]],
        soft_targets: np.ndarray,
        transform: transforms.Compose,
    ) -> None:
        if len(samples) != len(soft_targets):
            raise ValueError("Samples and soft targets must have equal length")
        self.samples = samples
        self.soft_targets = torch.from_numpy(soft_targets)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, torch.Tensor]:
        path, label = self.samples[index]
        with Image.open(path) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, LABEL_TO_INDEX[label], self.soft_targets[index]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/expression/hsemotion_ferplus.yaml"),
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--ferplus-csv", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--backbone-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--feature-cache", type=Path, required=True)
    parser.add_argument(
        "--stage",
        choices=("head", "finetune", "evaluate"),
        required=True,
    )
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--ferplus-weight", type=float, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--threads", type=int, default=16)
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise TypeError(f"Configuration must be a mapping: {path}")
    return config


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def resolve_device(requested: str | None) -> torch.device:
    if requested and requested != "auto":
        return torch.device(requested)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_transform(
    image_size: int,
    config: dict[str, Any],
    *,
    train: bool,
) -> transforms.Compose:
    """FER 原图为 48×48；放大后采用保守几何增强和 ImageNet 归一化。"""
    augmentation = config["augmentation"]
    operations: list[object] = [transforms.Resize((image_size, image_size))]
    if train:
        operations.extend(
            [
                transforms.RandomAffine(
                    degrees=float(augmentation["rotation_degrees"]),
                    translate=(
                        float(augmentation["translate"]),
                        float(augmentation["translate"]),
                    ),
                    scale=(
                        float(augmentation["scale_min"]),
                        float(augmentation["scale_max"]),
                    ),
                ),
                transforms.RandomHorizontalFlip(
                    p=float(augmentation["horizontal_flip_probability"])
                ),
            ]
        )
    operations.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    if train and float(augmentation["random_erasing_probability"]) > 0:
        operations.append(
            transforms.RandomErasing(
                p=float(augmentation["random_erasing_probability"]),
                scale=(0.02, 0.08),
                ratio=(0.5, 2.0),
            )
        )
    return transforms.Compose(operations)


def prepare_samples(
    data_root: Path,
    config: dict[str, Any],
    manifest: dict[str, dict[str, Any]],
    ferplus_probabilities: np.ndarray,
    ferplus_fallback: np.ndarray,
) -> tuple[
    list[tuple[Path, str]],
    list[tuple[Path, str]],
    list[tuple[Path, str]],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    dict[str, int],
]:
    data_config = config["data"]
    class_samples = collect_class_samples(data_root, data_config["train_dir"])
    train_samples, validation_samples = stratified_split(
        class_samples,
        float(data_config["validation_fraction"]),
        int(config.get("data_seed", config["seed"])),
    )
    test_class_samples = collect_class_samples(data_root, data_config["test_dir"])
    test_samples = [
        (path, label)
        for label in LABELS
        for path in test_class_samples[label]
    ]

    def attach(samples: list[tuple[Path, str]]) -> tuple[np.ndarray, int]:
        rows: list[dict[str, Any]] = []
        for path, hard_label in samples:
            relative_path = path.relative_to(data_root).as_posix()
            if relative_path not in manifest:
                raise KeyError(f"Image is missing from FER+ manifest: {relative_path}")
            row = dict(manifest[relative_path])
            if str(row["hard_label"]) != hard_label:
                raise ValueError(
                    f"Manifest hard label mismatch for {relative_path}: "
                    f"{row['hard_label']} != {hard_label}"
                )
            rows.append(row)
        return attach_soft_targets(rows, ferplus_probabilities, ferplus_fallback)

    train_soft, train_fallback = attach(train_samples)
    validation_soft, validation_fallback = attach(validation_samples)
    test_soft, test_fallback = attach(test_samples)
    fallback = {
        "train": train_fallback,
        "validation": validation_fallback,
        "test": test_fallback,
    }
    return (
        train_samples,
        validation_samples,
        test_samples,
        train_soft,
        validation_soft,
        test_soft,
        fallback,
    )


def make_loaders(
    data_root: Path,
    config: dict[str, Any],
    datasets: dict[str, FERPlusDataset],
) -> tuple[DataLoader, DataLoader, DataLoader]:
    data_config = config["data"]
    workers = int(data_config["num_workers"])
    common = {
        "num_workers": workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": workers > 0,
    }
    batch_size = int(config["training"]["batch_size"])
    train_loader = DataLoader(
        datasets["train"],
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(
            int(config.get("data_seed", config["seed"]))
        ),
        **common,
    )
    validation_loader = DataLoader(
        datasets["validation"],
        batch_size=batch_size,
        shuffle=False,
        **common,
    )
    test_loader = DataLoader(
        datasets["test"],
        batch_size=batch_size,
        shuffle=False,
        **common,
    )
    return train_loader, validation_loader, test_loader


def initialize_model(
    config: dict[str, Any],
    backbone_checkpoint: Path,
    device: torch.device,
) -> FERHSEMotionB0:
    model = build_model(
        config["model"]["name"],
        float(config["model"]["dropout"]),
    )
    if not isinstance(model, FERHSEMotionB0):
        raise TypeError("FER+ training requires fer_hsemotion_b0")
    load_hsemotion_backbone(model, backbone_checkpoint)
    return model.to(device)


def feature_extract(
    model: FERHSEMotionB0,
    loader: DataLoader,
    device: torch.device,
    description: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """一次性提取冻结 FER 主干特征，供分类头快速训练。"""
    model.eval()
    features: list[np.ndarray] = []
    hard_targets: list[np.ndarray] = []
    soft_targets: list[np.ndarray] = []
    with torch.inference_mode():
        for batch_index, (inputs, hard_target, soft_target) in enumerate(tqdm(
            loader,
            desc=description,
            disable=not sys.stderr.isatty(),
        )):
            inputs = inputs.to(device, non_blocking=True)
            batch_features = model.backbone.forward_features(inputs).mean(dim=(-2, -1))
            features.append(batch_features.float().cpu().numpy())
            hard_targets.append(hard_target.numpy())
            soft_targets.append(soft_target.numpy())
            if batch_index > 0 and batch_index % 20 == 0:
                print(
                    f"{description}: {min((batch_index + 1) * loader.batch_size, len(loader.dataset))}"
                    f"/{len(loader.dataset)}",
                    flush=True,
                )
    return (
        np.concatenate(features),
        np.concatenate(hard_targets),
        np.concatenate(soft_targets),
    )


def load_or_extract_feature_cache(
    args: argparse.Namespace,
    config: dict[str, Any],
    model: FERHSEMotionB0,
    device: torch.device,
    loaders: tuple[DataLoader, DataLoader, DataLoader],
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    cache_path = args.feature_cache.resolve()
    if cache_path.exists():
        payload = np.load(cache_path)
        print(f"Reusing feature cache: {cache_path}")
        return {
            split: (
                payload[f"{split}_features"],
                payload[f"{split}_hard"],
                payload[f"{split}_soft"],
            )
            for split in ("train", "validation", "test")
        }

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {}
    for split, loader in zip(
        ("train", "validation", "test"),
        loaders,
        strict=True,
    ):
        features, hard_targets, soft_targets = feature_extract(
            model,
            loader,
            device,
            f"Features {split}",
        )
        payload[f"{split}_features"] = features
        payload[f"{split}_hard"] = hard_targets
        payload[f"{split}_soft"] = soft_targets
    temporary = cache_path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **payload)
    temporary.replace(cache_path)
    return {
        split: (
            payload[f"{split}_features"],
            payload[f"{split}_hard"],
            payload[f"{split}_soft"],
        )
        for split in ("train", "validation", "test")
    }


def mixed_target_loss(
    logits: torch.Tensor,
    hard_targets: torch.Tensor,
    soft_targets: torch.Tensor,
    class_weights: torch.Tensor,
    *,
    ferplus_weight: float,
    mixup_alpha: float,
    training: bool,
) -> torch.Tensor:
    """组合 hard-label CE 与 FER+ soft-label CE，并同步混合两类目标。"""
    if training and mixup_alpha > 0:
        mixing = float(np.random.beta(mixup_alpha, mixup_alpha))
        permutation = torch.randperm(logits.size(0), device=logits.device)
        logits = (
            mixing * logits + (1.0 - mixing) * logits[permutation]
        )
        hard_left = hard_targets
        hard_right = hard_targets[permutation]
        soft_targets = (
            mixing * soft_targets + (1.0 - mixing) * soft_targets[permutation]
        )
        hard_loss = mixing * F.cross_entropy(
            logits,
            hard_left,
            weight=class_weights,
        ) + (1.0 - mixing) * F.cross_entropy(
            logits,
            hard_right,
            weight=class_weights,
        )
    else:
        hard_loss = F.cross_entropy(logits, hard_targets, weight=class_weights)
    if ferplus_weight <= 0:
        return hard_loss
    soft_loss = -(soft_targets * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
    return hard_loss + ferplus_weight * soft_loss


def metrics_with_score(
    targets: list[int],
    predictions: list[int],
) -> dict[str, Any]:
    metrics = classification_metrics(targets, predictions)
    metrics["balanced_score"] = float(
        0.5 * metrics["accuracy"] + 0.5 * metrics["macro_f1"]
    )
    return metrics


def train_head(
    model: FERHSEMotionB0,
    cached: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    config: dict[str, Any],
    device: torch.device,
    ferplus_weight: float,
) -> tuple[list[dict[str, Any]], dict[str, torch.Tensor], int, dict[str, Any]]:
    training = config["training"]
    train_features, train_hard, train_soft = (
        torch.from_numpy(value) for value in cached["train"]
    )
    validation_features, validation_hard, validation_soft = (
        torch.from_numpy(value) for value in cached["validation"]
    )
    counts = np.bincount(train_hard.numpy(), minlength=len(LABELS))
    class_weights = sample_weights(
        counts,
        float(training["class_weight_power"]),
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.classifier.parameters(),
        lr=float(training["head_learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )
    epochs = int(training["head_epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    generator = torch.Generator().manual_seed(int(config["seed"]))
    best_score = float("-inf")
    best_state = copy.deepcopy(model.classifier.state_dict())
    best_epoch = 0
    best_metrics: dict[str, Any] = {}
    stale = 0
    history: list[dict[str, Any]] = []
    for parameter in model.backbone.parameters():
        parameter.requires_grad = False

    for epoch in range(1, epochs + 1):
        started = time.perf_counter()
        model.classifier.train()
        permutation = torch.randperm(train_features.size(0), generator=generator)
        total_loss = 0.0
        predictions: list[int] = []
        targets: list[int] = []
        batch_size = int(training.get("head_batch_size", 512))
        for start in range(0, train_features.size(0), batch_size):
            indexes = permutation[start : start + batch_size]
            features = train_features[indexes].to(device)
            features = features + float(training["feature_noise"]) * torch.randn_like(
                features
            )
            hard_targets = train_hard[indexes].to(device)
            soft_targets = train_soft[indexes].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model.classifier(features)
            loss = mixed_target_loss(
                logits,
                hard_targets,
                soft_targets,
                class_weights,
                ferplus_weight=ferplus_weight,
                mixup_alpha=float(training["mixup_alpha"]),
                training=True,
            )
            loss.backward()
            nn.utils.clip_grad_norm_(
                model.classifier.parameters(),
                float(training["gradient_clip_norm"]),
            )
            optimizer.step()
            total_loss += float(loss.detach()) * features.size(0)
            predictions.extend(logits.argmax(dim=1).detach().cpu().tolist())
            targets.extend(hard_targets.cpu().tolist())

        scheduler.step()
        model.eval()
        with torch.inference_mode():
            validation_logits = model.classifier(validation_features.to(device))
            validation_predictions = validation_logits.argmax(dim=1).cpu().tolist()
            validation_loss = float(
                mixed_target_loss(
                    validation_logits,
                    validation_hard.to(device),
                    validation_soft.to(device),
                    class_weights,
                    ferplus_weight=ferplus_weight,
                    mixup_alpha=0.0,
                    training=False,
                )
            )
        validation_metrics = metrics_with_score(
            validation_hard.tolist(),
            validation_predictions,
        )
        row = {
            "epoch": epoch,
            "stage": "head",
            "ferplus_weight": ferplus_weight,
            "train_loss": total_loss / train_features.size(0),
            "train_accuracy": float(
                np.mean(np.asarray(targets) == np.asarray(predictions))
            ),
            "val_loss": validation_loss,
            "val_accuracy": validation_metrics["accuracy"],
            "val_macro_f1": validation_metrics["macro_f1"],
            "val_balanced_score": validation_metrics["balanced_score"],
            "epoch_seconds": time.perf_counter() - started,
        }
        history.append(row)
        print(
            f"Head {epoch:02d}/{epochs:02d}: loss={row['train_loss']:.4f}, "
            f"val acc={row['val_accuracy']:.4f}, "
            f"val macro-F1={row['val_macro_f1']:.4f}",
            flush=True,
        )
        score = float(row["val_balanced_score"])
        if score > best_score + 1e-6:
            best_score = score
            best_epoch = epoch
            best_state = copy.deepcopy(model.classifier.state_dict())
            best_metrics = copy.deepcopy(validation_metrics)
            stale = 0
        else:
            stale += 1
            if stale >= int(training["head_early_stopping_patience"]):
                print("Head early stopping.")
                break
    return history, best_state, best_epoch, best_metrics


def save_checkpoint(
    path: Path,
    model: nn.Module,
    config: dict[str, Any],
    *,
    epoch: int,
    stage: str,
    validation_metrics: dict[str, Any],
    ferplus_weight: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "config": config,
            "labels": list(LABELS),
            "epoch": epoch,
            "stage": stage,
            "ferplus_weight": ferplus_weight,
            "validation_metrics": validation_metrics,
        },
        path,
    )


def train_head_stage(
    args: argparse.Namespace,
    config: dict[str, Any],
    model: FERHSEMotionB0,
    cached: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    device: torch.device,
    ferplus_weight: float,
    output_dir: Path,
) -> None:
    history, best_state, best_epoch, best_metrics = train_head(
        model,
        cached,
        config,
        device,
        ferplus_weight,
    )
    model.classifier.load_state_dict(best_state)
    model.eval()
    write_json(output_dir / "metrics" / "head_history.json", history)
    validation_features, validation_hard, _ = (
        torch.from_numpy(value) for value in cached["validation"]
    )
    with torch.inference_mode():
        validation_logits = model.classifier(validation_features.to(device))
        validation_probabilities = (
            torch.softmax(validation_logits, dim=1).cpu().numpy()
        )
    save_checkpoint(
        output_dir / "checkpoints" / "head_model.pt",
        model,
        config,
        epoch=best_epoch,
        stage="head",
        validation_metrics=best_metrics,
        ferplus_weight=ferplus_weight,
    )
    np.savez_compressed(
        output_dir / "metrics" / "validation_probabilities.npz",
        probabilities=validation_probabilities,
        targets=validation_hard.numpy(),
    )
    save_training_curves(history, output_dir / "figures" / "head_curves.png")


def run_full_epoch(
    model: nn.Module,
    loader: DataLoader,
    config: dict[str, Any],
    device: torch.device,
    class_weights: torch.Tensor,
    ferplus_weight: float,
    *,
    optimizer: torch.optim.Optimizer | None,
    tta_mode: TTAMode = "none",
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    training = optimizer is not None
    model.train(training)
    if training and isinstance(model, FERHSEMotionB0):
        configure_finetune_train_mode(
            model,
            int(config["training"]["unfreeze_blocks"]),
        )
    total_loss = 0.0
    targets: list[int] = []
    predictions: list[int] = []
    probability_rows: list[np.ndarray] = []
    ground_truth_rows: list[int] = []
    for inputs, hard_targets, soft_targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        hard_targets = hard_targets.to(device, non_blocking=True)
        soft_targets = soft_targets.to(device, non_blocking=True)
        with torch.set_grad_enabled(training):
            variants = tta_variants(inputs, tta_mode if not training else "none")
            logits = torch.stack([model(variant) for variant in variants]).mean(dim=0)
            loss = mixed_target_loss(
                logits,
                hard_targets,
                soft_targets,
                class_weights,
                ferplus_weight=ferplus_weight,
                mixup_alpha=float(config["training"]["finetune_mixup_alpha"]),
                training=training,
            )
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(
                    model.parameters(),
                    float(config["training"]["gradient_clip_norm"]),
                )
                optimizer.step()
        batch_predictions = logits.argmax(dim=1)
        probabilities = torch.softmax(logits.detach(), dim=1).cpu().numpy()
        probability_rows.append(probabilities)
        ground_truth_rows.extend(hard_targets.cpu().tolist())
        targets.extend(hard_targets.cpu().tolist())
        predictions.extend(batch_predictions.detach().cpu().tolist())
        total_loss += float(loss.detach()) * inputs.size(0)
    metrics = metrics_with_score(targets, predictions)
    metrics["loss"] = total_loss / len(loader.dataset)
    return metrics, np.concatenate(probability_rows), np.asarray(ground_truth_rows)


def configure_finetune_train_mode(model: FERHSEMotionB0, unfreeze_blocks: int) -> None:
    """冻结前段 BatchNorm，避免小样本低学习率微调改变旧特征的统计量。"""
    for name, module in model.backbone.named_modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            owned_parameters = list(module.parameters())
            module.train(any(parameter.requires_grad for parameter in owned_parameters))


def train_finetune_stage(
    args: argparse.Namespace,
    config: dict[str, Any],
    model: FERHSEMotionB0,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    train_samples: list[tuple[Path, str]],
    device: torch.device,
    ferplus_weight: float,
    output_dir: Path,
) -> None:
    training = config["training"]
    epochs = int(training["finetune_epochs"])
    for parameter in model.parameters():
        parameter.requires_grad = False
    block_count = int(training["unfreeze_blocks"])
    for block in list(model.backbone.blocks)[-block_count:]:
        for parameter in block.parameters():
            parameter.requires_grad = True
    for module in (model.backbone.conv_head, model.backbone.bn2):
        for parameter in module.parameters():
            parameter.requires_grad = True
    for parameter in model.classifier.parameters():
        parameter.requires_grad = True
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable,
        lr=float(training["finetune_learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    counts = class_counts(train_samples)
    class_weights = sample_weights(
        counts,
        float(training["class_weight_power"]),
    ).to(device)
    best_score = float("-inf")
    stale = 0
    history: list[dict[str, Any]] = []
    checkpoint_path = output_dir / "checkpoints" / "best_model.pt"

    for epoch in range(1, epochs + 1):
        started = time.perf_counter()
        training_metrics, _, _ = run_full_epoch(
            model,
            train_loader,
            config,
            device,
            class_weights,
            ferplus_weight,
            optimizer=optimizer,
        )
        with torch.inference_mode():
            model.eval()
            validation_metrics, validation_probabilities, validation_targets = (
                run_full_epoch(
                    model,
                    validation_loader,
                    config,
                    device,
                    class_weights,
                    ferplus_weight,
                    optimizer=None,
                )
            )
        scheduler.step()
        row = {
            "epoch": epoch,
            "stage": "finetune",
            "ferplus_weight": ferplus_weight,
            "train_loss": training_metrics["loss"],
            "train_accuracy": training_metrics["accuracy"],
            "val_loss": validation_metrics["loss"],
            "val_accuracy": validation_metrics["accuracy"],
            "val_macro_f1": validation_metrics["macro_f1"],
            "val_balanced_score": validation_metrics["balanced_score"],
            "epoch_seconds": time.perf_counter() - started,
        }
        history.append(row)
        write_json(output_dir / "metrics" / "finetune_history.json", history)
        print(
            f"Finetune {epoch:02d}/{epochs:02d}: val acc="
            f"{row['val_accuracy']:.4f}, "
            f"val macro-F1={row['val_macro_f1']:.4f}, "
            f"seconds={row['epoch_seconds']:.1f}",
            flush=True,
        )
        if row["val_balanced_score"] > best_score + 1e-6:
            best_score = float(row["val_balanced_score"])
            stale = 0
            save_checkpoint(
                checkpoint_path,
                model,
                config,
                epoch=epoch,
                stage="finetune",
                validation_metrics=validation_metrics,
                ferplus_weight=ferplus_weight,
            )
            np.savez_compressed(
                output_dir / "metrics" / "validation_probabilities.npz",
                probabilities=validation_probabilities,
                targets=validation_targets,
            )
        else:
            stale += 1
            if stale >= int(training["finetune_early_stopping_patience"]):
                print("Finetune early stopping.")
                break
    save_training_curves(history, output_dir / "figures" / "finetune_curves.png")


def evaluate_checkpoint(
    args: argparse.Namespace,
    config: dict[str, Any],
    model: FERHSEMotionB0,
    validation_loader: DataLoader,
    test_loader: DataLoader,
    train_samples: list[tuple[Path, str]],
    device: torch.device,
    output_dir: Path,
) -> None:
    counts = class_counts(train_samples)
    class_weights = sample_weights(
        counts,
        float(config["training"]["class_weight_power"]),
    ).to(device)
    ferplus_weight = float(
        args.ferplus_weight
        if args.ferplus_weight is not None
        else config["training"]["ferplus_weight"]
    )
    validation_search: list[dict[str, Any]] = []
    validation_payloads: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    with torch.inference_mode():
        model.eval()
        for tta_mode in ("none", "flip", "flip_shift"):
            metrics, probabilities, targets = run_full_epoch(
                model,
                validation_loader,
                config,
                device,
                class_weights,
                ferplus_weight,
                optimizer=None,
                tta_mode=tta_mode,
            )
            validation_search.append(
                {
                    "tta_mode": tta_mode,
                    "accuracy": metrics["accuracy"],
                    "macro_f1": metrics["macro_f1"],
                    "balanced_score": metrics["balanced_score"],
                }
            )
            validation_payloads[tta_mode] = (probabilities, targets)
    selected = max(
        validation_search,
        key=lambda row: (row["balanced_score"], row["accuracy"], row["macro_f1"]),
    )
    selected_tta: TTAMode = selected["tta_mode"]
    validation_probabilities, validation_targets = validation_payloads[selected_tta]
    with torch.inference_mode():
        test_metrics, test_probabilities, test_targets = run_full_epoch(
            model,
            test_loader,
            config,
            device,
            class_weights,
            ferplus_weight,
            optimizer=None,
            tta_mode=selected_tta,
        )

    write_json(output_dir / "metrics" / "validation_tta_search.json", validation_search)
    write_json(
        output_dir / "metrics" / "test_metrics.json",
        {
            "metrics": test_metrics,
            "tta_mode": selected_tta,
            "validation": selected,
            "checkpoint": str(args.resume),
        },
    )
    np.savez_compressed(
        output_dir / "metrics" / "final_probabilities.npz",
        validation_probabilities=validation_probabilities,
        validation_targets=validation_targets,
        test_probabilities=test_probabilities,
        test_targets=test_targets,
    )
    rows: list[dict[str, Any]] = []
    for index, (path, label) in enumerate(test_loader.dataset.samples):
        predicted = int(test_probabilities[index].argmax())
        rows.append(
            {
                "path": path.relative_to(args.data_root.resolve()).as_posix(),
                "target": label,
                "prediction": INDEX_TO_LABEL[predicted],
                "confidence": f"{test_probabilities[index, predicted]:.8f}",
                **{
                    class_label: f"{test_probabilities[index, class_index]:.8f}"
                    for class_index, class_label in enumerate(LABELS)
                },
            }
        )
    write_predictions_csv(output_dir / "predictions" / "test_predictions.csv", rows)
    save_confusion_matrix(
        test_metrics["confusion_matrix"],
        output_dir / "figures" / "confusion_matrix_test.png",
        f"HSEmotion+FER+ (accuracy {test_metrics['accuracy']:.2%})",
    )
    print(
        f"Selected TTA={selected_tta}; test accuracy={test_metrics['accuracy']:.4f}, "
        f"macro-F1={test_metrics['macro_f1']:.4f}"
    )


def main() -> None:
    args = parse_args()
    torch.set_num_threads(args.threads)
    config = load_config(args.config)
    if args.epochs is not None:
        key = f"{args.stage}_epochs"
        config["training"][key] = args.epochs
    ferplus_weight = float(
        args.ferplus_weight
        if args.ferplus_weight is not None
        else config["training"]["ferplus_weight"]
    )
    seed_everything(int(config["seed"]))
    device = resolve_device(args.device or config.get("device"))
    data_root = args.data_root.resolve()
    output_dir = args.output_dir.resolve()
    for directory in ("checkpoints", "metrics", "predictions", "figures"):
        (output_dir / directory).mkdir(parents=True, exist_ok=True)

    manifest = load_manifest(args.manifest)
    _, ferplus_probabilities, ferplus_fallback = load_ferplus_votes(
        args.ferplus_csv
    )
    (
        train_samples,
        validation_samples,
        test_samples,
        train_soft,
        validation_soft,
        test_soft,
        fallback,
    ) = prepare_samples(
        data_root,
        config,
        manifest,
        ferplus_probabilities,
        ferplus_fallback,
    )
    image_size = int(config["data"]["image_size"])
    datasets = {
        "train": FERPlusDataset(
            train_samples,
            train_soft,
            build_transform(image_size, config, train=True),
        ),
        "validation": FERPlusDataset(
            validation_samples,
            validation_soft,
            build_transform(image_size, config, train=False),
        ),
        "test": FERPlusDataset(
            test_samples,
            test_soft,
            build_transform(image_size, config, train=False),
        ),
    }
    train_loader, validation_loader, test_loader = make_loaders(
        data_root,
        config,
        datasets,
    )
    model = initialize_model(config, args.backbone_checkpoint, device)
    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state"])
        ferplus_weight = float(
            checkpoint.get("ferplus_weight", ferplus_weight)
        )
        print(f"Resumed checkpoint: {args.resume}")

    write_json(
        output_dir / "resolved_config.json",
        {
            **config,
            "resolved": {
                "stage": args.stage,
                "ferplus_weight": ferplus_weight,
                "data_root": str(data_root),
                "ferplus_csv": str(args.ferplus_csv.resolve()),
                "manifest": str(args.manifest.resolve()),
                "backbone_checkpoint": str(args.backbone_checkpoint.resolve()),
                "split_sizes": {
                    "train": len(train_samples),
                    "validation": len(validation_samples),
                    "test": len(test_samples),
                },
                "ferplus_fallback_counts": fallback,
            },
        },
    )
    if args.stage == "head":
        cached = load_or_extract_feature_cache(
            args,
            config,
            model,
            device,
            (train_loader, validation_loader, test_loader),
        )
        train_head_stage(
            args,
            config,
            model,
            cached,
            device,
            ferplus_weight,
            output_dir,
        )
    elif args.stage == "finetune":
        if args.resume is None:
            raise ValueError("Finetune stage requires --resume")
        train_finetune_stage(
            args,
            config,
            model,
            train_loader,
            validation_loader,
            train_samples,
            device,
            ferplus_weight,
            output_dir,
        )
    else:
        if args.resume is None:
            raise ValueError("Evaluate stage requires --resume")
        evaluate_checkpoint(
            args,
            config,
            model,
            validation_loader,
            test_loader,
            train_samples,
            device,
            output_dir,
        )


if __name__ == "__main__":
    main()
