"""Fine-tune ImageNet ResNet18 for FER-2013 expression recognition."""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from PIL import Image, ImageFilter
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from common.labels import INDEX_TO_LABEL, LABELS

from .data import (
    FERFolderDataset,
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

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class RandomGaussianBlur:
    """模拟匿名化模糊，同时保留一部分干净训练样本。"""

    def __init__(
        self,
        probability: float,
        radius_min: float,
        radius_max: float,
    ) -> None:
        if not 0 <= probability <= 1:
            raise ValueError("Blur probability must be in [0, 1]")
        if radius_min < 0 or radius_max < radius_min:
            raise ValueError("Blur radius range is invalid")
        self.probability = probability
        self.radius_min = radius_min
        self.radius_max = radius_max

    def __call__(self, image: Image.Image) -> Image.Image:
        if random.random() >= self.probability:
            return image
        radius = random.uniform(self.radius_min, self.radius_max)
        return image.filter(ImageFilter.GaussianBlur(radius=radius))


class FixedGaussianBlur:
    """用于验证集，固定模拟正式匿名化强度。"""

    def __init__(self, radius: float) -> None:
        if radius < 0:
            raise ValueError("Blur radius must be non-negative")
        self.radius = radius

    def __call__(self, image: Image.Image) -> Image.Image:
        if self.radius == 0:
            return image
        return image.filter(ImageFilter.GaussianBlur(radius=self.radius))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/expression/resnet18_pretrained.yaml"),
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/expression/resnet18_pretrained"),
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--unfreeze-layer3", action="store_true")
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise TypeError("Configuration must be a mapping")
    return config


def build_transforms(
    image_size: int,
    config: dict[str, Any],
    *,
    train: bool,
    evaluation_blur_radius: float = 0.0,
) -> transforms.Compose:
    operations: list[object] = []
    augmentation = config["augmentation"]
    if train:
        blur_probability = float(augmentation.get("blur_probability", 0.0))
        if blur_probability > 0:
            # FER 原图为 48x48；0.5 左右半径对应约 0.010 的灰度模糊强度。
            operations.append(
                RandomGaussianBlur(
                    probability=blur_probability,
                    radius_min=float(augmentation.get("blur_radius_min", 0.25)),
                    radius_max=float(augmentation.get("blur_radius_max", 0.65)),
                )
            )
        operations.append(transforms.Resize(image_size))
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
    else:
        if evaluation_blur_radius > 0:
            operations.append(FixedGaussianBlur(evaluation_blur_radius))
        operations.append(transforms.Resize(image_size))
    operations.extend(
        [
            transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    if train and float(augmentation["random_erasing_probability"]) > 0:
        operations.append(
            transforms.RandomErasing(
                p=float(augmentation["random_erasing_probability"]),
                scale=(0.02, 0.10),
            )
        )
    return transforms.Compose(operations)


def infer_logits(
    model: nn.Module,
    inputs: torch.Tensor,
    tta_mode: TTAMode,
) -> torch.Tensor:
    variants = tta_variants(inputs, tta_mode)
    return torch.stack([model(variant) for variant in variants]).mean(dim=0)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    model_name: str,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    gradient_clip_norm: float = 1.0,
    mixup_alpha: float = 0.0,
    tta_mode: TTAMode = "none",
    description: str,
) -> tuple[dict[str, Any], list[int], list[int], torch.Tensor]:
    training = optimizer is not None
    model.train(training)
    if training:
        if model_name in {
            "fer_resnet18_pretrained",
            "fer_resnet34_pretrained",
        }:
            model.backbone.conv1.eval()
            model.backbone.bn1.eval()
            model.backbone.layer1.eval()
            model.backbone.layer2.eval()
            if any(
                parameter.requires_grad
                for parameter in model.backbone.layer3.parameters()
            ):
                model.backbone.layer3.train()
            else:
                model.backbone.layer3.eval()
            model.backbone.layer4.train()
        elif model_name == "fer_efficientnet_b0":
            for module in model.features[:-2]:
                module.eval()
            for module in model.features[-2:]:
                module.train()
            model.classifier.train()
    use_amp = scaler is not None and device.type == "cuda"
    total_loss = 0.0
    total_examples = 0
    targets: list[int] = []
    predictions: list[int] = []
    all_probabilities: list[torch.Tensor] = []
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
            with torch.autocast(device_type=device.type, enabled=use_amp):
                if training and mixup_alpha > 0:
                    mixup_lambda = float(np.random.beta(mixup_alpha, mixup_alpha))
                    permutation = torch.randperm(inputs.size(0), device=device)
                    mixed_inputs = (
                        mixup_lambda * inputs
                        + (1 - mixup_lambda) * inputs[permutation]
                    )
                    mixed_targets = batch_targets[permutation]
                else:
                    mixed_inputs = inputs
                    mixed_targets = batch_targets
                logits = infer_logits(
                    model,
                    mixed_inputs,
                    tta_mode if not training else "none",
                )
                if training and mixup_alpha > 0:
                    loss = (
                        mixup_lambda * criterion(logits, batch_targets)
                        + (1 - mixup_lambda) * criterion(logits, mixed_targets)
                    )
                else:
                    loss = criterion(logits, batch_targets)
            if training:
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
                    optimizer.step()
        probabilities = torch.softmax(logits.detach(), dim=1)
        batch_predictions = probabilities.argmax(dim=1)
        total_loss += float(loss.detach()) * inputs.size(0)
        total_examples += inputs.size(0)
        targets.extend(batch_targets.cpu().tolist())
        predictions.extend(batch_predictions.cpu().tolist())
        all_probabilities.append(probabilities.cpu())
        progress.set_postfix(loss=f"{total_loss / total_examples:.4f}")
    metrics = classification_metrics(targets, predictions)
    metrics["loss"] = total_loss / total_examples
    return metrics, targets, predictions, torch.cat(all_probabilities)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.epochs is not None:
        config["training"]["epochs"] = args.epochs
    if args.learning_rate is not None:
        config["training"]["learning_rate"] = args.learning_rate
    if args.image_size is not None:
        config["data"]["image_size"] = args.image_size
    seed = int(config["seed"])
    # 数据划分固定使用 data_seed，多个模型种子必须共享同一验证集，避免数据泄漏。
    data_seed = int(config.get("data_seed", seed))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device(
        args.device
        or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    data_root = args.data_root.resolve()
    class_samples = collect_class_samples(data_root, config["data"]["train_dir"])
    train_samples, validation_samples = stratified_split(
        class_samples,
        validation_fraction=float(config["data"]["validation_fraction"]),
        seed=data_seed,
    )
    test_classes = collect_class_samples(data_root, config["data"]["test_dir"])
    test_samples = [
        (path, label)
        for label in LABELS
        for path in test_classes[label]
    ]
    image_size = int(config["data"]["image_size"])
    datasets = {
        "train": FERFolderDataset(
            train_samples,
            build_transforms(image_size, config, train=True),
        ),
        "validation": FERFolderDataset(
            validation_samples,
            build_transforms(image_size, config, train=False),
        ),
        "test": FERFolderDataset(
            test_samples,
            build_transforms(image_size, config, train=False),
        ),
    }
    loader_args = {
        "batch_size": int(config["training"]["batch_size"]),
        "num_workers": int(config["data"]["num_workers"]),
        "pin_memory": device.type == "cuda",
        "persistent_workers": int(config["data"]["num_workers"]) > 0,
    }
    train_loader = DataLoader(
        datasets["train"],
        shuffle=True,
        generator=torch.Generator().manual_seed(data_seed),
        **loader_args,
    )
    validation_loader = DataLoader(
        datasets["validation"],
        shuffle=False,
        **loader_args,
    )
    blurred_validation_strength = float(
        config.get("evaluation", {}).get("blurred_validation_strength", 0.0)
    )
    validation_blurred_loader = None
    if blurred_validation_strength > 0:
        blurred_validation_dataset = FERFolderDataset(
            validation_samples,
            build_transforms(
                image_size,
                config,
                train=False,
                # FER 原图为 48x48，与正式匿名化保持相同模糊半径。
                evaluation_blur_radius=48.0 * blurred_validation_strength,
            ),
        )
        validation_blurred_loader = DataLoader(
            blurred_validation_dataset,
            shuffle=False,
            **loader_args,
        )
    test_loader = DataLoader(datasets["test"], shuffle=False, **loader_args)

    model_name = config["model"].get("name", "fer_resnet18_pretrained")
    model = build_model(
        model_name,
        float(config["model"]["dropout"]),
        pretrained=True,
    ).to(device)
    if args.resume is not None:
        resume_checkpoint = torch.load(
            args.resume,
            map_location=device,
            weights_only=False,
        )
        model.load_state_dict(resume_checkpoint["model_state"])
        print(f"Resumed model weights from {args.resume}")
    for parameter in model.parameters():
        parameter.requires_grad = False
    if model_name in {
        "fer_resnet18_pretrained",
        "fer_resnet34_pretrained",
    }:
        if args.unfreeze_layer3:
            for parameter in model.backbone.layer3.parameters():
                parameter.requires_grad = True
        for parameter in model.backbone.layer4.parameters():
            parameter.requires_grad = True
        for parameter in model.backbone.fc.parameters():
            parameter.requires_grad = True
    elif model_name == "fer_efficientnet_b0":
        for module in model.features[-2:]:
            for parameter in module.parameters():
                parameter.requires_grad = True
        for parameter in model.classifier.parameters():
            parameter.requires_grad = True
    else:
        raise ValueError(f"Unsupported pretrained expression model: {model_name}")
    trainable_parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    counts = class_counts(train_samples)
    weights = sample_weights(
        counts,
        float(config["training"]["class_weight_power"]),
    ).to(device)
    criterion = nn.CrossEntropyLoss(
        weight=weights,
        label_smoothing=float(config["training"]["label_smoothing"]),
    )
    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"]["weight_decay"]),
    )
    epochs = int(config["training"]["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    use_amp = bool(config["training"]["amp"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None
    output_dir = args.output_dir.resolve()
    for directory in ("checkpoints", "metrics", "predictions", "figures"):
        (output_dir / directory).mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "resolved_config.json", config)
    best_score = float("-inf")
    stale = 0
    history: list[dict[str, Any]] = []
    checkpoint_path = output_dir / "checkpoints" / "best_model.pt"
    print(
        f"Train={len(train_samples)}, validation={len(validation_samples)}, "
        f"test={len(test_samples)}, trainable={sum(p.numel() for p in trainable_parameters)}, "
        f"device={device}"
    )
    for epoch in range(1, epochs + 1):
        started = time.perf_counter()
        train_metrics, _, _, _ = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            model_name,
            optimizer=optimizer,
            scaler=scaler,
            gradient_clip_norm=float(config["training"]["gradient_clip_norm"]),
            mixup_alpha=float(config["training"].get("mixup_alpha", 0.0)),
            description=f"Train {epoch:02d}/{epochs:02d}",
        )
        with torch.no_grad():
            validation_metrics, _, validation_predictions, _ = run_epoch(
                model,
                validation_loader,
                criterion,
                device,
                model_name,
                description=f"Val   {epoch:02d}/{epochs:02d}",
            )
        blurred_validation_metrics = None
        validation_consistency = None
        robust_score = validation_metrics["macro_f1"]
        if validation_blurred_loader is not None:
            with torch.no_grad():
                (
                    blurred_validation_metrics,
                    _,
                    blurred_predictions,
                    _,
                ) = run_epoch(
                    model,
                    validation_blurred_loader,
                    criterion,
                    device,
                    model_name,
                    description=f"BlurVal {epoch:02d}/{epochs:02d}",
                )
            validation_consistency = float(
                np.mean(
                    np.asarray(validation_predictions)
                    == np.asarray(blurred_predictions)
                )
            )
            # 五项等权，避免只优化干净图像而牺牲匿名后预测一致性。
            robust_score = float(
                np.mean(
                    [
                        validation_metrics["accuracy"],
                        validation_metrics["macro_f1"],
                        blurred_validation_metrics["accuracy"],
                        blurred_validation_metrics["macro_f1"],
                        validation_consistency,
                    ]
                )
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
            "val_blur_accuracy": (
                blurred_validation_metrics["accuracy"]
                if blurred_validation_metrics is not None
                else None
            ),
            "val_blur_macro_f1": (
                blurred_validation_metrics["macro_f1"]
                if blurred_validation_metrics is not None
                else None
            ),
            "val_expression_consistency": validation_consistency,
            "val_robust_score": robust_score,
            "epoch_seconds": time.perf_counter() - started,
        }
        history.append(row)
        write_json(output_dir / "metrics" / "history.json", history)
        print(
            f"Epoch {epoch:02d}: train acc={row['train_accuracy']:.4f}, "
            f"val acc={row['val_accuracy']:.4f}, "
            f"val macro-F1={row['val_macro_f1']:.4f}"
        )
        score = float(row[config["training"]["monitor_metric"]])
        if score > best_score:
            best_score = score
            stale = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": config,
                    "labels": list(LABELS),
                    "epoch": epoch,
                    "validation_metrics": {
                        **validation_metrics,
                        "blurred": blurred_validation_metrics,
                        "expression_consistency": validation_consistency,
                        "robust_score": robust_score,
                    },
                },
                checkpoint_path,
            )
            print(f"Saved best checkpoint at epoch {epoch}: {score:.4f}")
        else:
            stale += 1
            if stale >= int(config["training"]["early_stopping_patience"]):
                print("Early stopping.")
                break

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    tta_mode: TTAMode = config["evaluation"]["tta_mode"]
    with torch.no_grad():
        test_metrics, targets, predictions, probabilities = run_epoch(
            model,
            test_loader,
            criterion,
            device,
            model_name,
            tta_mode=tta_mode,
            description="Test",
        )
    test_metrics["checkpoint_epoch"] = checkpoint["epoch"]
    test_metrics["tta_mode"] = tta_mode
    write_json(output_dir / "metrics" / "test_metrics.json", test_metrics)
    rows = []
    grid = []
    for index, (path, target_label) in enumerate(datasets["test"].samples):
        prediction = predictions[index]
        confidence = float(probabilities[index, prediction])
        rows.append(
            {
                "path": path.relative_to(data_root).as_posix(),
                "target": target_label,
                "prediction": INDEX_TO_LABEL[prediction],
                "confidence": f"{confidence:.8f}",
                **{
                    label: f"{float(probabilities[index, class_index]):.8f}"
                    for class_index, label in enumerate(LABELS)
                },
            }
        )
        grid.append(
            (
                path,
                target_label,
                INDEX_TO_LABEL[prediction],
                confidence,
                targets[index] == prediction,
            )
        )
    write_predictions_csv(output_dir / "predictions" / "test_predictions.csv", rows)
    save_confusion_matrix(
        test_metrics["confusion_matrix"],
        output_dir / "figures" / "confusion_matrix_test.png",
        f"FER-2013 pretrained ResNet18 (accuracy {test_metrics['accuracy']:.2%})",
    )
    save_training_curves(history, output_dir / "figures" / "training_curves.png")
    save_prediction_grid(grid, output_dir / "figures" / "test_predictions_grid.png")
    print(
        f"Final test: accuracy={test_metrics['accuracy']:.4f}, "
        f"macro-F1={test_metrics['macro_f1']:.4f}, "
        f"weighted-F1={test_metrics['weighted_f1']:.4f}"
    )


if __name__ == "__main__":
    main()
