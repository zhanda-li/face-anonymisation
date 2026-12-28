"""Shared inference API for one fixed expression classifier."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode, functional

from common.labels import INDEX_TO_LABEL, LABELS

from .data import build_transforms
from .model import build_model

TTAMode = Literal["none", "flip", "flip_shift", "flip_rotate"]


class ImagePathDataset(Dataset[tuple[torch.Tensor, int]]):
    def __init__(
        self,
        paths: Sequence[Path],
        transform: transforms.Compose,
        image_mode: str,
    ) -> None:
        self.paths = list(paths)
        self.transform = transform
        self.image_mode = image_mode

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        with Image.open(self.paths[index]) as image:
            return self.transform(image.convert(self.image_mode)), index


@dataclass(frozen=True)
class Prediction:
    path: Path
    label: str
    confidence: float
    probabilities: tuple[float, ...]


class ExpressionPredictor:
    """Load a checkpoint once and apply the identical model to many image sets."""

    def __init__(
        self,
        checkpoint_path: Path,
        device: torch.device | None = None,
    ) -> None:
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.device,
            weights_only=False,
        )
        if tuple(checkpoint["labels"]) != LABELS:
            raise ValueError("Checkpoint expression labels do not match the project")
        config = checkpoint["config"]
        self.model_name = config["model"].get("name", "fer_small_cnn")
        self.image_size = int(config["data"].get("image_size", 48))
        self.model = build_model(
            self.model_name,
            float(config["model"]["dropout"]),
        )
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.to(self.device)
        self.model.eval()

    def predict_paths(
        self,
        paths: Sequence[Path | str],
        batch_size: int = 256,
        num_workers: int = 0,
        horizontal_flip_tta: bool = False,
        tta_mode: TTAMode | None = None,
    ) -> list[Prediction]:
        resolved_paths = [Path(path) for path in paths]
        if not resolved_paths:
            return []
        loader = DataLoader(
            ImagePathDataset(
                resolved_paths,
                self._evaluation_transform(),
                "RGB" if self.model_name in {
                    "fer_resnet18_pretrained",
                    "fer_resnet34_pretrained",
                    "fer_efficientnet_b0",
                    "fer_hsemotion_b0",
                } else "L",
            ),
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=self.device.type == "cuda",
        )
        results: list[Prediction] = []
        selected_tta_mode = tta_mode or ("flip" if horizontal_flip_tta else "none")
        with torch.no_grad():
            for inputs, indexes in loader:
                inputs = inputs.to(self.device)
                logits = torch.zeros(
                    (inputs.size(0), len(LABELS)),
                    device=self.device,
                )
                variants = list(tta_variants(inputs, selected_tta_mode))
                for variant in variants:
                    logits += self.model(variant)
                logits /= len(variants)
                probabilities = torch.softmax(logits, dim=1).cpu()
                predictions = probabilities.argmax(dim=1)
                for index, prediction, row_probabilities in zip(
                    indexes.tolist(),
                    predictions.tolist(),
                    probabilities.tolist(),
                    strict=True,
                ):
                    confidence = float(row_probabilities[prediction])
                    results.append(
                        Prediction(
                            path=resolved_paths[index],
                            label=INDEX_TO_LABEL[prediction],
                            confidence=confidence,
                            probabilities=tuple(
                                float(value) for value in row_probabilities
                            ),
                        )
                    )
        return results

    def _evaluation_transform(self) -> transforms.Compose:
        if self.model_name in {
            "fer_resnet18_pretrained",
            "fer_resnet34_pretrained",
            "fer_efficientnet_b0",
            "fer_hsemotion_b0",
        }:
            return transforms.Compose(
                [
                    transforms.Resize(self.image_size),
                    transforms.Grayscale(num_output_channels=3),
                    transforms.ToTensor(),
                    transforms.Normalize(
                        mean=(0.485, 0.456, 0.406),
                        std=(0.229, 0.224, 0.225),
                    ),
                ]
            )
        return build_transforms(train=False)


def tta_variants(
    inputs: torch.Tensor,
    mode: TTAMode,
) -> list[torch.Tensor]:
    """Return deterministic test-time views averaged by the predictor."""
    if mode == "none":
        return [inputs]
    flipped = torch.flip(inputs, dims=(3,))
    if mode == "flip":
        return [inputs, flipped]
    if mode == "flip_shift":
        views = [inputs, flipped]
        for shift_x, shift_y in ((2, 0), (-2, 0), (0, 2), (0, -2)):
            views.append(
                functional.affine(
                    inputs,
                    angle=0,
                    translate=(shift_x, shift_y),
                    scale=1,
                    shear=0,
                    interpolation=InterpolationMode.BILINEAR,
                    fill=0.0,
                )
            )
            views.append(
                functional.affine(
                    flipped,
                    angle=0,
                    translate=(shift_x, shift_y),
                    scale=1,
                    shear=0,
                    interpolation=InterpolationMode.BILINEAR,
                    fill=0.0,
                )
            )
        return views
    if mode == "flip_rotate":
        return [
            inputs,
            flipped,
            functional.rotate(
                inputs,
                angle=3,
                interpolation=InterpolationMode.BILINEAR,
                fill=0.0,
            ),
            functional.rotate(
                inputs,
                angle=-3,
                interpolation=InterpolationMode.BILINEAR,
                fill=0.0,
            ),
            functional.rotate(
                flipped,
                angle=3,
                interpolation=InterpolationMode.BILINEAR,
                fill=0.0,
            ),
            functional.rotate(
                flipped,
                angle=-3,
                interpolation=InterpolationMode.BILINEAR,
                fill=0.0,
            ),
        ]
    raise ValueError(f"Unknown TTA mode: {mode}")
