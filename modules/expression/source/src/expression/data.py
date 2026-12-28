"""FER-2013 folder datasets and deterministic stratified splitting."""

from __future__ import annotations

import random
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from common.labels import LABEL_TO_INDEX, LABELS

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def build_transforms(
    train: bool,
    *,
    rotation_degrees: float = 7.0,
    translate: float = 0.05,
    scale_min: float = 0.95,
    scale_max: float = 1.05,
    horizontal_flip_probability: float = 0.5,
    random_erasing_probability: float = 0.0,
) -> transforms.Compose:
    """Return deterministic evaluation or conservative training transforms."""
    operations: list[object] = []
    if train:
        operations.extend(
            [
                transforms.RandomAffine(
                    degrees=rotation_degrees,
                    translate=(translate, translate),
                    scale=(scale_min, scale_max),
                ),
                transforms.RandomHorizontalFlip(p=horizontal_flip_probability),
            ]
        )
    operations.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5,), std=(0.5,)),
        ]
    )
    if train and random_erasing_probability > 0:
        operations.append(
            transforms.RandomErasing(
                p=random_erasing_probability,
                scale=(0.02, 0.12),
                ratio=(0.3, 3.3),
                value=0.0,
            )
        )
    return transforms.Compose(operations)


class FERFolderDataset(Dataset[tuple[torch.Tensor, int]]):
    """Read class-folder images as 48x48 grayscale expression examples."""

    def __init__(
        self,
        samples: Iterable[tuple[Path, str]],
        transform: transforms.Compose,
    ) -> None:
        self.samples = [(Path(path), label) for path, label in samples]
        self.transform = transform
        unknown = sorted({label for _, label in self.samples} - set(LABELS))
        if unknown:
            raise ValueError(f"Unknown expression labels: {unknown}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[index]
        with Image.open(path) as image:
            tensor = self.transform(image.convert("L"))
        return tensor, LABEL_TO_INDEX[label]


def collect_class_samples(
    root: Path,
    split_dir: str,
) -> dict[str, list[Path]]:
    """Collect image paths by expression label from one dataset split."""
    split_root = root / split_dir
    if not split_root.is_dir():
        raise FileNotFoundError(f"Dataset split directory not found: {split_root}")

    result: dict[str, list[Path]] = {}
    for label in LABELS:
        class_dir = split_root / label
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Expression class directory not found: {class_dir}")
        paths = sorted(
            path
            for path in class_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not paths:
            raise ValueError(f"No images found for label '{label}' in {class_dir}")
        result[label] = paths
    return result


def stratified_split(
    class_samples: dict[str, list[Path]],
    validation_fraction: float,
    seed: int,
) -> tuple[list[tuple[Path, str]], list[tuple[Path, str]]]:
    """Split each class independently so validation preserves class proportions."""
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1")

    rng = random.Random(seed)
    train_samples: list[tuple[Path, str]] = []
    validation_samples: list[tuple[Path, str]] = []

    for label in LABELS:
        paths = list(class_samples[label])
        rng.shuffle(paths)
        validation_count = max(1, round(len(paths) * validation_fraction))
        validation_samples.extend((path, label) for path in paths[:validation_count])
        train_samples.extend((path, label) for path in paths[validation_count:])

    rng.shuffle(train_samples)
    rng.shuffle(validation_samples)
    return train_samples, validation_samples


def class_counts(samples: Iterable[tuple[Path, str]]) -> np.ndarray:
    counts = np.zeros(len(LABELS), dtype=np.int64)
    for _, label in samples:
        counts[LABEL_TO_INDEX[label]] += 1
    return counts


def sample_weights(
    counts: np.ndarray,
    power: float,
) -> torch.Tensor:
    """Build inverse-frequency class weights and normalize their mean to one."""
    if len(counts) != len(LABELS) or np.any(counts <= 0):
        raise ValueError("Every expression class must contain at least one sample")
    if power < 0:
        raise ValueError("Class-weight power must be non-negative")
    weights = (counts.max() / counts) ** power
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)
