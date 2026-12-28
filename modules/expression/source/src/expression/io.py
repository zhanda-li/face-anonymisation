"""Checkpoint, metric, and visualization helpers for expression models."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common.labels import LABELS


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)


def write_predictions_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("Cannot write an empty prediction table")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_confusion_matrix(
    matrix: list[list[int]],
    path: Path,
    title: str,
) -> None:
    values = np.asarray(matrix, dtype=np.float64)
    row_sums = values.sum(axis=1, keepdims=True)
    normalized = np.divide(
        values,
        row_sums,
        out=np.zeros_like(values),
        where=row_sums != 0,
    )
    fig, axis = plt.subplots(figsize=(8, 7))
    image = axis.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
    fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    axis.set(
        xticks=np.arange(len(LABELS)),
        yticks=np.arange(len(LABELS)),
        xticklabels=LABELS,
        yticklabels=LABELS,
        xlabel="Predicted label",
        ylabel="True label",
        title=title,
    )
    plt.setp(axis.get_xticklabels(), rotation=35, ha="right")
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            axis.text(
                column,
                row,
                f"{values[row, column]:.0f}\n{normalized[row, column]:.1%}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if normalized[row, column] > 0.5 else "black",
            )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_training_curves(history: list[dict[str, Any]], path: Path) -> None:
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(epochs, [row["train_loss"] for row in history], label="train")
    axes[0].plot(epochs, [row["val_loss"] for row in history], label="validation")
    axes[0].set(title="Loss", xlabel="Epoch", ylabel="Cross entropy")
    axes[1].plot(epochs, [row["train_accuracy"] for row in history], label="train")
    axes[1].plot(epochs, [row["val_accuracy"] for row in history], label="validation")
    axes[1].set(title="Accuracy", xlabel="Epoch", ylabel="Accuracy")
    axes[2].plot(epochs, [row["val_macro_f1"] for row in history])
    axes[2].set(title="Validation macro-F1", xlabel="Epoch", ylabel="Macro-F1")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend() if axis is not axes[2] else None
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_prediction_grid(
    samples: list[tuple[Path, str, str, float, bool]],
    path: Path,
    max_images: int = 20,
) -> None:
    if len(samples) > max_images:
        indexes = np.linspace(0, len(samples) - 1, max_images, dtype=np.int64)
        selected = [samples[int(index)] for index in indexes]
    else:
        selected = samples
    columns = 5
    rows = int(np.ceil(len(selected) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(12, 2.6 * rows))
    axes_array = np.asarray(axes).reshape(-1)
    for axis in axes_array:
        axis.axis("off")
    for axis, (image_path, target, prediction, confidence, correct) in zip(
        axes_array,
        selected,
        strict=False,
    ):
        with Image.open(image_path) as image:
            axis.imshow(image.convert("L"), cmap="gray")
        color = "darkgreen" if correct else "darkred"
        axis.set_title(
            f"true: {target}\npred: {prediction} ({confidence:.1%})",
            color=color,
            fontsize=8,
        )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)
