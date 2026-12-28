"""FER+ 软标签解析，以及课程图片到原始 FER-2013 行号的确定性映射。

课程提供的图片目录按类别和文件名重新排序，文件名中的数字不是原始 CSV 行号，
因此不能直接把目录行号当作 FER+ 行号。这里使用图像内容匹配官方 FER-2013 像素，
再通过 FER+ 的 ``fer<row>.png`` 命名规则关联十名标注者的投票。
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from common.labels import LABELS

# FEC 原始 CSV 的 emotion 编号到项目规范标签的映射。
FER_EMOTION_TO_INDEX = {
    0: 0,  # angry
    1: 1,  # disgust
    2: 2,  # fear
    3: 3,  # happy
    4: 5,  # sad
    5: 6,  # surprise
    6: 4,  # neutral
}
FER_EMOTION_TO_LABEL = {
    emotion: LABELS[index] for emotion, index in FER_EMOTION_TO_INDEX.items()
}
LABEL_TO_FER_EMOTION = {
    label: emotion for emotion, label in FER_EMOTION_TO_LABEL.items()
}

# FER+ CSV 的投票列顺序，与项目七类规范顺序不同，读取后必须显式重排。
FERPLUS_SEVEN_COLUMNS = (
    "neutral",
    "happiness",
    "surprise",
    "sadness",
    "anger",
    "disgust",
    "fear",
)
FERPLUS_TO_PROJECT_ORDER = (4, 3, 6, 5, 0, 1, 2)
FERPLUS_ALL_COLUMNS = (*FERPLUS_SEVEN_COLUMNS, "contempt", "unknown", "NF")
_RANDOM_PROJECTION = np.random.default_rng(42).normal(
    0.0,
    1.0 / np.sqrt(256.0),
    size=(256, 24),
).astype(np.float32)


def _signature(image: np.ndarray) -> np.ndarray:
    """生成低维图像签名，仅用于快速召回候选原始行。"""
    array = Image.fromarray(np.asarray(image, dtype=np.uint8), mode="L").resize(
        (16, 16),
        Image.Resampling.BILINEAR,
    )
    return np.asarray(array, dtype=np.float32).reshape(-1)


def _pixels_to_array(value: str) -> np.ndarray:
    values = np.fromstring(value, dtype=np.uint8, sep=" ")
    if values.size != 48 * 48:
        raise ValueError(f"FER raw row has {values.size} pixels instead of 2304")
    return values.reshape(48, 48)


def load_ferplus_votes(
    csv_path: Path,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """读取 FER+ 投票，返回元数据、七类规范化概率和回退掩码。"""
    frame = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    required = {"Usage", "Image name", *FERPLUS_ALL_COLUMNS}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"FER+ CSV is missing columns: {sorted(missing)}")
    if len(frame) != 35_887:
        raise ValueError(f"Expected 35,887 FER+ rows, received {len(frame)}")

    votes = frame.loc[:, FERPLUS_SEVEN_COLUMNS].astype(np.int64).to_numpy()
    if np.any(votes < 0) or np.any(votes > 10):
        raise ValueError("FER+ vote counts must be in [0, 10]")
    seven_votes = votes[:, FERPLUS_TO_PROJECT_ORDER]
    totals = seven_votes.sum(axis=1, keepdims=True)
    # 去掉 contempt/unknown/NF 后若七类均为零，训练阶段回退到原 FER hard label。
    fallback = totals[:, 0] == 0
    probabilities = np.divide(
        seven_votes,
        totals,
        out=np.zeros_like(seven_votes, dtype=np.float32),
        where=totals != 0,
    )
    return frame, probabilities.astype(np.float32), fallback


def _image_files(root: Path, split_dir: str) -> list[tuple[Path, str]]:
    rows: list[tuple[Path, str]] = []
    for label in LABELS:
        directory = root / split_dir / label
        if not directory.is_dir():
            raise FileNotFoundError(f"Missing expression directory: {directory}")
        for path in sorted(directory.iterdir()):
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                rows.append((path, label))
    return rows


def _match_split(
    root: Path,
    split_dir: str,
    raw: pd.DataFrame,
    *,
    usage_filter: set[str],
    max_mae: float,
    min_margin: float,
) -> list[dict[str, Any]]:
    """在同一原始 Usage 与 hard label 内，用图像内容完成唯一匹配。"""
    # 只在构建 manifest 时需要 scikit-learn；软标签转换仍可在最小环境运行。
    from sklearn.neighbors import NearestNeighbors

    results: list[dict[str, Any]] = []
    raw_arrays = {
        index: _pixels_to_array(value)
        for index, value in raw.loc[
            raw["Usage"].isin(usage_filter),
            "pixels",
        ].items()
    }
    signature_cache = {
        index: _signature(array) for index, array in raw_arrays.items()
    }
    files_by_label = {label: [] for label in LABELS}
    for path, label in _image_files(root, split_dir):
        files_by_label[label].append(path)

    matched_by_raw_row: dict[int, float] = {}
    for label in LABELS:
        emotion = LABEL_TO_FER_EMOTION[label]
        candidate_ids = [
            index
            for index in raw_arrays
            if int(raw.at[index, "emotion"]) == emotion
        ]
        if not candidate_ids:
            raise ValueError(f"No raw FER rows for label={label}, split={split_dir}")
        candidate_signatures = np.stack(
            [signature_cache[index] for index in candidate_ids]
        )
        # 固定随机投影只负责高维召回；最终仍用完整像素误差复核。
        neighbor_model = NearestNeighbors(
            n_neighbors=min(20, len(candidate_ids)),
            algorithm="brute",
            metric="euclidean",
            n_jobs=-1,
        ).fit(candidate_signatures @ _RANDOM_PROJECTION)
        image_arrays: dict[Path, np.ndarray] = {}
        image_signatures: dict[Path, np.ndarray] = {}
        for path in files_by_label[label]:
            with Image.open(path) as image:
                pixels = np.asarray(image.convert("L"), dtype=np.uint8)
            image_arrays[path] = pixels
            image_signatures[path] = _signature(pixels)
        files = files_by_label[label]
        used_ids: set[int] = set()

        query_projection = np.stack(
            [image_signatures[path] for path in files]
        ) @ _RANDOM_PROJECTION
        all_distances, all_local_indexes = neighbor_model.kneighbors(
            query_projection
        )

        for file_index, path in enumerate(files):
            hard_label = label
            pixels = image_arrays[path]
            candidates: list[tuple[float, int, float]] = []
            for distance, local_index in zip(
                all_distances[file_index],
                all_local_indexes[file_index],
                strict=True,
            ):
                raw_index = int(candidate_ids[int(local_index)])
                mae = float(
                    np.abs(pixels.astype(np.int16) - raw_arrays[raw_index]).mean()
                )
                candidates.append((mae, raw_index, float(distance)))
            candidates.sort()
            best_mae, raw_index, _ = candidates[0]
            second_mae = candidates[1][0]
            margin = second_mae - best_mae
            # 原始 FER 中存在完全重复像素。此时无法从图像内容区分对应投票，
            # 将近似等距的候选行组成一个组，训练时对组内软标签取平均。
            tied = [
                candidate
                for candidate in candidates
                if candidate[0] - best_mae <= 0.25
            ]
            tied_ids = [candidate[1] for candidate in tied]
            if best_mae > max_mae:
                raise RuntimeError(
                    f"Image mapping MAE too high for {path}: {best_mae:.3f}"
                )
            if margin < min_margin and len(tied) == 1:
                raise RuntimeError(
                    f"Image mapping is ambiguous for {path}: margin={margin:.3f}, "
                    f"candidates={candidates[:3]}"
                )
            if raw_index in used_ids:
                previous_mae = matched_by_raw_row[raw_index]
                if abs(previous_mae - best_mae) <= 0.25:
                    # 同一像素内容在课程目录中重复出现，保留相同候选组。
                    pass
                else:
                    raise RuntimeError(
                        f"Duplicate raw-row match {raw_index} while processing {path}"
                    )
            elif any(
                candidate_id in matched_by_raw_row
                and abs(matched_by_raw_row[candidate_id] - best_mae) > 0.25
                for candidate_id in tied_ids
            ):
                raise RuntimeError(
                    f"Duplicate raw-row candidate for distinct images: {path}"
                )
            used_ids.add(raw_index)
            for candidate_id in tied_ids:
                matched_by_raw_row[candidate_id] = best_mae
            results.append(
                {
                    "relative_path": path.relative_to(root).as_posix(),
                    "split": split_dir,
                    "hard_label": hard_label,
                    "raw_row_id": raw_index,
                    "ferplus_row_id": raw_index,
                    "ferplus_row_ids": "|".join(
                        str(candidate_id) for candidate_id in tied_ids
                    ),
                    "pixel_mae": best_mae,
                    "match_margin": margin,
                    "candidate_count": len(tied_ids),
                }
            )
    return results


def build_manifest(
    data_root: Path,
    raw_csv: Path,
    output_csv: Path,
    *,
    max_mae: float = 5.0,
    min_margin: float = 0.20,
) -> dict[str, Any]:
    """建立课程图片、原始 FER 行号和 FER+ 行号的一一对应清单。"""
    raw = pd.read_csv(raw_csv)
    raw.columns = [column.strip().lstrip("\ufeff") for column in raw.columns]
    if tuple(raw.columns[:3]) != ("emotion", "pixels", "Usage"):
        raise ValueError(f"Unexpected FER-2013 raw columns: {raw.columns.tolist()}")
    if len(raw) != 35_887:
        raise ValueError(f"Expected 35,887 raw FER rows, received {len(raw)}")

    records = _match_split(
        data_root,
        "train",
        raw,
        usage_filter={"Training"},
        max_mae=max_mae,
        min_margin=min_margin,
    )
    records.extend(
        _match_split(
            data_root,
            "test",
            raw,
            usage_filter={"PublicTest", "PrivateTest"},
            max_mae=max_mae,
            min_margin=min_margin,
        )
    )
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    return {
        "manifest": str(output_csv),
        "sample_count": len(records),
        "raw_row_unique_count": len({row["raw_row_id"] for row in records}),
        "max_pixel_mae": max(row["pixel_mae"] for row in records),
        "min_pixel_mae": min(row["pixel_mae"] for row in records),
        "min_match_margin": min(row["match_margin"] for row in records),
        "mean_pixel_mae": float(np.mean([row["pixel_mae"] for row in records])),
        "ambiguous_image_count": sum(
            row["candidate_count"] > 1 for row in records
        ),
    }


def load_manifest(path: Path) -> dict[str, dict[str, Any]]:
    """按相对路径读取 manifest，并在加载时检查 ID 与路径唯一性。"""
    frame = pd.read_csv(path, dtype={"relative_path": str})
    required = {
        "relative_path",
        "split",
        "hard_label",
        "raw_row_id",
        "ferplus_row_id",
        "ferplus_row_ids",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"FER+ manifest is missing columns: {sorted(missing)}")
    if frame["relative_path"].duplicated().any():
        raise ValueError("FER+ manifest contains duplicated image paths")
    return {
        str(row["relative_path"]): row.to_dict()
        for _, row in frame.iterrows()
    }


def attach_soft_targets(
    rows: list[dict[str, Any]],
    ferplus_probabilities: np.ndarray,
    ferplus_fallback: np.ndarray,
) -> tuple[np.ndarray, int]:
    """根据 manifest 行号附加 FER+ 软标签，并返回原始 hard-label 回退数量。"""
    targets = np.zeros((len(rows), len(LABELS)), dtype=np.float32)
    fallback_count = 0
    for index, row in enumerate(rows):
        hard_index = LABELS.index(str(row["hard_label"]))
        raw_ids = str(row.get("ferplus_row_ids") or row["ferplus_row_id"])
        ferplus_rows = [int(value) for value in raw_ids.split("|")]
        if any(
            not 0 <= ferplus_row < len(ferplus_probabilities)
            for ferplus_row in ferplus_rows
        ):
            raise IndexError(f"FER+ row out of range: {ferplus_rows}")
        valid_rows = [
            ferplus_row
            for ferplus_row in ferplus_rows
            if not ferplus_fallback[ferplus_row]
        ]
        if not valid_rows:
            targets[index, hard_index] = 1.0
            fallback_count += 1
        else:
            targets[index] = ferplus_probabilities[valid_rows].mean(axis=0)
    return targets, fallback_count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--raw-csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-mae", type=float, default=5.0)
    parser.add_argument("--min-margin", type=float, default=0.20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = build_manifest(
        args.data_root.resolve(),
        args.raw_csv.resolve(),
        args.output.resolve(),
        max_mae=args.max_mae,
        min_margin=args.min_margin,
    )
    print(summary)


if __name__ == "__main__":
    main()
