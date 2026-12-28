"""Fetch a split of the official Pins ZIP, using the project's audited IDs."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from prepare_m3 import PROJECT, RECORDS, WORK
from pins_archive import RemoteZip


RUN = WORK / "pins105"
AUDIT = PROJECT.parents[2] / "modules/identity/design/face_recognition_codex_plan/audit"
GALLERY = 6
PROBE = 2
SEED = 20261219


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def fetch_group(batch):
    if not batch:
        return 0
    pending = [r for r in batch if not (RUN / "images" / f'{r["sample_id"]}.jpg').is_file()]
    if not pending:
        return len(batch)
    local_archive = os.environ.get("M3_PINS_ARCHIVE")
    archive_source = Path(local_archive) if local_archive else RemoteZip()
    with ZipFile(archive_source) as archive:
        for i, r in enumerate(pending, 1):
            path = RUN / "images" / f'{r["sample_id"]}.jpg'
            source = archive.read(r["archive_path"])
            if hashlib.sha256(source).hexdigest() != r["sha256"]:
                raise ValueError(f'Unexpected archive bytes for {r["sample_id"]}')
            path.write_bytes(source)
            if i % 50 == 0 or i == len(pending):
                print(
                    f'{batch[0]["class_id"]}–{batch[-1]["class_id"]}: {i}/{len(pending)}',
                    flush=True,
                )
    return len(batch)


def split():
    repeats = csv_rows(AUDIT / "near_duplicate_candidates.csv")
    excluded = {r[field] for r in repeats for field in ("sample_id_a", "sample_id_b")}
    manifest = csv_rows(AUDIT / "image_manifest.csv")
    pixels = Counter(r["sha256_pixels"] for r in manifest)
    content = Counter(r["sha256_bytes"] for r in manifest)
    groups = defaultdict(list)
    for row in manifest:
        class_id = int(row["class_id"])
        if (
            row["status"] == "ok"
            and row["sample_id"] not in excluded
            and pixels[row["sha256_pixels"]] == 1
            and content[row["sha256_bytes"]] == 1
        ):
            groups[class_id].append(row)
    assert len(groups) == 105
    rng = np.random.default_rng(SEED)
    chosen = []
    for class_id, rows in sorted(groups.items()):
        ordered = sorted(rows, key=lambda r: r["zip_path"])
        start = int(rng.integers(0, len(ordered) - GALLERY - PROBE + 1))
        selection = ordered[start : start + GALLERY + PROBE]
        for index, i in enumerate(rng.permutation(len(selection))):
            row = selection[int(i)]
            chosen.append(
                {
                    "sample_id": row["sample_id"],
                    "class_id": class_id,
                    "archive_path": row["zip_path"].split("archive(2)/", 1)[1],
                    "sha256": row["sha256_bytes"],
                    "role": "gallery" if index < GALLERY else "probe",
                }
            )
    return chosen


def main():
    (RUN / "images").mkdir(parents=True, exist_ok=True)
    # 复现实验直接使用已冻结的图库/探针划分，避免重新抽样改变结果。
    protocol = RECORDS / "Pins105测试协议.csv"
    chosen = csv_rows(protocol)
    target = RUN / "protocol.csv"
    if target.exists() and target.read_bytes() != protocol.read_bytes():
        raise ValueError("Existing Pins protocol differs from frozen selection")
    target.write_bytes(protocol.read_bytes())
    with ThreadPoolExecutor(max_workers=5) as executor:
        batches = [chosen[len(chosen) * i // 5 : len(chosen) * (i + 1) // 5] for i in range(5)]
        if sum(executor.map(fetch_group, batches)) != GALLERY * 105 + PROBE * 105:
            raise ValueError("Dataset preparation missed a requested image")
    for row in chosen:
        if (
            hashlib.sha256((RUN / "images" / f'{row["sample_id"]}.jpg').read_bytes()).hexdigest()
            != row["sha256"]
        ):
            raise ValueError(f'Final source hash mismatch: {row["sample_id"]}')
    print(
        json.dumps(
            {
                "classes": 105,
                "gallery": 105 * GALLERY,
                "probe": 105 * PROBE,
                "manifest_sha256": hashlib.sha256((RUN / "protocol.csv").read_bytes()).hexdigest(),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
