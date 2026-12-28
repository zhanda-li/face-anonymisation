"""CelebA-HQ 的标准分辨率匿名化与独立读盘表情评价。"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from prepare_m3 import PROJECT, RECORDS, SOURCE, WORK


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument(
        "--limit", type=int, help="Only process the first N entries for a smoke test"
    )
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    import onnxruntime
    import cv2
    import numpy as np
    import sys

    sys.path.insert(0, str(PROJECT / "v2"))
    from adaptive import AdaptiveAnonymizer, usable_face
    from evaluation_v2 import save
    from vit_emotion import ViTEmotion

    cv2.setNumThreads(1)
    runner = AdaptiveAnonymizer(
        SOURCE, SOURCE / "results/v2_pilot20/identity_bank.npz", 2, "standard"
    )
    evaluator = runner.evaluator
    vit = ViTEmotion(SOURCE)
    result_dir = WORK / ("hq" if args.limit is None else f"hq_smoke_{args.limit}")
    result_dir.mkdir(exist_ok=True, parents=True)
    with (RECORDS / "CelebAHQ_protocol.csv").open(encoding="utf-8", newline="") as stream:
        requested = list(csv.DictReader(stream))[: args.limit]
    checkpoint = result_dir / "per_image.jsonl"
    prior = (
        [json.loads(line) for line in checkpoint.read_text(encoding="utf-8").splitlines()]
        if checkpoint.exists()
        else []
    )
    if [row["file"] for row in prior] != [sample["file"] for sample in requested[: len(prior)]]:
        raise ValueError("CelebA-HQ checkpoint does not match the requested protocol")
    rows = list(prior)
    with ZipFile(args.archive) as archive, checkpoint.open(
        "a", encoding="utf-8", buffering=1
    ) as output:
        for sample in requested[len(prior) :]:
            key = sample["file"]
            raw = archive.read(key)
            if hashlib.sha256(raw).hexdigest() != sample["sha256"]:
                raise ValueError(f"Image fingerprint differs: {key}")
            record = {"file": key, "status": "failed"}
            try:
                original = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                face = evaluator.face(original)
                if not usable_face(face):
                    raise ValueError("source_face_missing")
                anonymous, metadata = runner.anonymize(original, key, 0.05, "m3")
                # 生成与评价以无损 PNG 为交接，评价阶段重新检测人脸。
                image_path = (
                    result_dir
                    / "anonymous"
                    / (hashlib.sha256(key.encode()).hexdigest()[:16] + ".png")
                )
                save(image_path, anonymous)
                decoded = cv2.imdecode(np.fromfile(image_path, np.uint8), cv2.IMREAD_COLOR)
                anonymous_face = evaluator.face(decoded)
                if not usable_face(anonymous_face):
                    raise ValueError("anonymous_face_missing")
                record.update(
                    status="ok",
                    arcface=metadata["identity_cosine"],
                    original_raf=evaluator.expression(original, face),
                    anonymous_raf=evaluator.expression(decoded, anonymous_face),
                    original_vit=vit.predict(original, face)[0],
                    anonymous_vit=vit.predict(decoded, anonymous_face)[0],
                )
            except Exception as error:
                record["reason"] = str(error)
            output.write(json.dumps(record) + "\n")
            rows.append(record)
    valid = [row for row in rows if row["status"] == "ok"]
    assert all(row["arcface"] <= 0.05 for row in valid)
    metrics = {
        "inputs": len(rows),
        "valid": len(valid),
        "raf_ecr": sum(row["original_raf"] == row["anonymous_raf"] for row in valid) / len(rows),
        "vit_ecr": sum(row["original_vit"] == row["anonymous_vit"] for row in valid) / len(rows),
    }
    (result_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
