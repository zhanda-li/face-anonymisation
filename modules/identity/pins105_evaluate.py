"""SFace closed-set evaluation and M3 re-identification on a frozen Pins split."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
import os
from pathlib import Path
import subprocess
import sys

from pins105_protocol import RUN, csv_rows
from prepare_m3 import PROJECT, CODE, SOURCE, WORK


PARTS = 3
CORRIDOR = 0.05


def read_progress(path):
    return (
        [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        if path.is_file()
        else []
    )


def load_evaluator():
    sys.path.insert(0, str(PROJECT / "v2"))
    from evaluation_v2 import Evaluator

    return Evaluator(CODE, threshold=0.7)


def worker_prepare(part):
    """预处理当前分片并保存可用的身份嵌入与对齐人脸。"""
    import onnxruntime
    import cv2
    import numpy as np

    cv2.setNumThreads(1)
    protocol = csv_rows(RUN / "protocol.csv")
    subset = protocol[len(protocol) * part // PARTS : len(protocol) * (part + 1) // PARTS]
    evaluator = load_evaluator()
    checkpoint = RUN / f"alignment_{part}.jsonl"
    prior = read_progress(checkpoint)
    if [x["sample_id"] for x in prior] != [x["sample_id"] for x in subset[: len(prior)]]:
        raise ValueError("Alignment checkpoint does not match the frozen split")
    with checkpoint.open("a", encoding="utf-8", buffering=1) as stream:
        for count, row in enumerate(subset[len(prior) :], start=len(prior) + 1):
            key = row["sample_id"]
            source = cv2.imdecode(
                np.fromfile(RUN / "images" / f"{key}.jpg", np.uint8), cv2.IMREAD_COLOR
            )
            original_height, original_width = source.shape[:2]
            ratio = min(1.0, 768 / max(original_height, original_width))
            if ratio < 1:
                source = cv2.resize(source, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
            face = evaluator.face(source)
            detector = "0.70"
            if face is None:
                evaluator.det.setScoreThreshold(0.45)
                face = evaluator.face(source)
                evaluator.det.setScoreThreshold(0.7)
                detector = "0.45"
            result = {**row, "status": "no_face", "detector": detector}
            if face is not None:
                if row["role"] == "gallery":
                    result["embedding"] = evaluator.identity(source, face).tolist()
                    result["status"] = "ok"
                else:
                    canvas = cv2.resize(
                        evaluator.rec.alignCrop(source, face),
                        (256, 256),
                        interpolation=cv2.INTER_LINEAR,
                    )
                    located = evaluator.face(canvas)
                    if located is not None:
                        result["embedding"] = evaluator.identity(canvas, located).tolist()
                        result["status"] = "ok"
                        ok, encoded = cv2.imencode(".png", canvas)
                        if not ok:
                            raise ValueError("Canonical PNG encoding failed")
                        encoded.tofile(RUN / "canonical" / f"{key}.png")
            stream.write(json.dumps(result) + "\n")
            if count % 50 == 0 or count == len(subset):
                print(f"gallery alignment {part}: {count}/{len(subset)}", flush=True)


def gallery():
    """以注册图库的单位身份向量均值建立 105 个类别原型。"""
    import numpy as np

    flattened = [r for part in range(PARTS) for r in read_progress(RUN / f"alignment_{part}.jsonl")]
    if len(flattened) != 840 or len({r["sample_id"] for r in flattened}) != 840:
        raise ValueError("Alignment data are incomplete")
    people = defaultdict(list)
    probes = []
    for row in flattened:
        if row["role"] == "probe":
            probes.append(row)
        elif row["status"] == "ok":
            people[int(row["class_id"])].append(row["embedding"])
    if len(people) != 105 or len(probes) != 210:
        raise ValueError("Closed-set cohort did not cover the full 105 identities")
    labels = np.asarray(sorted(people), dtype=np.int32)
    centers = np.stack([np.asarray(people[label], np.float32).mean(axis=0) for label in labels])
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    np.savez(RUN / "sface105_gallery.npz", labels=labels, centroids=centers)
    rows = []
    for item in probes:
        predicted = None
        if item["status"] == "ok":
            predicted = int(labels[np.argmax(centers @ np.array(item["embedding"], np.float32))])
        rows.append({**item, "original_top1": predicted})
    (RUN / "original_probes.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )
    hits = sum(r["original_top1"] == int(r["class_id"]) for r in rows)
    coverage = sum(r["status"] == "ok" for r in rows)
    print(
        json.dumps(
            {
                "105_classes": len(labels),
                "gallery_detected": sum(map(len, people.values())),
                "probe_detected": coverage,
                "original_correct": hits,
                "original_top1_all": hits / len(rows),
                "original_top1_valid": hits / coverage,
            }
        ),
        flush=True,
    )


def worker_anon(part):
    """生成匿名查询并在共享图库上复核 Top-1 身份。"""
    import onnxruntime
    import cv2
    import numpy as np

    sys.path.insert(0, str(PROJECT / "v2"))
    from adaptive import AdaptiveAnonymizer, Rejected

    cv2.setNumThreads(1)
    runner = AdaptiveAnonymizer(
        CODE, SOURCE / "results/v2_pilot20/identity_bank.npz", 2, "standard"
    )
    with np.load(RUN / "sface105_gallery.npz") as model:
        labels, centers = model["labels"], model["centroids"]
    probes = read_progress(RUN / "original_probes.jsonl")
    subset = probes[len(probes) * part // PARTS : len(probes) * (part + 1) // PARTS]
    checkpoint = RUN / f"anon_{part}.jsonl"
    prior = read_progress(checkpoint)
    if [x["sample_id"] for x in prior] != [x["sample_id"] for x in subset[: len(prior)]]:
        raise ValueError("Anonymization checkpoint does not match the frozen split")
    with checkpoint.open("a", encoding="utf-8", buffering=1) as stream:
        for count, item in enumerate(subset[len(prior) :], start=len(prior) + 1):
            key = item["sample_id"]
            found = item["status"] == "ok"
            result = {k: item[k] for k in ("sample_id", "class_id", "original_top1")}
            result.update(status="input_alignment_failed", anonymous_top1=None)
            if found:
                image = cv2.imdecode(
                    np.fromfile(RUN / "canonical" / f"{key}.png", np.uint8), cv2.IMREAD_COLOR
                )
                try:
                    output, metadata = runner.anonymize(image, key, CORRIDOR)
                    face = runner.evaluator.face(output)
                    result["status"] = "output_detection_failed"
                    if face is not None:
                        query = runner.evaluator.identity(output, face)
                        result.update(
                            status="ok",
                            anonymous_top1=int(labels[np.argmax(centers @ query)]),
                            arcface=metadata["identity_cosine"],
                            source_sface=float(np.asarray(item["embedding"], np.float32) @ query),
                        )
                except Rejected as error:
                    result["status"] = str(error)
            stream.write(json.dumps(result) + "\n")
            if count % 10 == 0 or count == len(subset):
                print(f"Pins anonymization {part}: {count}/{len(subset)}", flush=True)


def summarize():
    """聚合查询结果，计算原图准确率、身份残留率和覆盖率。"""
    samples = [r for part in range(PARTS) for r in read_progress(RUN / f"anon_{part}.jsonl")]
    if len(samples) != 210 or len({r["sample_id"] for r in samples}) != 210:
        raise ValueError("Evaluation does not cover the requested probes")
    valid = [r for r in samples if r["status"] == "ok"]
    n = len(samples)
    original = sum(r["original_top1"] == int(r["class_id"]) for r in samples)
    residual = sum(r["anonymous_top1"] == int(r["class_id"]) for r in valid)
    results = {
        "identities": 105,
        "requested": n,
        "paired_successful": len(valid),
        "original_top1": original / n,
        "original_correct": original,
        "residual_top1_all": residual / n,
        "residual_top1_valid_pairs": residual / len(valid),
        "original_top1_valid_pairs": sum(r["original_top1"] == int(r["class_id"]) for r in valid)
        / len(valid),
        "residual_correct": residual,
        "identity_cap": CORRIDOR,
        "status_counts": dict(Counter(r["status"] for r in samples)),
    }
    (RUN / "metrics.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)


def launch_one(part, stage, env):
    command = [sys.executable, "-B", str(Path(__file__).resolve()), stage, str(part)]
    with (RUN / f"{stage}_{part}.log").open("a", encoding="utf-8") as log:
        subprocess.run(
            command,
            env=env,
            check=True,
            stdout=log,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    print(f"{stage} part {part} finished", flush=True)


def launch(count):
    (RUN / "canonical").mkdir(exist_ok=True)
    env = os.environ.copy()
    env.setdefault("PYTHONUTF8", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    for stage in ("align", "anon"):
        with ThreadPoolExecutor(max_workers=count) as pool:
            list(pool.map(partial(launch_one, stage=stage, env=env), range(PARTS)))
        if stage == "align":
            gallery()
    summarize()


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["launch", count]:
            launch(int(count))
        case ["align", part]:
            worker_prepare(int(part))
        case ["anon", part]:
            worker_anon(int(part))
        case _:
            raise SystemExit("launch WORKERS | align PART | anon PART")
