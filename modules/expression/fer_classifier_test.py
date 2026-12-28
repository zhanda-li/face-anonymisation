from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

from prepare_m3 import FER, SOURCE, WORK


OUTPUT = WORK / "public_fer"
LABELS = ("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise")
JOBS = 3
BATCH = 12


def run_shard(shard, group):
    import onnxruntime as ort
    import numpy as np
    from PIL import Image

    models = SOURCE / "models"
    config = json.loads((models / "vit_preprocessor_config.json").read_text(encoding="utf-8"))
    labels = json.loads((models / "vit_config.json").read_text(encoding="utf-8"))["id2label"]
    assert tuple(labels[str(i)] for i in range(7)) == LABELS
    size = config["size"]
    shape = (size["width"], size["height"]) if isinstance(size, dict) else (size, size)
    mean = np.array(config["image_mean"], dtype=np.float32)
    std = np.array(config["image_std"], dtype=np.float32)
    settings = ort.SessionOptions()
    settings.intra_op_num_threads = 3
    settings.inter_op_num_threads = 1
    settings.add_session_config_entry("session.intra_op.allow_spinning", "0")
    runtime = ort.InferenceSession(
        str(models / "vit_fer2013.onnx"), settings, providers=["CPUExecutionProvider"]
    )
    input_name = runtime.get_inputs()[0].name

    path = OUTPUT / f"{group}_{shard}.csv"
    with ZipFile(FER) as archive:
        members = sorted(
            name
            for name in archive.namelist()
            if name.startswith("test/")
            and Path(name).name.startswith(f"{group}_")
            and name.endswith(".jpg")
        )
        if len(members) != 3589:
            raise ValueError(f"Expected 3589 images for {group}, found {len(members)}")
        names = members[len(members) * shard // JOBS : len(members) * (shard + 1) // JOBS]
        saved = []
        if path.is_file():
            with path.open(encoding="utf-8", newline="") as stream:
                saved = list(csv.DictReader(stream))
            if [r["file"] for r in saved] != names[: len(saved)]:
                raise ValueError("Checkpoint does not match the official dataset order")
        with path.open("a", encoding="utf-8", newline="", buffering=1) as stream:
            writer = csv.writer(stream)
            if not saved:
                writer.writerow(["file", "label", "prediction"])
            for start in range(len(saved), len(names), BATCH):
                items = names[start : start + BATCH]
                pixels = []
                for name in items:
                    with Image.open(BytesIO(archive.read(name))) as image:
                        rgb = (
                            image.convert("L")
                            .convert("RGB")
                            .resize(shape, resample=config["resample"])
                        )
                        pixels.append(
                            ((np.asarray(rgb, dtype=np.float32) / 255 - mean) / std).transpose(
                                2, 0, 1
                            )
                        )
                (outputs,) = runtime.run(None, {input_name: np.ascontiguousarray(np.stack(pixels))})
                writer.writerows(
                    (name, name.split("/")[1], LABELS[int(index)])
                    for name, index in zip(items, outputs.argmax(axis=1), strict=True)
                )
                if start % 240 == 0:
                    print(
                        f"{group} shard {shard}: evaluated {start + len(items)}/{len(names)}",
                        flush=True,
                    )


def start_one(shard, group, env):
    args = [sys.executable, "-B", str(Path(__file__).resolve()), "worker", str(shard), group]
    with (OUTPUT / f"{group}_{shard}.log").open("a", encoding="utf-8") as file:
        subprocess.run(
            args,
            env=env,
            check=True,
            stdout=file,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    print(f"{group} shard {shard} complete", flush=True)


def summarize(group):
    rows = []
    for shard in range(JOBS):
        with (OUTPUT / f"{group}_{shard}.csv").open(encoding="utf-8", newline="") as file:
            rows.extend(csv.DictReader(file))
    assert len(rows) == len({r["file"] for r in rows}) == 3589
    hits = sum(r["label"] == r["prediction"] for r in rows)
    c = Counter(r["label"] for r in rows)
    predicted = Counter(r["prediction"] for r in rows)
    tp = Counter(r["label"] for r in rows if r["label"] == r["prediction"])
    stats = {
        "partition": group,
        "n": len(rows),
        "correct": hits,
        "accuracy": hits / len(rows),
        "macro_f1": sum(2 * tp[k] / (c[k] + predicted[k]) for k in LABELS) / len(LABELS),
        "per_class": {k: {"n": c[k], "correct": tp[k]} for k in LABELS},
        "preprocessing": "original FER-2013 JPEG, grayscale repeated to RGB, direct model resize and normalization",
        "checkpoint": "trpakov/vit-face-expression (archived verified ONNX)",
    }
    target = OUTPUT / f"{group}_metrics.json"
    target.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats), flush=True)


def launch(group):
    OUTPUT.mkdir(exist_ok=True)
    environment = os.environ.copy()
    environment.setdefault("PYTHONUTF8", "1")
    environment.setdefault("OPENBLAS_NUM_THREADS", "1")
    with ThreadPoolExecutor(max_workers=JOBS) as pool:
        list(pool.map(lambda shard: start_one(shard, group, environment), range(JOBS)))
    summarize(group)


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["worker", shard, name]:
            run_shard(int(shard), name)
        case ["launch", name] if name in ("PrivateTest", "PublicTest"):
            launch(name)
        case _:
            raise SystemExit("launch PrivateTest | launch PublicTest")
