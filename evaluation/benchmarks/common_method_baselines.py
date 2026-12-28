"""Run matched-protocol traditional comparators for the three course tasks."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
from zipfile import ZipFile

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import onnxruntime
import cv2
import numpy as np

PACKAGE = Path(__file__).resolve().parents[2]
RECORDS = PACKAGE / "evaluation/records"
SDK = PINS = FERZIP = HQZIP = OUT = None
sys.path.insert(0, str(PACKAGE / "modules/anonymization/m3/v2"))
from evaluation_v2 import Evaluator
from swap_core import FERPlus, align, session
from vit_emotion import ViTEmotion
from adaptive import usable_face

LABELS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
METHODS = ["blur02", "blur04", "blur10", "pixel24", "pixel12", "pixel6", "eye_mask"]
cv2.setNumThreads(1)


def jsonl(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


def load_file(path):
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)


def img_from_bytes(data):
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def transformed(image, face, method):
    """Apply standard transformations inside the same detected face region."""
    x, y, w, h = face[:4]
    x0, y0 = max(0, int(x)), max(0, int(y))
    x1, y1 = min(image.shape[1], int(x + w)), min(image.shape[0], int(y + h))
    result = image.copy()
    roi = result[y0:y1, x0:x1]
    if roi.size == 0:
        raise ValueError("empty face region")
    if method.startswith("blur"):
        sigma = {"blur02": 0.02, "blur04": 0.04, "blur10": 0.10}[method] * min(roi.shape[:2])
        roi[:] = cv2.GaussianBlur(roi, (0, 0), max(sigma, 0.5))
    elif method.startswith("pixel"):
        blocks = {"pixel24": 24, "pixel12": 12, "pixel6": 6}[method]
        width = max(1, round(blocks * roi.shape[1] / max(roi.shape[:2])))
        height = max(1, round(blocks * roi.shape[0] / max(roi.shape[:2])))
        small = cv2.resize(roi, (width, height), interpolation=cv2.INTER_AREA)
        roi[:] = cv2.resize(small, (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_NEAREST)
    elif method == "eye_mask":
        eye_y = float(face[5] + face[7]) / 2
        a = max(y0, int(eye_y - 0.12 * h))
        b = min(y1, int(eye_y + 0.12 * h))
        result[a:b, x0:x1] = 0
    else:
        raise ValueError(method)
    # PNG readback is identical to the image evaluated in the joint protocol.
    return cv2.imdecode(cv2.imencode(".png", result)[1], cv2.IMREAD_COLOR)


def first_probes():
    probes = {}
    for row in jsonl(PINS / "original_probes.jsonl"):
        probes.setdefault(int(row["class_id"]), row)
    return list(probes.values())


def privacy(standard=False):
    ev = Evaluator(SDK, threshold=0.7 if standard else 0.3)
    with np.load(PINS / "sface105_gallery.npz") as gallery:
        labels, centers = gallery["labels"], gallery["centroids"]
    rows = []
    probes = jsonl(PINS / "original_probes.jsonl") if standard else first_probes()
    for row in probes:
        image = load_file(PINS / "canonical" / (row["sample_id"] + ".png"))
        if not standard:
            image = cv2.resize(
                cv2.resize(image, (48, 48), interpolation=cv2.INTER_AREA),
                (256, 256),
                interpolation=cv2.INTER_CUBIC,
            )
        face = ev.face(image)
        r = {"id": row["sample_id"], "truth": int(row["class_id"]), "methods": {}}
        if usable_face(face):
            source = ev.identity(image, face)
            r["original_top1"] = int(labels[np.argmax(centers @ source)])
            for method in METHODS:
                candidate = transformed(image, face, method)
                found = ev.face(candidate)
                if usable_face(found):
                    vector = ev.identity(candidate, found)
                    r["methods"][method] = {
                        "top1": int(labels[np.argmax(centers @ vector)]),
                        "sface": float(source @ vector),
                    }
                else:
                    r["methods"][method] = None
        rows.append(r)
    prefix = "pins_standard" if standard else "pins_anonymization"
    write_json(OUT / f"{prefix}.json", rows)
    metrics = {}
    for method in METHODS:
        valid = [r for r in rows if r["methods"].get(method) is not None]
        metrics[method] = {
            "n": len(rows),
            "valid": len(valid),
            "hits": sum(r["methods"][method]["top1"] == r["truth"] for r in valid),
            "mean_sface": (
                float(np.mean([r["methods"][method]["sface"] for r in valid])) if valid else None
            ),
        }
    write_json(OUT / f"{prefix}_metrics.json", metrics)
    print("privacy:", metrics, flush=True)


def utility(part):
    ev = Evaluator(SDK, threshold=0.3)
    vit = ViTEmotion(SDK)
    samples = json.loads((RECORDS / "FER120确认协议.json").read_text(encoding="utf-8"))["samples"]
    samples = samples[part::3]
    frozen = {r["file"]: r for r in jsonl(RECORDS / "FER120逐图.jsonl")}
    rows = []
    with ZipFile(FERZIP) as archive:
        for sample in samples:
            raw = archive.read(sample["file"])
            assert hashlib.sha256(raw).hexdigest() == sample["sha256"]
            image = cv2.resize(img_from_bytes(raw), (256, 256), interpolation=cv2.INTER_CUBIC)
            face = ev.face(image)
            original = frozen[sample["file"]]
            row = {
                "file": sample["file"],
                "label": LABELS.index(sample["label"]),
                "original_raf": original["original_raf"],
                "original_vit": original["original_vit"],
                "methods": {},
            }
            if usable_face(face):
                for method in METHODS:
                    candidate = transformed(image, face, method)
                    found = ev.face(candidate)
                    if usable_face(found):
                        prediction = {
                            "vit": int(vit.predict(candidate)[0]),
                            "raf": int(ev.expression(candidate, found)),
                        }
                    else:
                        prediction = None
                    row["methods"][method] = prediction
            rows.append(row)
            if len(rows) % 10 == 0:
                print(f"utility {part}: {len(rows)}/{len(samples)}", flush=True)
    write_json(OUT / f"fer_anonymization_{part}.json", rows)


def summarize_utility():
    rows = [
        r
        for i in range(3)
        for r in json.loads((OUT / f"fer_anonymization_{i}.json").read_text(encoding="utf-8"))
    ]
    assert len(rows) == len({r["file"] for r in rows}) == 120
    metrics = {}
    for method in METHODS:
        valid = [r for r in rows if r["methods"].get(method) is not None]
        metrics[method] = {
            "n": len(rows),
            "valid": len(valid),
            "accuracy_hits": sum(r["methods"][method]["vit"] == r["label"] for r in valid),
            "raf_hits": sum(r["methods"][method]["raf"] == r["original_raf"] for r in valid),
            "vit_hits": sum(r["methods"][method]["vit"] == r["original_vit"] for r in valid),
        }
    write_json(OUT / "fer_anonymization_metrics.json", metrics)
    print("FER anonymization:", metrics, flush=True)


def identity():
    ev = Evaluator(SDK, threshold=0.7)
    protocol = list(csv.DictReader((PINS / "protocol.csv").open(encoding="utf-8-sig")))
    picture, truth = [], []
    queries, query_truth, keys = [], [], []
    for row in protocol:
        cid = int(row["class_id"])
        key = row["sample_id"]
        if row["role"] == "gallery":
            image = load_file(PINS / "images" / (key + ".jpg"))
            ratio = 1024 / max(image.shape[:2])
            if ratio < 1:
                image = cv2.resize(image, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
            face = ev.face(image)
            if face is None:
                ev.det.setScoreThreshold(0.45)
                face = ev.face(image)
                ev.det.setScoreThreshold(0.7)
            if face is None:
                continue
            crop = ev.rec.alignCrop(image, face)
            picture.append(cv2.cvtColor(cv2.resize(crop, (64, 64)), cv2.COLOR_BGR2GRAY))
            truth.append(cid)
        else:
            crop = load_file(PINS / "canonical" / (key + ".png"))
            queries.append(cv2.cvtColor(cv2.resize(crop, (64, 64)), cv2.COLOR_BGR2GRAY))
            query_truth.append(cid)
            keys.append(key)
    y = np.asarray(truth, np.int32)
    assert len(queries) == 210 and len(set(truth)) == 105
    lbph = cv2.face.LBPHFaceRecognizer_create()
    lbph.train(picture, y)
    eigen = cv2.face.EigenFaceRecognizer_create(80)
    eigen.train(picture, y)
    hog = cv2.HOGDescriptor((64, 64), (16, 16), (8, 8), (8, 8), 9)
    tr = np.stack([hog.compute(x).flatten() for x in picture])
    ts = np.stack([hog.compute(x).flatten() for x in queries])
    tr /= np.maximum(np.linalg.norm(tr, axis=1, keepdims=True), 1e-8)
    ts /= np.maximum(np.linalg.norm(ts, axis=1, keepdims=True), 1e-8)
    centers = np.stack([tr[y == i].mean(0) for i in range(105)])
    centers /= np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-8)
    models = {
        "eigenfaces": [int(eigen.predict(x)[0]) for x in queries],
        "lbph": [int(lbph.predict(x)[0]) for x in queries],
        "hog": [int(x) for x in np.argmax(ts @ centers.T, axis=1)],
    }
    frozen = {r["sample_id"]: r["original_top1"] for r in jsonl(PINS / "original_probes.jsonl")}
    models["sface"] = [frozen[k] for k in keys]
    rows = [
        {"id": k, "label": y, **{m: pred[i] for m, pred in models.items()}}
        for i, (k, y) in enumerate(zip(keys, query_truth))
    ]
    metrics = {
        m: {
            "n": 210,
            "correct": sum(a == b for a, b in zip(pred, query_truth)),
            "gallery_n": len(picture),
        }
        for m, pred in models.items()
    }
    write_json(OUT / "identity_predictions.json", rows)
    write_json(OUT / "identity_metrics.json", metrics)
    print("identity:", metrics, flush=True)


def expr_svm():
    from sklearn.linear_model import SGDClassifier

    hog = cv2.HOGDescriptor((48, 48), (16, 16), (8, 8), (8, 8), 9)

    def features(raw):
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
        return hog.compute(cv2.resize(image, (48, 48))).flatten()

    with ZipFile(FERZIP) as archive:
        train = sorted(
            n for n in archive.namelist() if n.startswith("train/") and n.endswith(".jpg")
        )
        test = sorted(
            n
            for n in archive.namelist()
            if n.startswith("test/")
            and Path(n).name.startswith("PrivateTest_")
            and n.endswith(".jpg")
        )
        x = np.stack([features(archive.read(n)) for n in train])
        y = np.array([LABELS.index(n.split("/")[-2]) for n in train])
        test_x = np.stack([features(archive.read(n)) for n in test])
    assert len(train) == 28709 and len(test) == 3589
    classifier = SGDClassifier(
        loss="hinge", alpha=1e-4, max_iter=80, tol=0.001, random_state=42, class_weight="balanced"
    )
    classifier.fit(x, y)
    pred = classifier.predict(test_x)
    rows = [
        {"file": n, "label": LABELS.index(n.split("/")[-2]), "prediction": int(p)}
        for n, p in zip(test, pred)
    ]
    write_json(OUT / "expression_hog_svm.json", rows)
    print("HOG+SVM", sum(r["label"] == r["prediction"] for r in rows), "/", len(rows), flush=True)


def identity_arcface():
    """Deep comparator on the same Pins identity gallery and probe protocol."""
    ev = Evaluator(SDK, threshold=0.7)
    arc = session(SDK / "models/arcface_w600k_r50.onnx", threads=2)

    def embed(image, face):
        crop, _ = align(image, face[4:14].reshape(5, 2), 112)
        blob = cv2.dnn.blobFromImage(
            crop, 1 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True
        )
        vector = arc.run(None, {arc.get_inputs()[0].name: blob})[0].flatten()
        return vector / max(float(np.linalg.norm(vector)), 1e-9)

    vectors = []
    query = []
    with (PINS / "protocol.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for i, row in enumerate(rows):
        key = row["sample_id"]
        if row["role"] == "gallery":
            image = load_file(PINS / "images" / (key + ".jpg"))
            ratio = 1024 / max(image.shape[:2])
            if ratio < 1:
                image = cv2.resize(image, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
            face = ev.face(image)
            if face is None:
                ev.det.setScoreThreshold(0.45)
                face = ev.face(image)
                ev.det.setScoreThreshold(0.7)
            if face is not None:
                vectors.append((int(row["class_id"]), embed(image, face)))
        else:
            image = load_file(PINS / "canonical" / (key + ".png"))
            face = ev.face(image)
            query.append(
                (key, int(row["class_id"]), embed(image, face) if face is not None else None)
            )
        if (i + 1) % 100 == 0:
            print("ArcFace identity", i + 1, len(rows), flush=True)
    centers = np.stack(
        [np.mean([v for label, v in vectors if label == k], axis=0) for k in range(105)]
    )
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    predictions = [
        {
            "id": key,
            "label": label,
            "prediction": int(np.argmax(centers @ v)) if v is not None else None,
        }
        for key, label, v in query
    ]
    write_json(OUT / "identity_arcface_predictions.json", predictions)
    stats = {
        "n": len(predictions),
        "correct": sum(r["prediction"] == r["label"] for r in predictions),
        "gallery_n": len(vectors),
    }
    write_json(OUT / "identity_arcface_metrics.json", stats)
    print("ArcFace", stats, flush=True)


def expr_ferplus(part):
    model = FERPlus(SDK)
    mapping = [model.names.index(k) for k in LABELS]
    with ZipFile(FERZIP) as archive:
        test = sorted(
            n
            for n in archive.namelist()
            if n.startswith("test/")
            and Path(n).name.startswith("PrivateTest_")
            and n.endswith(".jpg")
        )
        rows = []
        for name in test[part::3]:
            image = img_from_bytes(archive.read(name))
            _, probabilities = model.predict(image)
            label = LABELS.index(name.split("/")[-2])
            rows.append(
                {"file": name, "label": label, "prediction": int(np.argmax(probabilities[mapping]))}
            )
            if len(rows) % 300 == 0:
                print("FERPlus", part, len(rows), flush=True)
    write_json(OUT / f"expression_ferplus_{part}.json", rows)


def summarize_expression():
    rows = {
        "hog_svm": json.loads((OUT / "expression_hog_svm.json").read_text(encoding="utf-8")),
        "ferplus": [
            r
            for i in range(3)
            for r in json.loads((OUT / f"expression_ferplus_{i}.json").read_text(encoding="utf-8"))
        ],
    }
    with (RECORDS / "FER_PrivateTest_predictions.csv").open(encoding="utf-8-sig") as f:
        rows["vit"] = [
            {
                "file": r["file"],
                "label": LABELS.index(r["label"]),
                "prediction": LABELS.index(r["prediction"]),
            }
            for r in csv.DictReader(f)
        ]
    metrics = {}
    for model, records in rows.items():
        assert len(records) == len({r["file"] for r in records}) == 3589
        conf = np.zeros((7, 7), int)
        for r in records:
            conf[r["label"], r["prediction"]] += 1
        diag = conf.diagonal()
        metrics[model] = {
            "n": len(records),
            "correct": int(diag.sum()),
            "macro_f1": float(
                np.mean(2 * diag / np.maximum(conf.sum(axis=0) + conf.sum(axis=1), 1))
            ),
            "confusion": conf.tolist(),
        }
    write_json(OUT / "expression_metrics.json", metrics)
    print("expression:", metrics, flush=True)


def hq_utility(part):
    ev = Evaluator(SDK, threshold=0.7)
    samples = list(csv.DictReader((RECORDS / "CelebAHQ_protocol.csv").open(encoding="utf-8-sig")))
    reference = {r["file"]: r for r in jsonl(RECORDS / "CelebAHQ_predictions.jsonl")}
    rows = []
    with ZipFile(HQZIP) as archive:
        for entry in samples[part::3]:
            raw = archive.read(entry["file"])
            assert hashlib.sha256(raw).hexdigest() == entry["sha256"]
            image = img_from_bytes(raw)
            face = ev.face(image)
            record = {
                "file": entry["file"],
                "original_raf": reference[entry["file"]]["original"]["raf"],
                "methods": {},
            }
            if usable_face(face):
                for method in METHODS:
                    candidate = transformed(image, face, method)
                    located = ev.face(candidate)
                    record["methods"][method] = (
                        int(ev.expression(candidate, located)) if usable_face(located) else None
                    )
            rows.append(record)
    write_json(OUT / f"hq_anonymization_{part}.json", rows)


def summarize_hq():
    rows = [
        r
        for i in range(3)
        for r in json.loads((OUT / f"hq_anonymization_{i}.json").read_text(encoding="utf-8"))
    ]
    assert len(rows) == len({r["file"] for r in rows}) == 300
    result = {}
    for method in METHODS:
        valid = [r for r in rows if r["methods"].get(method) is not None]
        result[method] = {
            "n": len(rows),
            "valid": len(valid),
            "raf_hits": sum(r["methods"][method] == r["original_raf"] for r in valid),
        }
    write_json(OUT / "hq_anonymization_metrics.json", result)
    print("HQ:", result, flush=True)


def configure(args):
    global SDK, PINS, FERZIP, HQZIP, OUT
    SDK, PINS = args.sdk.resolve(), args.pins_run.resolve()
    FERZIP, HQZIP = args.fer_archive.resolve(), args.hq_archive.resolve()
    OUT = args.output.resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    for path in (SDK, PINS / "protocol.csv", FERZIP, HQZIP):
        if not path.exists():
            raise ValueError(f"Required input missing: {path}")


def run_all(args):
    tasks = [
        ("identity",),
        ("identity_arcface",),
        ("privacy",),
        ("privacy_standard",),
        ("svm",),
        *(("utility", str(i)) for i in range(3)),
        *(("ferplus", str(i)) for i in range(3)),
        *(("hq_utility", str(i)) for i in range(3)),
    ]
    shared = [
        "--sdk",
        str(SDK),
        "--pins-run",
        str(PINS),
        "--fer-archive",
        str(FERZIP),
        "--hq-archive",
        str(HQZIP),
        "--output",
        str(OUT),
    ]

    def launch(task):
        with (OUT / ("_".join(task) + ".log")).open("w", encoding="utf-8") as log:
            subprocess.run(
                [sys.executable, "-B", str(Path(__file__).resolve()), *shared, *task],
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
            )

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(launch, tasks))
    for summarize in (summarize_utility, summarize_hq, summarize_expression):
        summarize()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk", required=True, type=Path)
    parser.add_argument(
        "--pins-run",
        required=True,
        type=Path,
        help="pins105 directory prepared by run.py evaluate-pins",
    )
    parser.add_argument("--fer-archive", required=True, type=Path)
    parser.add_argument("--hq-archive", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/common_baselines"))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument(
        "task",
        choices=[
            "all",
            "identity",
            "identity_arcface",
            "privacy",
            "privacy_standard",
            "utility",
            "summary_utility",
            "svm",
            "ferplus",
            "summary_expression",
            "hq_utility",
            "summary_hq",
        ],
    )
    parser.add_argument("part", type=int, nargs="?", default=0)
    args = parser.parse_args()
    configure(args)
    if args.task == "all":
        run_all(args)
    elif args.task == "utility":
        utility(args.part)
    elif args.task == "ferplus":
        expr_ferplus(args.part)
    elif args.task == "hq_utility":
        hq_utility(args.part)
    else:
        {
            "identity": identity,
            "identity_arcface": identity_arcface,
            "privacy": privacy,
            "privacy_standard": lambda: privacy(standard=True),
            "summary_utility": summarize_utility,
            "svm": expr_svm,
            "summary_expression": summarize_expression,
            "summary_hq": summarize_hq,
        }[args.task]()
